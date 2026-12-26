"""Async research API (plan 3.1): start a run and return its id immediately."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.api.ratelimit import RESEARCH_LIMIT, limiter
from app.auth.dependencies import get_current_user
from app.db.init_db import TERMINAL_STATUSES
from app.db.models import Evidence as EvidenceRow
from app.db.models import Report, ResearchSession, User
from app.db.session import SessionLocal, get_db
from app.graph.runner import _GENERIC_RUN_ERROR, run_research

router = APIRouter()
logger = logging.getLogger(__name__)

# asyncio only keeps weak references to tasks, so a fire-and-forget task can be garbage
# collected mid-run. Hold a strong ref until it finishes (the documented pattern).
_background_tasks: set[asyncio.Task] = set()

# Sessions whose run is going right now, in this process (the API is single-process).
_active_runs: set[int] = set()


def _settle_dead_runs(
    sessions: Sequence[ResearchSession], active: frozenset[int]
) -> set[int]:
    """Ids of the runs that ended without saving a final status (the database was down when
    they ended): not finished and no longer going. Callers report these as failed. Saving
    that is best-effort; until it works, the next read finds them again.

    `active` must be copied *before* `sessions` are read: a run saves its final status before
    it stops being active, so a run that has just finished is never taken for a dead one."""
    dead = {
        s.id
        for s in sessions
        if s.id not in active and s.status not in TERMINAL_STATUSES
    }
    if dead:
        try:
            with SessionLocal() as db:
                db.execute(
                    update(ResearchSession)
                    .where(
                        ResearchSession.id.in_(dead),
                        ~ResearchSession.status.in_(TERMINAL_STATUSES),
                    )
                    .values(
                        status="failed",
                        error=_GENERIC_RUN_ERROR,
                        completed_at=datetime.now(timezone.utc),
                    )
                    .execution_options(synchronize_session=False)
                )
                db.commit()
        except Exception:
            logger.exception("could not mark dead runs %s as failed", sorted(dead))
    return dead


# A research question is a sentence or two; cap it to bound token cost and reject
# oversized-payload abuse before any LLM work begins (mirrors the documents size guard).
_MAX_QUESTION_CHARS = 2000


class ResearchIn(BaseModel):
    question: str = Field(min_length=1, max_length=_MAX_QUESTION_CHARS)


class ResearchOut(BaseModel):
    session_id: int


@router.post("/research", response_model=ResearchOut, status_code=202)
@limiter.limit(RESEARCH_LIMIT)
async def start_research(
    body: ResearchIn,
    request: Request,
    current_user: User = Depends(get_current_user),
) -> ResearchOut:
    with SessionLocal() as db:
        session = ResearchSession(
            question=body.question, status="planning", user_id=current_user.id
        )
        db.add(session)
        db.flush()  # assigns the id
        session_id = session.id
        # Active before the row is visible to other requests, so none of them can see a
        # run that is not finished and not active, and report it as dead.
        _active_runs.add(session_id)
        try:
            db.commit()
        except Exception:
            _active_runs.discard(session_id)
            raise

    task = asyncio.create_task(
        run_research(
            session_id,
            body.question,
            user_id=current_user.id,
        )
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    task.add_done_callback(lambda _task: _active_runs.discard(session_id))
    return ResearchOut(session_id=session_id)


class ResearchSummaryOut(BaseModel):
    """Per-row payload for the recent-runs sidebar (plan 5.7). Deliberately leaner than
    `ResearchStatusOut` — no `report_md`, no `citations_valid` (those would need a join
    on `reports` per row; cheap detail endpoint already returns them per click)."""

    session_id: int
    question: str
    status: str
    low_confidence: bool
    created_at: datetime
    completed_at: datetime | None = None


_LIST_LIMIT_MAX = 100
_LIST_LIMIT_DEFAULT = 20


@router.get("/research", response_model=list[ResearchSummaryOut])
def list_research(
    limit: int = Query(default=_LIST_LIMIT_DEFAULT, ge=1, le=_LIST_LIMIT_MAX),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[ResearchSummaryOut]:
    """Recent runs for the current user, newest first."""
    active = frozenset(_active_runs)  # before the rows: see `_settle_dead_runs`
    sessions = (
        db.execute(
            select(ResearchSession)
            .where(ResearchSession.user_id == current_user.id)
            .order_by(ResearchSession.id.desc())
            .limit(limit)
        )
        .scalars()
        .all()
    )
    dead = _settle_dead_runs(sessions, active)
    return [
        ResearchSummaryOut(
            session_id=s.id,
            question=s.question,
            status="failed" if s.id in dead else s.status,
            low_confidence=s.low_confidence,
            created_at=s.created_at,
            completed_at=s.completed_at,
        )
        for s in sessions
    ]


class ResearchStatusOut(BaseModel):
    session_id: int
    status: str
    report_md: str | None = None
    citations_valid: bool | None = None
    low_confidence: bool | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    hallucination_rate: float | None = None
    # True while background Ragas scoring may still land on this report (see
    # _metrics_pending). The UI polls only while this is True, so polling is capped by the
    # server's clock rather than the browser's.
    metrics_pending: bool = False
    error: str | None = None


# How long after completion the UI keeps waiting for per-run Ragas scores. Scoring
# usually lands within ~5-15 s (faithfulness makes several judge calls); the cap covers
# long reports. Past it — or if scoring failed, ragas isn't installed, or the server
# restarted mid-score — the scores are treated as unavailable.
_SCORING_WINDOW = timedelta(seconds=90)


def _metrics_pending(
    session: ResearchSession, report: Report | None, now: datetime
) -> bool:
    return (
        report is not None
        and report.faithfulness is None
        and report.answer_relevancy is None
        and session.completed_at is not None
        and now - session.completed_at < _SCORING_WINDOW
    )


@router.get("/research/{session_id}", response_model=ResearchStatusOut)
def get_research(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ResearchStatusOut:
    """Poll a run's status; once `done`, also return the report + citation validity (3.3)."""
    active = frozenset(_active_runs)  # before the row: see `_settle_dead_runs`
    session = db.get(ResearchSession, session_id)
    if session is None or session.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="session not found")
    if _settle_dead_runs([session], active):
        return ResearchStatusOut(
            session_id=session.id,
            status="failed",
            low_confidence=session.low_confidence,
            error=_GENERIC_RUN_ERROR,
        )

    report = None
    if session.status == "done":
        report = (
            db.query(Report)
            .filter_by(session_id=session_id)
            .order_by(Report.id.desc())
            .first()
        )
    return ResearchStatusOut(
        session_id=session.id,
        status=session.status,
        report_md=report.report_md if report else None,
        citations_valid=report.citations_valid if report else None,
        low_confidence=session.low_confidence,
        faithfulness=report.faithfulness if report else None,
        answer_relevancy=report.answer_relevancy if report else None,
        hallucination_rate=report.hallucination_rate if report else None,
        metrics_pending=_metrics_pending(session, report, datetime.now(timezone.utc)),
        error=session.error,
    )


class EvidenceOut(BaseModel):
    claim: str | None = None
    content: str | None = None
    source_url: str | None = None
    source_chunk_id: int | None = None
    source_title: str | None = None
    retriever: str


@router.get("/research/{session_id}/evidence", response_model=list[EvidenceOut])
def get_evidence(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[EvidenceOut]:
    """Return the structured evidence persisted for a session (3.4). Empty until the run
    completes (evidence is written on success)."""
    session = db.get(ResearchSession, session_id)
    if session is None or session.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="session not found")

    rows = (
        db.query(EvidenceRow)
        .filter_by(session_id=session_id)
        .order_by(EvidenceRow.id)
        .all()
    )
    return [
        EvidenceOut(
            claim=r.claim,
            content=r.content,
            source_url=r.source_url,
            source_chunk_id=r.source_chunk_id,
            source_title=r.source_title,
            retriever=r.retriever,
        )
        for r in rows
    ]


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# How often the SSE stream re-reads the session status. A stage shorter than this may be
# skipped, which is fine: the UI marks every earlier stage as complete.
_STREAM_POLL_SECONDS = 1.0

# Own threads for those reads: the agents' LLM calls run in asyncio's default pool and can
# occupy all of it for minutes.
_progress_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="progress")


def _read_progress(session_id: int) -> dict | None:
    """The run's current status (plus its error, if failed), using a short-lived DB session.

    A run that ended without saving a final status (the database was down) is reported as
    failed, so nobody watches it forever."""
    active = frozenset(_active_runs)  # before the row: see `_settle_dead_runs`
    with SessionLocal() as db:
        session = db.get(ResearchSession, session_id)
        if session is None:
            return None
        if _settle_dead_runs([session], active):
            return {"status": "failed", "error": _GENERIC_RUN_ERROR}
        progress = {"status": session.status}
        if session.error:
            progress["error"] = session.error
        return progress


async def _progress_events(request: Request, session_id: int) -> AsyncIterator[str]:
    """Yield the current status, then each change, until the run ends or the client leaves."""
    loop = asyncio.get_running_loop()
    last = None
    while not await request.is_disconnected():
        progress = await loop.run_in_executor(
            _progress_pool, _read_progress, session_id
        )
        if progress is None:
            return
        if progress != last:
            yield _sse(progress)
            last = progress
        if progress["status"] in TERMINAL_STATUSES:
            return
        await asyncio.sleep(_STREAM_POLL_SECONDS)


@router.get("/research/{session_id}/stream")
def stream_research(
    session_id: int,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """SSE per-agent progress (3.5), read from the status the runner saves at every stage.
    Any number of clients can watch a run, and a late or reconnecting one starts from the
    current stage."""
    session = db.get(ResearchSession, session_id)
    if session is None or session.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="session not found")

    # FastAPI only closes `db` after the response is fully sent, i.e. when the run ends.
    # Close it now so an open stream doesn't hold a pooled connection.
    db.close()
    return StreamingResponse(
        _progress_events(request, session_id), media_type="text/event-stream"
    )
