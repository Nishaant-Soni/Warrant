"""Shared async graph runner (plan 3.1/3.2, consolidating Phase 2's run_once).

Drives one research run for an already-created session: streams the graph, updates the
session status as each node starts (the SSE endpoint reads progress from that row), and
persists the final evidence/report on success (or records `failed` + the error on
exception).

The session row is the **caller's** responsibility — this never creates it. Runs are not
resumable: an interrupted run is marked `failed` at the next startup.
"""

import asyncio
import functools
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from sqlalchemy import select

from app.config import settings
from app.db.models import Chunk
from app.db.models import Evidence as EvidenceRow
from app.db.models import Report, ResearchSession
from app.db.session import SessionLocal
from app.graph.build import build_graph

logger = logging.getLogger(__name__)

# Surfaced to the client (status row + SSE) on failure. The real exception (with traceback)
# goes to the logs via `logger.exception`; raw exception text is not exposed to the client,
# since it can carry internal detail (DB errors, library internals, stack context).
_GENERIC_RUN_ERROR = "The research run failed. Please try again."

# Waits before each attempt to save the `failed` status. The run may have failed *because* the
# database is briefly unreachable, so one immediate attempt is not enough.
_FAILED_STATUS_DELAYS = (0, 2, 10)

# Own threads for this module's database writes: when the database is slow or unreachable,
# a write blocks one of these, not the event loop (and every request and stream with it).
# Not asyncio's default pool, which the agents' LLM calls can fill for minutes.
_db_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="runner-db")

# Strong refs so background scoring tasks aren't GC'd mid-run.
_scoring_tasks: set = set()

# Graph node name (build.py) -> session status (PRD §9). We drive status off
# `astream_events` `on_chain_start`, which fires when a node *begins*, so the status names the
# *currently-running* stage: planning -> researching -> critiquing -> writing -> validating ->
# done, and the critic loop-back correctly re-shows researching/critiquing on each pass
# (verified empirically against langgraph 0.6.x). The SSE stream (3.5) reads this status.
_NODE_STATUS = {
    "planner": "planning",
    "researcher": "researching",
    "critic": "critiquing",
    "writer": "writing",
    "validator": "validating",
}


def build_initial_state(
    session_id: str,
    question: str,
    max_iterations: int | None = None,
    user_id: int | None = None,
    allow_all_users: bool = False,
) -> dict:
    """Initial `ResearchState` for a new run. Public so the eval harness can build the same
    state without going through `run_research` (which writes a DB session row).

    `max_iterations` overrides `settings.max_iterations` per call — set to `0` to disable
    the critic loop-back (the critic node still runs but the conditional edge never
    routes back to the researcher). Used by the C2 critic-loop A/B (plan 4.7).

    `user_id` scopes RAG retrieval to that user's documents. `allow_all_users` must be set
    True for the eval/offline path (where `user_id` is None) so `rag_retrieve` will run; the
    per-user API path leaves both at their per-user defaults (fail-closed — see rag.py)."""
    return {
        "session_id": session_id,
        "question": question,
        "plan": [],
        "evidence": [],
        "draft_findings": "",
        "critique": None,
        "iteration": 0,
        "max_iterations": (
            max_iterations if max_iterations is not None else settings.max_iterations
        ),
        "report_md": "",
        "citations_valid": False,
        "low_confidence": False,
        "stripped_fraction": 0.0,
        "user_id": user_id,
        "allow_all_users": allow_all_users,
    }


def _update_session(session_id, **fields) -> None:
    """A short synchronous UPDATE. The DB layer is sync, so `run_research` runs this on
    `_db_pool` (see `_in_db_thread`), never on the event loop."""
    with SessionLocal() as db:
        session = db.get(ResearchSession, session_id)
        for key, value in fields.items():
            setattr(session, key, value)
        db.commit()


def _persist_result(session_id, final: dict) -> None:
    """On success: write the evidence + report rows and close the session out as `done`,
    carrying the citation validator's low_confidence/stripped_fraction signal onto the row."""
    evidence = final["evidence"]
    with SessionLocal() as db:
        # Guard: drop any source_chunk_id that no longer resolves to a real chunk row before
        # inserting, so a stale reference (e.g. the document was replaced mid-run)
        # degrades to an unlinked evidence row instead of failing the whole persist on the
        # evidence_source_chunk_id_fkey FK. The row's content is still kept.
        wanted = {e.source_chunk_id for e in evidence if e.source_chunk_id is not None}
        valid_chunk_ids: set[int] = set()
        if wanted:
            valid_chunk_ids = set(
                db.scalars(select(Chunk.id).where(Chunk.id.in_(wanted))).all()
            )
        for ev in evidence:
            chunk_id = ev.source_chunk_id
            if chunk_id is not None and chunk_id not in valid_chunk_ids:
                logger.warning(
                    "session %s: evidence references missing chunk %s; storing it unlinked",
                    session_id,
                    chunk_id,
                )
                chunk_id = None
            db.add(
                EvidenceRow(
                    session_id=session_id,
                    claim=ev.claim,
                    content=ev.content,
                    source_url=ev.source_url,
                    source_chunk_id=chunk_id,
                    source_title=ev.source_title,
                    retriever=ev.retriever,
                )
            )
        db.add(
            Report(
                session_id=session_id,
                report_md=final["report_md"],
                citations_valid=final["citations_valid"],
            )
        )
        session = db.get(ResearchSession, session_id)
        session.status = "done"
        session.completed_at = datetime.now(timezone.utc)
        session.plan = final["plan"]
        session.low_confidence = final["low_confidence"]
        session.stripped_fraction = final["stripped_fraction"]
        db.commit()


def _schedule_scoring(
    session_id: int, question: str, evidence: list, report_md: str
) -> None:
    """Fire a background asyncio task that runs the Ragas scorer in a threadpool.

    Called right after _persist_result so the run is already marked 'done' before
    scoring starts. Scoring failure never affects the run — it's caught inside score_run.
    """
    from app.scoring.ragas import score_run

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None, score_run, session_id, question, report_md, evidence
        )

    task = asyncio.create_task(_run())
    _scoring_tasks.add(task)
    task.add_done_callback(_scoring_tasks.discard)


async def _in_db_thread(fn, *args, **kwargs):
    """Run a blocking database write on `_db_pool` and wait for it."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_db_pool, functools.partial(fn, *args, **kwargs))


async def run_research(session_id, question, user_id: int | None = None) -> dict | None:
    """Run the graph for an already-created session. Returns the final state, or `None` on
    failure — the failure is recorded on the session row (status `failed` + error), not
    raised, because this runs as a fire-and-forget task."""
    graph = build_graph()
    try:
        async for ev in graph.astream_events(
            build_initial_state(str(session_id), question, user_id=user_id),
            version="v2",
        ):
            if ev["event"] == "on_chain_start":
                status = _NODE_STATUS.get(ev.get("name"))
                if status:
                    await _in_db_thread(_update_session, session_id, status=status)
            elif ev["event"] == "on_chain_end" and not ev["parent_ids"]:
                final = ev["data"]["output"]  # the graph itself finished: full state
        try:
            await _in_db_thread(_persist_result, session_id, final)
        except Exception as persist_exc:
            # Transient DB error — the transaction fully rolled back so retrying is safe.
            logger.warning(
                "persist failed for session %s, retrying once: %s",
                session_id,
                persist_exc,
            )
            # Propagates to the outer handler if it fails again.
            await _in_db_thread(_persist_result, session_id, final)
        _schedule_scoring(session_id, question, final["evidence"], final["report_md"])
        return final
    except Exception:
        # Full traceback (incl. the real exception) goes to the logs; the client only ever
        # sees the generic message, so internal detail isn't leaked through status/SSE.
        logger.exception("research run %s failed", session_id)
        for delay in _FAILED_STATUS_DELAYS:
            await asyncio.sleep(delay)
            try:
                await _in_db_thread(
                    _update_session,
                    session_id,
                    status="failed",
                    error=_GENERIC_RUN_ERROR,
                )
                break
            except Exception:
                logger.exception("could not mark session %s as failed", session_id)
        return None
