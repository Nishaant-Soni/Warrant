"""POST /research tests (plan 3.1). Validation is DB-free; the happy path is DB-gated and
stubs the runner so the endpoint contract is exercised without invoking real LLM agents."""

import os

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

requires_db = pytest.mark.skipif(
    os.environ.get("RUN_DB_TESTS") != "1",
    reason="set RUN_DB_TESTS=1 with a running Postgres",
)


def test_empty_question_is_rejected(override_auth):
    # Validation fires before the handler body, so no DB is touched.
    client = TestClient(app)
    resp = client.post("/research", json={"question": ""})
    assert resp.status_code == 422


def test_overlong_question_is_rejected(override_auth):
    # Length cap enforced at the validation layer (before any LLM work), bounding token cost.
    from app.api.research import _MAX_QUESTION_CHARS

    client = TestClient(app)
    resp = client.post("/research", json={"question": "x" * (_MAX_QUESTION_CHARS + 1)})
    assert resp.status_code == 422


def test_list_research_clamps_limit_at_validation_layer(override_auth):
    """Validation: limit > max returns 422 (Pydantic Query constraint) — no DB needed.
    Belongs alongside the empty-question test as a pure schema check."""
    client = TestClient(app)
    resp = client.get("/research", params={"limit": 1000})
    assert resp.status_code == 422


def test_list_research_rejects_zero_or_negative_limit(override_auth):
    client = TestClient(app)
    assert client.get("/research", params={"limit": 0}).status_code == 422
    assert client.get("/research", params={"limit": -5}).status_code == 422


def _pending(completed_ago_s, faithfulness=None, answer_relevancy=None, report=True):
    # Transient (never-added) ORM objects: no DB needed.
    from datetime import datetime, timedelta, timezone

    from app.api.research import _metrics_pending
    from app.db.models import Report, ResearchSession

    now = datetime.now(timezone.utc)
    session = ResearchSession(
        completed_at=None
        if completed_ago_s is None
        else now - timedelta(seconds=completed_ago_s)
    )
    rep = (
        Report(faithfulness=faithfulness, answer_relevancy=answer_relevancy)
        if report
        else None
    )
    return _metrics_pending(session, rep, now)


def test_metrics_pending_while_unscored_inside_window():
    assert _pending(completed_ago_s=5) is True


def test_metrics_not_pending_once_window_passes():
    # The cap: an unscored report stops being "pending" so the UI stops polling.
    from app.api.research import _SCORING_WINDOW

    assert _pending(completed_ago_s=_SCORING_WINDOW.total_seconds() + 1) is False


def test_metrics_not_pending_once_any_score_lands():
    assert _pending(completed_ago_s=5, faithfulness=0.9) is False
    assert _pending(completed_ago_s=5, answer_relevancy=0.8) is False


def test_metrics_not_pending_without_report_or_completion_time():
    assert _pending(completed_ago_s=5, report=False) is False
    assert _pending(completed_ago_s=None) is False


@requires_db
def test_get_research_reports_metrics_pending_then_scores(override_auth):
    from datetime import datetime, timezone

    from app.db.models import Report, ResearchSession
    from app.db.session import SessionLocal
    from tests.conftest import FAKE_USER_ID

    with SessionLocal() as db:
        session = ResearchSession(
            question="Q",
            status="done",
            user_id=FAKE_USER_ID,
            completed_at=datetime.now(timezone.utc),
        )
        db.add(session)
        db.flush()
        db.add(Report(session_id=session.id, report_md="# R", citations_valid=True))
        db.commit()
        session_id = session.id

    client = TestClient(app)

    # Just finished, not yet scored: pending, no values.
    body = client.get(f"/research/{session_id}").json()
    assert body["metrics_pending"] is True
    assert body["faithfulness"] is None

    # Background scorer lands: values returned, no longer pending.
    with SessionLocal() as db:
        report = db.query(Report).filter_by(session_id=session_id).one()
        report.faithfulness = 0.95
        report.answer_relevancy = 0.9
        report.hallucination_rate = 0.05
        db.commit()

    body = client.get(f"/research/{session_id}").json()
    assert body["metrics_pending"] is False
    assert body["faithfulness"] == 0.95
    assert body["answer_relevancy"] == 0.9
    assert body["hallucination_rate"] == 0.05


class _FakeRequest:
    """Stands in for the Request the stream checks; `connected_polls` = polls before leaving."""

    def __init__(self, connected_polls=1000):
        self._left = connected_polls

    async def is_disconnected(self):
        self._left -= 1
        return self._left < 0


def _collect_streams(monkeypatch, read_progress, *requests):
    """Run one progress stream per request concurrently; return each one's events."""
    import asyncio
    import json

    import app.api.research as research

    monkeypatch.setattr(research, "_read_progress", read_progress)
    monkeypatch.setattr(research, "_STREAM_POLL_SECONDS", 0.01)

    async def _one(request):
        return [
            json.loads(event.removeprefix("data: "))
            async for event in research._progress_events(request, 1)
        ]

    async def _all():
        return await asyncio.wait_for(
            asyncio.gather(*(_one(r) for r in requests)), timeout=5
        )

    return asyncio.run(_all())


def test_stream_emits_each_status_change_once(monkeypatch):
    statuses = iter(["planning", "planning", "researching", "researching", "done"])
    [events] = _collect_streams(
        monkeypatch, lambda _id: {"status": next(statuses)}, _FakeRequest()
    )
    assert [e["status"] for e in events] == ["planning", "researching", "done"]


def test_two_streams_of_one_run_both_see_every_stage(monkeypatch):
    # Regression: a shared queue split the events between tabs and left one hanging.
    import time

    start = time.monotonic()

    def _read(_id):
        stage = int((time.monotonic() - start) / 0.2)
        return {"status": ["planning", "writing", "done"][min(stage, 2)]}

    streams = _collect_streams(monkeypatch, _read, _FakeRequest(), _FakeRequest())
    for events in streams:
        assert [e["status"] for e in events] == ["planning", "writing", "done"]


def test_stream_carries_the_error_of_a_failed_run(monkeypatch):
    failed = {"status": "failed", "error": "The research run failed."}
    [events] = _collect_streams(monkeypatch, lambda _id: failed, _FakeRequest())
    assert events == [failed]


def test_stream_stops_when_the_client_disconnects(monkeypatch):
    [events] = _collect_streams(
        monkeypatch, lambda _id: {"status": "planning"}, _FakeRequest(connected_polls=2)
    )
    assert events == [{"status": "planning"}]


@requires_db
def test_open_stream_follows_the_run_without_holding_a_connection(
    monkeypatch, override_auth
):
    import app.api.research as research
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal, engine
    from tests.conftest import FAKE_USER_ID

    with SessionLocal() as db:
        session = ResearchSession(question="Q", status="planning", user_id=FAKE_USER_ID)
        db.add(session)
        db.commit()
        session_id = session.id

    monkeypatch.setattr(research, "_active_runs", {session_id})
    real_read = research._read_progress
    held = []

    def _read_then_advance(sid):
        held.append(engine.pool.checkedout())  # before this poll opens its own session
        progress = real_read(sid)
        with SessionLocal() as db:
            db.get(ResearchSession, sid).status = "done"
            db.commit()
        return progress

    monkeypatch.setattr(research, "_read_progress", _read_then_advance)
    monkeypatch.setattr(research, "_STREAM_POLL_SECONDS", 0.01)

    resp = TestClient(app).get(f"/research/{session_id}/stream")

    assert resp.status_code == 200
    assert resp.text.index('"status": "planning"') < resp.text.index('"status": "done"')
    assert held == [0, 0]


@requires_db
def test_start_research_returns_id_and_creates_session(monkeypatch, override_auth):
    # Stub the runner so the background task doesn't run the real graph.
    import app.api.research as research

    async def _stub_run(*args, **kwargs):
        return None

    monkeypatch.setattr(research, "run_research", _stub_run)

    from app.db.models import ResearchSession
    from app.db.session import SessionLocal

    # Satisfy startup guards — lifespan checks these before touching the DB.
    monkeypatch.setattr(settings, "jwt_secret", "test-secret-for-lifespan-check")
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    monkeypatch.setattr(settings, "tavily_api_key", "tvly-test")

    # Context-manager use triggers the lifespan -> applies the schema.
    with TestClient(app) as client:
        resp = client.post("/research", json={"question": "What is RAG?"})

    assert resp.status_code == 202
    session_id = resp.json()["session_id"]
    assert isinstance(session_id, int)

    with SessionLocal() as db:
        session = db.get(ResearchSession, session_id)
        assert session is not None
        assert session.question == "What is RAG?"
        assert session.status == "planning"


@requires_db
def test_get_research_missing_returns_404(override_auth):
    client = TestClient(app)
    assert client.get("/research/999999").status_code == 404


@requires_db
def test_get_research_before_and_after_completion(monkeypatch, override_auth):
    import app.api.research as research
    from app.db.models import Report, ResearchSession
    from app.db.session import SessionLocal
    from tests.conftest import FAKE_USER_ID

    with SessionLocal() as db:
        session = ResearchSession(
            question="Q", status="researching", user_id=FAKE_USER_ID
        )
        db.add(session)
        db.commit()
        session_id = session.id
    monkeypatch.setattr(research, "_active_runs", {session_id})  # the run is going

    client = TestClient(app)

    # Before completion: non-done status, no report.
    body = client.get(f"/research/{session_id}").json()
    assert body["status"] == "researching"
    assert body["report_md"] is None
    assert body["citations_valid"] is None

    # Complete it (mark done + attach a report + a low-confidence flag).
    with SessionLocal() as db:
        session = db.get(ResearchSession, session_id)
        session.status = "done"
        session.low_confidence = True
        db.add(
            Report(session_id=session_id, report_md="# Report", citations_valid=True)
        )
        db.commit()

    body = client.get(f"/research/{session_id}").json()
    assert body["status"] == "done"
    assert body["report_md"] == "# Report"
    assert body["citations_valid"] is True
    assert body["low_confidence"] is True


@requires_db
def test_get_evidence_returns_web_and_rag_items(override_auth):
    from app.db.models import Chunk, Document
    from app.db.models import Evidence as EvidenceRow
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal
    from tests.conftest import FAKE_USER_ID

    with SessionLocal() as db:
        # A rag evidence item references a real chunk (FK), so seed a document + chunk.
        doc = Document(raw_text="t")
        db.add(doc)
        db.flush()
        chunk = Chunk(document_id=doc.id, chunk_index=0, content="c")
        db.add(chunk)
        db.flush()
        chunk_id = chunk.id

        session = ResearchSession(question="Q", status="done", user_id=FAKE_USER_ID)
        db.add(session)
        db.flush()
        session_id = session.id
        db.add(
            EvidenceRow(
                session_id=session_id,
                content="web fact",
                source_url="https://example.com",
                retriever="web",
            )
        )
        db.add(
            EvidenceRow(
                session_id=session_id,
                content="doc fact",
                source_chunk_id=chunk_id,
                retriever="rag",
            )
        )
        db.commit()

    client = TestClient(app)
    items = client.get(f"/research/{session_id}/evidence").json()
    assert len(items) == 2
    web = next(i for i in items if i["retriever"] == "web")
    assert web["source_url"] == "https://example.com"
    rag = next(i for i in items if i["retriever"] == "rag")
    assert rag["source_chunk_id"] == chunk_id


@requires_db
def test_list_research_returns_recent_first_with_summary_shape(
    monkeypatch, override_auth
):
    """Plan 5.7: the sidebar query. Three sessions inserted in order; the list returns them
    newest-first, with the slim summary shape (no report_md / citations_valid)."""
    import app.api.research as research
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal
    from tests.conftest import FAKE_USER_ID

    with SessionLocal() as db:
        sessions = [
            ResearchSession(question=q, status=status, user_id=FAKE_USER_ID)
            for q, status in [
                ("first question", "done"),
                ("second question", "researching"),
                ("third question", "planning"),
            ]
        ]
        db.add_all(sessions)
        db.commit()
        monkeypatch.setattr(research, "_active_runs", {s.id for s in sessions})

    client = TestClient(app)
    rows = client.get("/research").json()

    assert [r["question"] for r in rows] == [
        "third question",
        "second question",
        "first question",
    ]
    # Summary shape only — confirm report_md / citations_valid are NOT leaking from this
    # endpoint (those live on the detail endpoint).
    keys = set(rows[0].keys())
    assert {"session_id", "question", "status", "low_confidence", "created_at"} <= keys
    assert "report_md" not in keys
    assert "citations_valid" not in keys


@requires_db
def test_list_research_honors_explicit_limit(override_auth):
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal
    from tests.conftest import FAKE_USER_ID

    with SessionLocal() as db:
        for i in range(5):
            db.add(
                ResearchSession(question=f"q{i}", status="done", user_id=FAKE_USER_ID)
            )
        db.commit()

    client = TestClient(app)
    rows = client.get("/research", params={"limit": 2}).json()

    assert len(rows) == 2
    assert [r["question"] for r in rows] == ["q4", "q3"]  # newest two


@requires_db
def test_list_research_empty_set_returns_empty_list(override_auth):
    client = TestClient(app)
    resp = client.get("/research")
    assert resp.status_code == 200
    assert resp.json() == []


@requires_db
def test_stream_of_finished_run_sends_status_and_ends(override_auth):
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal
    from tests.conftest import FAKE_USER_ID

    with SessionLocal() as db:
        session = ResearchSession(question="Q", status="done", user_id=FAKE_USER_ID)
        db.add(session)
        db.commit()
        session_id = session.id

    client = TestClient(app)
    resp = client.get(f"/research/{session_id}/stream")
    assert resp.status_code == 200
    assert '"status": "done"' in resp.text


@requires_db
def test_stream_missing_session_returns_404(override_auth):
    client = TestClient(app)
    assert client.get("/research/999999/stream").status_code == 404


@requires_db
def test_run_that_died_without_a_final_status_is_streamed_as_failed(override_auth):
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal
    from tests.conftest import FAKE_USER_ID

    with SessionLocal() as db:
        session = ResearchSession(
            question="Q", status="researching", user_id=FAKE_USER_ID
        )
        db.add(session)
        db.commit()
        session_id = session.id

    resp = TestClient(app).get(f"/research/{session_id}/stream")
    assert '"status": "failed"' in resp.text


def test_progress_reads_do_not_wait_for_the_default_thread_pool(monkeypatch):
    # The agents' LLM calls share asyncio's default pool; a full pool must not stall progress.
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import app.api.research as research

    monkeypatch.setattr(research, "_read_progress", lambda _id: {"status": "done"})
    release = threading.Event()

    async def _body():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        blocker = loop.run_in_executor(None, release.wait)
        try:
            stream = research._progress_events(_FakeRequest(), 1)
            return await asyncio.wait_for(anext(stream), timeout=2)
        finally:
            release.set()
            await blocker

    assert '"done"' in asyncio.run(_body())


def _dead_run(status: str = "researching") -> int:
    """A run row that is not finished, for a run that is not going (it died)."""
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal
    from tests.conftest import FAKE_USER_ID

    with SessionLocal() as db:
        session = ResearchSession(question="Q", status=status, user_id=FAKE_USER_ID)
        db.add(session)
        db.commit()
        return session.id


def _saved(session_id: int):
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal

    with SessionLocal() as db:
        return db.get(ResearchSession, session_id)


@requires_db
def test_dead_run_is_failed_in_the_detail_and_saved(override_auth):
    from app.graph.runner import _GENERIC_RUN_ERROR

    session_id = _dead_run()
    body = TestClient(app).get(f"/research/{session_id}").json()
    assert body["status"] == "failed"
    assert body["error"] == _GENERIC_RUN_ERROR
    assert body["low_confidence"] is False

    saved = _saved(session_id)
    assert saved.status == "failed"
    assert saved.error == _GENERIC_RUN_ERROR
    assert saved.completed_at is not None


@requires_db
def test_dead_run_is_failed_in_the_list_and_active_runs_are_not(
    monkeypatch, override_auth
):
    import app.api.research as research

    dead_id = _dead_run()
    running_id = _dead_run("writing")
    monkeypatch.setattr(research, "_active_runs", {running_id})

    rows = {r["session_id"]: r for r in TestClient(app).get("/research").json()}
    assert rows[dead_id]["status"] == "failed"
    assert rows[running_id]["status"] == "writing"
    assert _saved(dead_id).status == "failed"
    assert _saved(running_id).status == "writing"


@requires_db
def test_dead_run_is_failed_even_if_saving_that_fails(monkeypatch, override_auth):
    import app.api.research as research

    session_id = _dead_run()

    def _down():
        raise RuntimeError("database unreachable")

    # Only the helper's own write fails; the request's read still works.
    monkeypatch.setattr(research, "SessionLocal", _down)
    body = TestClient(app).get(f"/research/{session_id}").json()
    assert body["status"] == "failed"
    assert _saved(session_id).status == "researching"


def test_new_run_is_active_before_it_is_saved(monkeypatch, override_auth):
    import app.api.research as research

    async def _stub_run(*args, **kwargs):
        return None

    class _FakeDB:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def add(self, obj):
            self.obj = obj

        def flush(self):
            self.obj.id = 7

        def commit(self):
            # Another request may read the row from now on.
            assert 7 in research._active_runs

    monkeypatch.setattr(research, "run_research", _stub_run)
    monkeypatch.setattr(research, "SessionLocal", _FakeDB)
    monkeypatch.setattr(research, "_active_runs", set())

    resp = TestClient(app).post("/research", json={"question": "What is RAG?"})
    assert resp.status_code == 202
    assert resp.json()["session_id"] == 7


def test_new_run_is_not_left_active_if_saving_it_fails(monkeypatch, override_auth):
    import app.api.research as research

    class _FailingDB:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def add(self, obj):
            self.obj = obj

        def flush(self):
            self.obj.id = 8

        def commit(self):
            raise RuntimeError("database unreachable")

    monkeypatch.setattr(research, "SessionLocal", _FailingDB)
    monkeypatch.setattr(research, "_active_runs", set())

    with pytest.raises(RuntimeError):
        TestClient(app).post("/research", json={"question": "What is RAG?"})
    assert research._active_runs == set()
