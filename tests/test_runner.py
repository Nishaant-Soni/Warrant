"""Shared runner tests (plan 3.1/3.2): status lifecycle, final persist, clean failure,
and per-stage status updates. DB-gated (real Postgres); the graph nodes are
stubbed so no LLM is needed."""

import asyncio
import os

import pytest

from app.graph import build
from app.graph.state import Critique

requires_db = pytest.mark.skipif(
    os.environ.get("RUN_DB_TESTS") != "1",
    reason="set RUN_DB_TESTS=1 with a running Postgres",
)


def _stub_nodes(monkeypatch):
    monkeypatch.setattr(build, "planner_node", lambda s: {"plan": ["q1"]})
    monkeypatch.setattr(
        build, "researcher_node", lambda s: {"evidence": [], "draft_findings": "d"}
    )
    monkeypatch.setattr(
        build,
        "critic_node",
        lambda s: {
            "critique": Critique(groundedness=0.9, needs_more_research=False, gaps=[])
        },
    )
    monkeypatch.setattr(build, "writer_node", lambda s: {"report_md": "report"})
    monkeypatch.setattr(
        build,
        "citation_validator_node",
        lambda s: {
            "citations_valid": True,
            "low_confidence": False,
            "stripped_fraction": 0.0,
        },
    )


def _new_session(question="Q"):
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal

    with SessionLocal() as db:
        session = ResearchSession(question=question, status="planning")
        db.add(session)
        db.commit()
        return session.id


def _record_statuses(monkeypatch) -> list:
    """Record each status the runner saves mid-run (what the SSE stream reads)."""
    from app.graph import runner

    real, statuses = runner._update_session, []

    def _spy(session_id, **fields):
        statuses.append(fields["status"])
        real(session_id, **fields)

    monkeypatch.setattr(runner, "_update_session", _spy)
    return statuses


def _record_scoring(monkeypatch) -> list:
    """Replace the background Ragas scorer with a recorder, so runner tests never make
    real judge calls (ragas + a real key may be present in a dev env)."""
    from app.graph import runner

    calls: list = []
    monkeypatch.setattr(runner, "_schedule_scoring", lambda *args: calls.append(args))
    return calls


@requires_db
def test_run_research_drives_status_persists_and_emits(monkeypatch):
    _stub_nodes(monkeypatch)
    scoring_calls = _record_scoring(monkeypatch)
    statuses = _record_statuses(monkeypatch)
    from app.db.models import Report, ResearchSession
    from app.db.session import SessionLocal
    from app.graph.runner import run_research

    session_id = _new_session()

    final = asyncio.run(run_research(session_id, "Q"))
    assert final is not None
    assert final["citations_valid"] is True

    # Session closed out as done, with the low-confidence signal persisted.
    with SessionLocal() as db:
        session = db.get(ResearchSession, session_id)
        assert session.status == "done"
        assert session.completed_at is not None
        assert session.plan == ["q1"]
        assert session.low_confidence is False
        assert session.stripped_fraction == 0.0
        report = db.query(Report).filter_by(session_id=session_id).one()
        assert report.report_md == "report"
        assert report.citations_valid is True

    # Per-run Ragas scoring is scheduled once, after a successful persist.
    assert scoring_calls == [(session_id, "Q", final["evidence"], "report")]

    assert statuses == [
        "planning",
        "researching",
        "critiquing",
        "writing",
        "validating",
    ]


@requires_db
def test_persist_nulls_dangling_chunk_reference():
    """A source_chunk_id with no chunk row must not FK-fail the whole persist (the bug we hit
    on a stale run) — it degrades to an unlinked row; valid references are kept."""
    from app.db.models import Chunk, Document
    from app.db.models import Evidence as EvidenceRow
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal
    from app.graph.runner import _persist_result
    from app.models.evidence import Evidence

    with SessionLocal() as db:
        doc = Document(raw_text="t")
        db.add(doc)
        db.flush()
        chunk = Chunk(document_id=doc.id, chunk_index=0, content="c")
        db.add(chunk)
        db.flush()
        valid_chunk_id = chunk.id
        session = ResearchSession(question="Q", status="validating")
        db.add(session)
        db.commit()
        session_id = session.id

    final = {
        "evidence": [
            Evidence(content="web", source_url="https://e.com", retriever="web"),
            Evidence(
                content="good rag",
                source_chunk_id=valid_chunk_id,
                source_title="notes.pdf (passage 1)",
                retriever="rag",
            ),
            Evidence(
                content="dangling rag",
                source_chunk_id=valid_chunk_id + 999,  # no such chunk
                retriever="rag",
            ),
        ],
        "report_md": "# R",
        "citations_valid": True,
        "low_confidence": False,
        "stripped_fraction": 0.0,
        "plan": ["q"],
    }

    _persist_result(session_id, final)  # must NOT raise

    with SessionLocal() as db:
        rows = {
            r.content: r
            for r in db.query(EvidenceRow).filter_by(session_id=session_id).all()
        }
        assert len(rows) == 3
        assert rows["good rag"].source_chunk_id == valid_chunk_id  # valid kept
        assert rows["good rag"].source_title == "notes.pdf (passage 1)"
        assert rows["dangling rag"].source_chunk_id is None  # dangling nulled
        assert rows["dangling rag"].retriever == "rag"  # content/retriever preserved
        assert db.get(ResearchSession, session_id).status == "done"


@requires_db
def test_deleting_chunk_nulls_evidence_reference():
    """ON DELETE SET NULL: deleting a referenced chunk unlinks the evidence row rather than
    being blocked by the FK (or cascading the evidence away)."""
    from app.db.models import Chunk, Document
    from app.db.models import Evidence as EvidenceRow
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal

    with SessionLocal() as db:
        doc = Document(raw_text="t")
        db.add(doc)
        db.flush()
        chunk = Chunk(document_id=doc.id, chunk_index=0, content="c")
        db.add(chunk)
        db.flush()
        chunk_id = chunk.id
        session = ResearchSession(question="Q", status="done")
        db.add(session)
        db.flush()
        ev = EvidenceRow(
            session_id=session.id,
            content="x",
            source_chunk_id=chunk_id,
            retriever="rag",
        )
        db.add(ev)
        db.commit()
        ev_id = ev.id

    with SessionLocal() as db:
        db.delete(db.get(Chunk, chunk_id))
        db.commit()

    with SessionLocal() as db:
        ev = db.get(EvidenceRow, ev_id)
        assert ev is not None  # row survives the chunk deletion
        assert ev.source_chunk_id is None  # reference nulled, not blocked


@requires_db
def test_run_research_records_failure(monkeypatch):
    _stub_nodes(monkeypatch)

    def _boom(state):
        raise RuntimeError("boom")

    monkeypatch.setattr(build, "critic_node", _boom)
    scoring_calls = _record_scoring(monkeypatch)
    statuses = _record_statuses(monkeypatch)

    from app.db.models import ResearchSession
    from app.db.session import SessionLocal
    from app.graph.runner import run_research

    session_id = _new_session()

    # failure is recorded, not raised
    assert asyncio.run(run_research(session_id, "Q")) is None

    from app.graph.runner import _GENERIC_RUN_ERROR

    with SessionLocal() as db:
        session = db.get(ResearchSession, session_id)
        assert session.status == "failed"
        # Generic message surfaced; raw exception text ("boom") is NOT leaked to the client.
        assert session.error == _GENERIC_RUN_ERROR
        assert "boom" not in (session.error or "")

    assert statuses[-1] == "failed"
    assert scoring_calls == []  # a failed run is never scored


@requires_db
def test_run_research_keeps_evidence_from_both_passes(monkeypatch):
    """The final state comes from the graph's own end event; it must hold the evidence merged
    across a critic loop-back, not just the last node's output."""
    from app.graph.runner import run_research
    from app.models.evidence import Evidence

    _stub_nodes(monkeypatch)
    _record_scoring(monkeypatch)
    passes: list[int] = []

    def _researcher(state):
        passes.append(1)
        n = len(passes)
        return {
            "evidence": [
                Evidence(
                    content=f"e{n}", source_url=f"https://e{n}.com", retriever="web"
                )
            ],
            "draft_findings": "d",
        }

    monkeypatch.setattr(build, "researcher_node", _researcher)
    monkeypatch.setattr(
        build,
        "critic_node",
        lambda s: {
            "critique": Critique(
                groundedness=0.2, needs_more_research=True, gaps=["g1", "g2"]
            )
        },
    )

    final = asyncio.run(run_research(_new_session(), "Q"))
    assert final is not None
    assert [e.content for e in final["evidence"]] == ["e1", "e2"]


def test_failed_status_is_retried_when_the_database_is_down(monkeypatch):
    from app.graph import runner

    class _Graph:
        def astream_events(self, *args, **kwargs):
            raise RuntimeError("boom")

    attempts = []

    def _flaky_update(session_id, **fields):
        attempts.append(fields["status"])
        if len(attempts) == 1:
            raise ConnectionError("database down")

    monkeypatch.setattr(runner, "build_graph", _Graph)
    monkeypatch.setattr(runner, "_update_session", _flaky_update)
    monkeypatch.setattr(runner, "_FAILED_STATUS_DELAYS", (0, 0, 0))

    assert asyncio.run(runner.run_research(1, "Q")) is None
    assert attempts == ["failed", "failed"]


def test_a_hanging_database_write_does_not_block_the_event_loop(monkeypatch):
    import threading

    from app.graph import runner

    class _Graph:
        async def astream_events(self, *args, **kwargs):
            yield {"event": "on_chain_start", "name": "planner", "parent_ids": ["r"]}
            raise RuntimeError("boom")  # skip persisting; ends on the failed status

    release = threading.Event()
    writes = []

    def _hanging_update(session_id, **fields):
        writes.append(fields["status"])
        if fields["status"] == "planning":
            assert release.wait(5), "the test never released the write"

    monkeypatch.setattr(runner, "build_graph", _Graph)
    monkeypatch.setattr(runner, "_update_session", _hanging_update)

    async def _main():
        run = asyncio.create_task(runner.run_research(1, "Q"))
        ticks = 0
        while not writes:  # wait until the stage write has started
            await asyncio.sleep(0.01)
        for _ in range(5):  # the loop still runs other work while that write hangs
            await asyncio.sleep(0.01)
            ticks += 1
        assert not run.done()
        release.set()
        return ticks, await run

    ticks, result = asyncio.run(_main())
    assert ticks == 5
    assert result is None
    assert writes == ["planning", "failed"]
