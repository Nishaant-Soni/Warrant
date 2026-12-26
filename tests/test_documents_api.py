"""List and delete documents: scoped to the owner, and past evidence survives a delete."""

import os

import pytest
from fastapi.testclient import TestClient

from app.main import app

requires_db = pytest.mark.skipif(
    os.environ.get("RUN_DB_TESTS") != "1",
    reason="set RUN_DB_TESTS=1 with a running Postgres",
)


def test_browser_may_send_delete():
    # The UI calls the API cross-origin, so DELETE must pass the CORS preflight.
    resp = TestClient(app).options(
        "/documents/1",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "DELETE",
        },
    )
    assert resp.status_code == 200


def test_list_and_delete_require_login():
    client = TestClient(app)
    assert client.get("/documents").status_code == 401
    assert client.delete("/documents/1").status_code == 401


def _add_document(user_id, title, chunks=1):
    from app.db.models import Chunk, Document
    from app.db.session import SessionLocal

    with SessionLocal() as db:
        doc = Document(raw_text="t", title=title, user_id=user_id)
        db.add(doc)
        db.flush()
        db.add_all(
            Chunk(document_id=doc.id, chunk_index=i, content=f"c{i}")
            for i in range(chunks)
        )
        db.commit()
        return doc.id


def _other_user_id():
    from app.db.models import User
    from app.db.session import SessionLocal

    with SessionLocal() as db:
        user = User(email="other@example.com", hashed_pw="x")
        db.add(user)
        db.commit()
        return user.id


@requires_db
def test_list_returns_only_own_documents_newest_first(override_auth):
    _add_document(override_auth.id, "old.txt", chunks=2)
    _add_document(override_auth.id, "new.txt", chunks=0)
    _add_document(_other_user_id(), "private.txt")

    docs = TestClient(app).get("/documents").json()
    assert [(d["title"], d["chunks"]) for d in docs] == [("new.txt", 0), ("old.txt", 2)]


@requires_db
def test_delete_removes_chunks_and_keeps_past_evidence(override_auth):
    from app.db.models import Chunk, Document, Evidence, ResearchSession
    from app.db.session import SessionLocal

    doc_id = _add_document(override_auth.id, "notes.txt")
    with SessionLocal() as db:
        chunk_id = db.query(Chunk.id).filter_by(document_id=doc_id).scalar()
        session = ResearchSession(question="Q", status="done", user_id=override_auth.id)
        db.add(session)
        db.flush()
        session_id = session.id
        db.add(
            Evidence(
                session_id=session_id,
                content="c0",
                source_chunk_id=chunk_id,
                source_title="notes.txt (passage 1)",
                retriever="rag",
            )
        )
        db.commit()

    client = TestClient(app)
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get("/documents").json() == []
    with SessionLocal() as db:
        assert db.query(Document).count() == 0
        assert db.query(Chunk).count() == 0

    [item] = client.get(f"/research/{session_id}/evidence").json()
    assert item["content"] == "c0"
    assert item["source_title"] == "notes.txt (passage 1)"
    assert item["source_chunk_id"] is None

    assert client.delete(f"/documents/{doc_id}").status_code == 404  # already gone


@requires_db
def test_cannot_delete_another_users_document(override_auth):
    from app.db.models import Document
    from app.db.session import SessionLocal

    doc_id = _add_document(_other_user_id(), "private.txt")
    assert TestClient(app).delete(f"/documents/{doc_id}").status_code == 404
    with SessionLocal() as db:
        assert db.get(Document, doc_id) is not None
