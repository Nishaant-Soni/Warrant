"""Tests for the eval's own database (keeps users' uploads out of eval scores)."""

import os

import pytest

from app.config import settings
from app.db.models import Document
from app.db.session import SessionLocal, engine
from eval.database import eval_database_url, use_eval_database


def test_eval_database_is_a_sibling_of_the_app_database():
    url = eval_database_url("postgresql+psycopg://u:p@host:5432/research")
    assert url.database == "research_eval"
    assert (url.host, url.port, url.username) == ("host", 5432, "u")


@pytest.mark.skipif(
    os.environ.get("RUN_DB_TESTS") != "1", reason="requires RUN_DB_TESTS=1"
)
def test_app_documents_are_not_visible_to_the_eval():
    with SessionLocal() as db:
        db.add(Document(title="a user's upload", raw_text="private"))
        db.commit()
    try:
        name = use_eval_database()
        assert name == eval_database_url(settings.database_url).database
        with SessionLocal() as db:
            titles = [t for (t,) in db.query(Document.title)]
        assert "a user's upload" not in titles
        assert use_eval_database() == name  # safe to run again
    finally:
        SessionLocal.configure(bind=engine)
