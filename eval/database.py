"""Give the eval its own database.

The eval corpus is ingested without an owner and retrieval runs unscoped, so it searches
every document in the database it is pointed at. Running against the app's database would
let users' uploads leak into the scores. The eval therefore uses a sibling database on the
same server, named `<app database>_eval`, created on first use.
"""

import psycopg
from psycopg import sql
from sqlalchemy import create_engine
from sqlalchemy.engine import URL, make_url

from app.config import settings
from app.db.init_db import SCHEMA_PATH
from app.db.session import SessionLocal

_SUFFIX = "_eval"


def eval_database_url(app_url: str) -> URL:
    url = make_url(app_url)
    return url.set(database=f"{url.database}{_SUFFIX}")


def use_eval_database() -> str:
    """Create the eval database if missing, apply the schema, and point `SessionLocal` at it
    for the rest of this process. Returns the database name."""
    url = eval_database_url(settings.database_url)
    server = url.set(drivername="postgresql", database="postgres")
    # CREATE DATABASE can't run inside a transaction, hence autocommit.
    with psycopg.connect(
        server.render_as_string(hide_password=False), autocommit=True
    ) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (url.database,)
        ).fetchone()
        if not exists:
            conn.execute(
                sql.SQL("CREATE DATABASE {}").format(sql.Identifier(url.database))
            )

    engine = create_engine(url, future=True)
    with engine.begin() as conn:
        conn.exec_driver_sql(SCHEMA_PATH.read_text())
    SessionLocal.configure(bind=engine)
    return url.database
