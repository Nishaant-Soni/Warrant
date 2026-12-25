"""Database initialization (PRD §5.2, plan 2.8).

`apply_schema()` is the single init path. The DDL is idempotent (IF NOT EXISTS), so it's safe
to run on every startup or in tests; docker-compose also mounts schema.sql into the db init
dir for the fresh-volume case.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import delete, update

from app.db.session import engine

logger = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def apply_schema() -> None:
    sql = SCHEMA_PATH.read_text()
    with engine.begin() as conn:
        conn.exec_driver_sql(sql)


# Terminal session statuses: anything else means a run was in flight when the API last
# stopped (deploy, OOM, crash, dev rebuild). The startup sweep below promotes them to
# `failed` so the UI / API consumers see an honest terminal state instead of a zombie.
TERMINAL_STATUSES = ("done", "failed")
_ABANDONED_ERROR = "The run was interrupted by a server restart."


def purge_expired_refresh_tokens() -> int:
    """Delete refresh_tokens rows whose expiry has passed.

    Called once at startup alongside mark_abandoned_sessions(). Tokens expire after 7
    days by default; without this sweep the table grows indefinitely. Safe to call on
    every boot (idempotent: already-purged rows are simply absent).
    """
    from app.db.models import RefreshToken
    from app.db.session import SessionLocal

    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        result = db.execute(delete(RefreshToken).where(RefreshToken.expires_at < now))
        db.commit()
        n = result.rowcount
    if n:
        logger.info("purged %d expired refresh token(s) at startup", n)
    return n


def mark_abandoned_sessions() -> int:
    """Promote any non-terminal `research_sessions` row to `failed` with a clear error.

    Called once at startup (see `app.main.lifespan`). The runner has no resume logic —
    when the API process dies mid-run, asyncio cancels the task and the DB row stays at
    whatever status it last reached (`researching`, `critiquing`, …). Without this sweep,
    those rows are zombies forever. The fix is symmetric with the runner's own failure
    path: same `status="failed"`, same `error` field, `completed_at` stamped now.

    Returns the number of rows updated; logged at INFO when non-zero. Safe to call on
    every boot (idempotent: already-terminal rows are skipped by the WHERE clause).
    """
    # Lazy import — Models live alongside engine bindings; importing at module top would
    # complicate test fixtures that monkey-patch the session before init.
    from app.db.models import ResearchSession
    from app.db.session import SessionLocal

    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        result = db.execute(
            update(ResearchSession)
            .where(~ResearchSession.status.in_(TERMINAL_STATUSES))
            .values(status="failed", error=_ABANDONED_ERROR, completed_at=now)
        )
        db.commit()
        n = result.rowcount
    if n:
        logger.warning(
            "marked %d abandoned research session(s) as failed at startup", n
        )
    return n
