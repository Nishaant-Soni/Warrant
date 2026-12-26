"""Database engine + session factory (sync, psycopg3)."""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings

# Seconds to wait when opening a connection, so an unreachable database fails a request or
# write quickly instead of hanging until the OS gives up (often over a minute).
_CONNECT_TIMEOUT_S = 5

engine = create_engine(
    settings.database_url,
    future=True,
    connect_args={"connect_timeout": _CONNECT_TIMEOUT_S},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a session that's always closed and rolled back on error."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
