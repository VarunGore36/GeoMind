"""Database engine singleton with lazy initialization."""

from __future__ import annotations

import asyncio
import logging
from urllib.parse import urlparse

from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

_engine: "Engine | None" = None


def get_settings_lazy():
    """Lazily import get_settings to avoid circular imports."""
    from ..core.config import get_settings
    return get_settings()


def get_engine() -> "Engine":
    """Get or create the database engine."""
    global _engine
    if _engine is None:
        import asyncpg

        settings = get_settings_lazy()
        url = settings.database_url

        # Parse postgresql+asyncpg://host:port/dbname to extract connection
        # parameters, then create connections with ssl=False explicitly to
        # avoid asyncpg's default SSL negotiation against PostGIS instances
        # that don't have SSL configured.
        parsed = urlparse(url)

        async def creator() -> "asyncpg.Connection":
            return await asyncpg.connect(
                host=parsed.hostname or "localhost",
                port=parsed.port or 5432,
                user=parsed.username or "postgres",
                password=parsed.password,
                database=parsed.path.lstrip("/") or "postgres",
                ssl=False,
            )

        _engine = create_async_engine(
            settings.database_url,
            pool_pre_ping=True,
            future=True,
            creator=creator,
        )
    return _engine


async def wait_for_db(max_retries: int = 30, delay: float = 2.0) -> None:
    """Wait for the database to become available before starting the app."""
    from sqlalchemy import text

    for attempt in range(max_retries):
        try:
            engine = get_engine()
            async with engine.begin() as conn:
                await conn.execute(text("SELECT 1"))
            logger.info("Database is ready")
            return
        except Exception as e:
            logger.warning(
                "Database not ready (attempt %d/%d): %s",
                attempt + 1,
                max_retries,
                e,
            )
            await asyncio.sleep(delay)
    raise RuntimeError("Database not available after %d retries" % max_retries)


# Export engine as a property that initializes on first access
class _EngineProxy:
    def __getattr__(self, name):
        return getattr(get_engine(), name)


engine = _EngineProxy()

__all__ = ["engine", "get_engine", "wait_for_db"]