"""Database engine singleton with lazy initialization."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.engine import Engine

_engine: "Engine | None" = None


def get_settings_lazy():
    """Lazily import get_settings to avoid circular imports."""
    from ..core.config import get_settings
    return get_settings()


_engine: "Engine | None" = None


def get_engine() -> "Engine":
    """Get or create the database engine."""
    global _engine
    if _engine is None:
        settings = get_settings_lazy()
        _engine = create_async_engine(
            settings.database_url,
            pool_pre_ping=True,
            future=True,
        )
    return _engine


# Export engine as a property that initializes on first access
class _EngineProxy:
    def __getattr__(self, name):
        return getattr(get_engine(), name)


engine = _EngineProxy()

__all__ = ["engine", "get_engine"]