"""Health check utilities for GeoMind."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ..db.engine import engine
from ..core.config import get_settings
from ..core.cache import get_cache


class HealthStatus(str, Enum):
    """Health status levels."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass
class HealthCheck:
    """Individual health check result."""

    name: str
    status: HealthStatus
    message: Optional[str] = None
    latency_ms: float = 0.0
    details: Optional[dict[str, Any]] = None


@dataclass
class HealthResponse:
    """Overall health response."""

    status: HealthStatus
    timestamp: datetime
    version: str
    checks: list[HealthCheck]


class HealthChecker:
    """Comprehensive health checker for all system components."""

    def __init__(self):
        self.settings = get_settings()

    async def check_database(self) -> HealthCheck:
        """Check database connectivity."""
        start = time.perf_counter()
        try:
            async with AsyncSession(engine) as session:
                await session.execute(text("SELECT 1"))
            latency = (time.perf_counter() - start) * 1000
            return HealthCheck(
                name="database",
                status=HealthStatus.HEALTHY,
                message="Database connection successful",
                latency_ms=latency,
            )
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return HealthCheck(
                name="database",
                status=HealthStatus.UNHEALTHY,
                message=f"Database connection failed: {str(e)}",
                latency_ms=latency,
            )

    async def check_cache(self) -> HealthCheck:
        """Check Redis cache connectivity."""
        start = time.perf_counter()
        try:
            cache = get_cache()
            await cache.connect()
            await cache._client.ping()
            latency = (time.perf_counter() - start) * 1000
            return HealthCheck(
                name="cache",
                status=HealthStatus.HEALTHY,
                message="Cache connection successful",
                latency_ms=latency,
            )
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return HealthCheck(
                name="cache",
                status=HealthStatus.UNHEALTHY,
                message=f"Cache connection failed: {str(e)}",
                latency_ms=latency,
            )

    async def check_overpass(self) -> HealthCheck:
        """Check Overpass API availability."""
        start = time.perf_counter()
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get("https://overpass-api.de/api/status")
                latency = (time.perf_counter() - start) * 1000
                if resp.status_code == 200:
                    return HealthCheck(
                        name="overpass",
                        status=HealthStatus.HEALTHY,
                        message="Overpass API reachable",
                        latency_ms=latency,
                    )
                else:
                    return HealthCheck(
                        name="overpass",
                        status=HealthStatus.DEGRADED,
                        message=f"Overpass returned {resp.status_code}",
                        latency_ms=latency,
                    )
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return HealthCheck(
                name="overpass",
                status=HealthStatus.DEGRADED,
                message=f"Overpass check failed: {str(e)}",
                latency_ms=latency,
            )

    async def check_elevation(self) -> HealthCheck:
        """Check elevation API availability."""
        start = time.perf_counter()
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    "https://api.open-elevation.com/api/v1/lookup",
                    params={"locations": "0,0"},
                )
                latency = (time.perf_counter() - start) * 1000
                if resp.status_code == 200:
                    return HealthCheck(
                        name="elevation",
                        status=HealthStatus.HEALTHY,
                        message="Elevation API reachable",
                        latency_ms=latency,
                    )
                else:
                    return HealthCheck(
                        name="elevation",
                        status=HealthStatus.DEGRADED,
                        message=f"Elevation returned {resp.status_code}",
                        latency_ms=latency,
                    )
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return HealthCheck(
                name="elevation",
                status=HealthStatus.DEGRADED,
                message=f"Elevation check failed: {str(e)}",
                latency_ms=latency,
            )

    async def run_all_checks(self) -> HealthResponse:
        """Run all health checks and return aggregated response."""
        import time

        checks = await asyncio.gather(
            self.check_database(),
            self.check_cache(),
            self.check_overpass(),
            self.check_elevation(),
        )

        # Determine overall status
        statuses = [c.status for c in checks]
        if HealthStatus.UNHEALTHY in statuses:
            overall = HealthStatus.UNHEALTHY
        elif HealthStatus.DEGRADED in statuses:
            overall = HealthStatus.DEGRADED
        else:
            overall = HealthStatus.HEALTHY

        return HealthResponse(
            status=overall,
            timestamp=datetime.utcnow(),
            version="0.1.0",
            checks=list(checks),
        )


# Global health checker instance
_health_checker = None


def get_health_checker() -> HealthChecker:
    """Get or create the global health checker instance."""
    global _health_checker
    if _health_checker is None:
        _health_checker = HealthChecker()
    return _health_checker