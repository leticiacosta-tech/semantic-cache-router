from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from gateway import create_app


class FakeClock:
    def __init__(self, initial: float = 0.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.asyncio
async def test_near_duplicate_semantic_hit_and_unrelated_miss() -> None:
    app = create_app(similarity_threshold=0.88)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        p1 = {
            "messages": [
                {
                    "role": "user",
                    "content": "How to configure Kubernetes readiness probes in FastAPI services",
                }
            ]
        }
        r1 = await client.post("/v1/chat/completions", json=p1)
        assert r1.status_code == 200
        assert r1.headers["X-Cache-Status"] == "MISS"
        assert r1.json()["tier"] == "reasoning"

        p2 = {
            "messages": [
                {
                    "role": "user",
                    "content": "how to configure kubernetes readiness probes in fastapi?",
                }
            ]
        }
        r2 = await client.post("/v1/chat/completions", json=p2)
        assert r2.status_code == 200
        assert r2.headers["X-Cache-Status"] == "HIT"
        assert r2.json()["similarity"] >= 0.88
        assert r2.json()["choices"] == r1.json()["choices"]

        p3 = {
            "messages": [
                {"role": "user", "content": "Convert twenty degrees Celsius into Fahrenheit"}
            ]
        }
        r3 = await client.post("/v1/chat/completions", json=p3)
        assert r3.status_code == 200
        assert r3.headers["X-Cache-Status"] == "MISS"
        assert r3.json()["tier"] == "economy"


@pytest.mark.asyncio
async def test_tier_routing_and_tier_cache_isolation() -> None:
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        simple_prompt = "Summarize Python dictionary comprehensions briefly"

        econ = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": simple_prompt}]},
        )
        assert econ.json()["tier"] == "economy"
        assert econ.json()["model"] == "economy-flash-v1"
        assert econ.headers["X-Cache-Status"] == "MISS"

        forced = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": simple_prompt}],
                "force_tier": "reasoning",
            },
        )
        assert forced.json()["tier"] == "reasoning"
        assert forced.json()["model"] == "frontier-reasoning-v1"
        assert forced.headers["X-Cache-Status"] == "MISS"


@pytest.mark.asyncio
async def test_ttl_expiration_and_capacity_eviction() -> None:
    clock = FakeClock(0.0)
    app = create_app(ttl_seconds=60.0, max_entries=2, clock=clock)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        msg_a = {"messages": [{"role": "user", "content": "alpha mercury orbit telescope"}]}
        msg_b = {"messages": [{"role": "user", "content": "beta volcano basalt glacier"}]}
        msg_c = {"messages": [{"role": "user", "content": "gamma symphony violin orchestra"}]}

        await client.post("/v1/chat/completions", json=msg_a)
        clock.advance(10.0)
        await client.post("/v1/chat/completions", json=msg_b)
        clock.advance(10.0)
        await client.post("/v1/chat/completions", json=msg_c)

        hit_b = await client.post("/v1/chat/completions", json=msg_b)
        assert hit_b.headers["X-Cache-Status"] == "HIT"

        miss_a = await client.post("/v1/chat/completions", json=msg_a)
        assert miss_a.headers["X-Cache-Status"] == "MISS"

        clock.advance(100.0)
        expired_c = await client.post("/v1/chat/completions", json=msg_c)
        assert expired_c.headers["X-Cache-Status"] == "MISS"


@pytest.mark.asyncio
async def test_telemetry_stats_and_cache_clear() -> None:
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        payload = {"messages": [{"role": "user", "content": "Optimize SQL join architecture"}]}
        await client.post("/v1/chat/completions", json=payload)
        await client.post("/v1/chat/completions", json=payload)

        stats = (await client.get("/stats")).json()
        assert stats["total_requests"] == 2
        assert stats["cache_hits"] == 1
        assert stats["cache_misses"] == 1
        assert stats["hit_rate"] == 0.5
        assert stats["tokens_saved"] > 0
        assert stats["cost_saved_usd"] > 0.0
        assert stats["active_entries"] == 1

        cleared = await client.delete("/cache")
        assert cleared.json() == {"cleared_entries": 1}
        assert (await client.get("/stats")).json()["active_entries"] == 0


@pytest.mark.asyncio
async def test_healthz_and_schema_validation() -> None:
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        health = await client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        invalid = await client.post("/v1/chat/completions", json={"messages": []})
        assert invalid.status_code == 422
