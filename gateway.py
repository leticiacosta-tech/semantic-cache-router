from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from fastapi import FastAPI, Response
from pydantic import BaseModel, Field

TierName = Literal["economy", "reasoning"]

TIER_CONFIG: dict[TierName, dict[str, float | str]] = {
    "economy": {
        "model": "economy-flash-v1",
        "cost_per_1m_tokens": 0.20,
    },
    "reasoning": {
        "model": "frontier-reasoning-v1",
        "cost_per_1m_tokens": 3.00,
    },
}

COMPLEX_MARKERS = (
    "```",
    "sql",
    "kubernetes",
    "architecture",
    "distributed",
    "causal",
    "optimize",
    "trade-off",
    "step by step",
)


class HashEmbedder:
    """Fast CPU L2-normalized feature-hashing embedder for deterministic cosine lookup."""

    def __init__(self, dim: int = 2048) -> None:
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        tokens = re.findall(r"[a-z0-9]+", text.lower()) or ["_empty_"]
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec


def route_prompt_tier(prompt: str, force_tier: TierName | None = None) -> TierName:
    if force_tier is not None:
        return force_tier

    lowered = prompt.lower()
    word_count = len(prompt.split())
    marker_hits = sum(1 for marker in COMPLEX_MARKERS if marker in lowered)

    score = 0.0
    if word_count >= 30:
        score += 0.5
    score += min(0.6, marker_hits * 0.3)
    if lowered.count("?") >= 2:
        score += 0.25

    return "reasoning" if score >= 0.3 else "economy"


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.3) + 8)


@dataclass
class CacheEntry:
    vector: np.ndarray
    response: str
    tier: TierName
    model: str
    created_at: float
    hits: int = 0


class SemanticCache:
    def __init__(
        self,
        embedder: HashEmbedder | None = None,
        similarity_threshold: float = 0.88,
        ttl_seconds: float = 3600.0,
        max_entries: int = 512,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.embedder = embedder or HashEmbedder()
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._clock = clock
        self._entries: list[CacheEntry] = []

    @property
    def size(self) -> int:
        self._evict_expired()
        return len(self._entries)

    def _evict_expired(self) -> None:
        now = self._clock()
        self._entries = [
            entry for entry in self._entries if now - entry.created_at <= self.ttl_seconds
        ]

    def lookup(self, prompt: str, tier: TierName) -> tuple[CacheEntry, float] | None:
        self._evict_expired()
        candidates = [entry for entry in self._entries if entry.tier == tier]
        if not candidates:
            return None

        query_vec = self.embedder.embed(prompt)
        matrix = np.vstack([entry.vector for entry in candidates])
        scores = matrix @ query_vec
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        if best_score >= self.similarity_threshold:
            matched = candidates[best_idx]
            matched.hits += 1
            return matched, best_score
        return None

    def store(self, prompt: str, response: str, tier: TierName, model: str) -> None:
        self._evict_expired()
        if len(self._entries) >= self.max_entries:
            self._entries.pop(0)
        self._entries.append(
            CacheEntry(
                vector=self.embedder.embed(prompt),
                response=response,
                tier=tier,
                model=model,
                created_at=self._clock(),
            )
        )

    def clear(self) -> int:
        removed = len(self._entries)
        self._entries.clear()
        return removed


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    force_tier: TierName | None = None


def create_app(
    similarity_threshold: float = 0.88,
    ttl_seconds: float = 3600.0,
    max_entries: int = 512,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    api = FastAPI(title="Semantic Cache & Complexity Router", version="0.1.0")
    api.state.cache = SemanticCache(
        similarity_threshold=similarity_threshold,
        ttl_seconds=ttl_seconds,
        max_entries=max_entries,
        clock=clock,
    )
    api.state.stats = {
        "total_requests": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "tokens_saved": 0,
        "cost_saved_usd": 0.0,
    }

    @api.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/stats")
    async def get_stats() -> dict[str, int | float]:
        s = api.state.stats
        total = s["total_requests"]
        hit_rate = round(s["cache_hits"] / total, 4) if total else 0.0
        return {
            **s,
            "hit_rate": hit_rate,
            "cost_saved_usd": round(s["cost_saved_usd"], 8),
            "active_entries": api.state.cache.size,
        }

    @api.delete("/cache")
    async def clear_cache() -> dict[str, int]:
        removed = api.state.cache.clear()
        return {"cleared_entries": removed}

    @api.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest, response: Response) -> dict:
        prompt = req.messages[-1].content
        tier = route_prompt_tier(prompt, req.force_tier)
        model = str(TIER_CONFIG[tier]["model"])
        price_per_1m = float(TIER_CONFIG[tier]["cost_per_1m_tokens"])

        api.state.stats["total_requests"] += 1
        cached = api.state.cache.lookup(prompt, tier=tier)

        if cached is not None:
            entry, similarity = cached
            saved_tokens = estimate_tokens(prompt) + estimate_tokens(entry.response)
            api.state.stats["cache_hits"] += 1
            api.state.stats["tokens_saved"] += saved_tokens
            api.state.stats["cost_saved_usd"] += (saved_tokens / 1_000_000) * price_per_1m
            response.headers["X-Cache-Status"] = "HIT"
            return {
                "model": entry.model,
                "tier": entry.tier,
                "cache_status": "HIT",
                "similarity": round(similarity, 4),
                "estimated_tokens": saved_tokens,
                "choices": [{"message": {"role": "assistant", "content": entry.response}}],
            }

        generated = f"[{model}] Synthesized response for: {prompt[:90]}"
        api.state.cache.store(prompt=prompt, response=generated, tier=tier, model=model)
        api.state.stats["cache_misses"] += 1
        total_tokens = estimate_tokens(prompt) + estimate_tokens(generated)
        response.headers["X-Cache-Status"] = "MISS"
        return {
            "model": model,
            "tier": tier,
            "cache_status": "MISS",
            "similarity": None,
            "estimated_tokens": total_tokens,
            "choices": [{"message": {"role": "assistant", "content": generated}}],
        }

    return api


app = create_app()
