# Semantic Cache & Complexity Router

![CI](https://github.com/leticiacosta-tech/semantic-cache-router/actions/workflows/ci.yml/badge.svg)

Lightweight async **FastAPI** LLM gateway implementing vectorized cosine semantic caching, prompt-complexity tier routing (`economy` vs. `reasoning`), TTL/FIFO eviction, and live token-cost telemetry.

## Architecture

```mermaid
flowchart LR
    Req[POST /v1/chat/completions] --> Router[Complexity Tier Router]
    Router --> Cache{Tier-Isolated Semantic Cache}
    Cache -- "Cosine >= Threshold (HIT)" --> Telemetry[Update Saved Tokens & USD]
    Cache -- "MISS" --> LLM[Target Tier Model]
    LLM --> Store[Store Vector + TTL]
    Telemetry --> Resp[JSON Response + X-Cache-Status]
    Store --> Resp
```

## Key Engineering Highlights

- **Tier-Isolated Vectorized Lookup:** Computes L2-normalized embeddings in CPU memory and evaluates cosine similarity via matrix dot products (`NumPy`), isolating `economy` and `reasoning` tiers so forced reasoning calls do not return lower-tier cached outputs.
- **Deterministic Clock Injection:** `SemanticCache` accepts an injectable monotonic clock for fast, deterministic TTL unit testing without wall-clock sleeps.
- **Cost & Token Telemetry:** Tracks hit rate, estimated tokens saved, and avoided spend in USD via `GET /stats`.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run test suite
python -m pytest -v

# Start local API server
uvicorn gateway:app --reload
```

## Design Trade-offs

- **Feature Hashing vs. Neural Embeddings:** Uses zero-download 2048-d feature hashing by default so CI pipelines and edge tests run in milliseconds on CPU; production deployments can swap `HashEmbedder` for an ONNX encoder (`BAAI/bge-small-en-v1.5`) behind the same `.embed()` interface.
- **In-Process Memory vs. Distributed Store:** Stores vectors in process memory bounded by `max_entries` and `ttl_seconds`, trading multi-replica cache sharing for sub-millisecond lookup latency without external Redis overhead.
