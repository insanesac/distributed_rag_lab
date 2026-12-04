# Distributed RAG Learning Lab

A small, CPU-only workshop for learning how an application can route queries to **independent vector databases**. Start with the animated UI, then read the code. This is not a production RAG stack.

## What the lab demonstrates

- Token-aware PDF/text chunking and CPU MiniLM embeddings.
- Independent Qdrant instances, configurable shard routing and parallel retrieval.
- Duplicate ingestion, exact/ANN search, global ranking and an illustrative reranker.
- Streaming backend events and a capacity calculator, with no claim of a measured 10M-vector deployment.

![Distributed retrieval architecture](docs/architecture.svg)

[Architecture notes](docs/ARCHITECTURE.md) · [Verification evidence](docs/VERIFICATION.md)

## Start in Docker (recommended)

Install Docker Desktop on Windows with its WSL 2 backend and Linux containers, or Docker Engine with Compose v2 on Linux. Open PowerShell on Windows (or a terminal on Linux) in this project directory:

```bash
docker compose up --build
```

Open **http://localhost:8000**. The three Qdrant databases are separate services, each with its own volume; dashboards at ports 6333, 6335 and 6337. No native clustering or paid API. The first embedding operation downloads MiniLM and its tokenizer; subsequent runs use the cached model. Allow a few GB of disk and RAM for dependencies, model and containers. Actual consumption depends on platform and dataset.

For no model download after the image is built, use hash mode. In Windows PowerShell:

```powershell
$env:EMBED_MODE = "hash"
docker compose up --build
```

On Linux: `EMBED_MODE=hash docker compose up --build`. Hash mode uses deterministic word-count vectors, not semantic embeddings. Collections and registry files are separated by embedding mode. Do not mix model versions. Docker mode uses real Qdrant writes/queries; no hidden memory fallback.

### Quick preview without Docker

Windows PowerShell (Python 3.11 recommended):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

This mode uses three **process-local memory stores and exact search**, with hashed-word vectors. It is useful for learning the UI and coordinator, not validating database or ANN performance. Restarting clears all data. For local CPU MiniLM, install `requirements-model.txt` and set `EMBED_MODE=minilm` (`$env:EMBED_MODE = "minilm"` in PowerShell) before launching.

### Build troubleshooting

If pip reports `Temporary failure in name resolution`, Docker cannot resolve the package server. Verify internet connectivity and Docker Desktop DNS/proxy configuration. The first build requires internet access. On Linux only, if host DNS works but the build network cannot resolve PyPI, try `LAB_BUILD_NETWORK=host docker compose build` followed by `docker compose up`. This changes build networking only; the application and databases still use the Compose network. On Windows, keep the default build network and check Docker Desktop DNS/proxy settings. If port 8000 is occupied, set `$env:LAB_PORT = "18780"` in PowerShell or `export LAB_PORT=18780` on Linux before starting, then open http://localhost:18780. Database dashboard ports can likewise be changed using `LAB_DB1_PORT`, `LAB_DB2_PORT`, `LAB_DB3_PORT`.

If Linux Docker DNS also blocks the first MiniLM download, warm the model cache using the working host network (commands assume the default Compose project name):

```bash
LAB_BUILD_NETWORK=host docker compose build
# Download into the same named volume used by the lab.
docker run --rm --network host -e HF_HOME=/models/hf -e FASTEMBED_CACHE_PATH=/models/fastembed -v distributed_rag_lab_model-cache:/models distributed_rag_lab-lab:latest python -c 'from app.embedding import Embedder; Embedder("minilm").encode(["warmup"])'
HF_HUB_OFFLINE=1 docker compose up --no-build
```

Use this workaround only on Linux with host DNS working. On Windows, the standard Docker Desktop command is preferred. Once the model has downloaded successfully, `$env:HF_HUB_OFFLINE = "1"` in PowerShell (or `export HF_HUB_OFFLINE=1` on Linux) allows cached model use. If using a different Compose project name, adjust the cache volume and image names accordingly. Hash mode remains a separate teaching fallback.

## First workshop (about 60–90 minutes)

1. **Ingest** the sample documents. Watch real event messages: extraction, chunk boundaries, duplicate fingerprints, vector values, acknowledged database writes.
2. Repeat the same upload with deduplication OFF. Then turn it ON and repeat; existing exact matches are skipped, not removed. Try near-duplicates to see why exact hashing is limited. Rebuild with a different chunk size after a reset to compare fairly.
3. **Search**: ask “How often is the Atlas valve inspected?” (fictional answer: 90 days). See query embedding, routing decisions, individual shard results, merged ranking and optional keyword-coverage rerank. Compare broadcast and selective routing; overlap is not ground-truth relevance.
4. Try a deliberately wrong metadata hint, a smaller local candidate count, sequential vs parallel search, and exact vs ANN. Small collections may scan exactly even with ANN configured; indexed count indicates whether HNSW is built.
5. Simulate an outage with a shard button. In Docker, `docker compose stop db2` creates a real outage and `docker compose start db2` restores it. Partial results are labeled, not silently presented as complete.
6. **Scale**: enter 10 million vectors, dimensions, precision, servers and replication factor. Compare raw storage. This is a calculator, not a claim of measured large-scale performance.

## Read the code in this order

- `app/embedding.py`: tokenizer, chunking, embeddings.
- `app/store.py`: straightforward HTTP requests to each Qdrant instance.
- `app/lab.py`: duplicate policy, placement, routing registry, concurrent search and ranking.
- `app/main.py`: API and real event stream.
- `app/static/`: browser visualization. Animation delays only playback; the backend emits real events.
- [Architecture and scaling notes](docs/ARCHITECTURE.md).

## Reset (destructive, lab data only)

`docker compose down -v` deletes the lab's databases, registry and model cache. Do not use with other projects. To retain state, use `docker compose down` without `-v`.

## Limitations

Single-user, local-only, text PDFs (no OCR), 100 pages / 10 MB per upload; no answer-generation LLM. The coordinator keeps a deliberately simple JSON registry with per-point vectors and exact hashes; semantic routing checks up to the first 64 representatives per shard. It is **not** a scalable global vector index and can become stale after external writes or a crash between DB acknowledgment and registry persistence. No automatic rebalancing, replicas, distributed transactions or authentication. Reranking uses a transparent keyword/cosine formula, not a neural cross-encoder. Benchmark fairly with animation off, warmed models and repeat runs; do not extrapolate tiny-lab timing to 10M vectors.
