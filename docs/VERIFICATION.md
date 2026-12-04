# Verification status

- Tested in the local in-memory/hash-vector configuration: duplicate inserts, duplicate prevention, result dedup, semantic-style representative routing over hashed vectors, metadata routing, broadcast overlap, simulated shard outage, chunk boundaries, and sample ingestion/search API event stream.
- Browser JavaScript syntax checked with Node. Browser end-to-end verification was blocked by the execution environment's navigation restriction.
- Linux laptop verification (2026-12-04): Docker image built successfully using optional host build networking; all three independent Qdrant containers online. Sample ingestion and broadcast search passed with both hash vectors and CPU MiniLM, including ranking events and retrieval of the fictional 90-day valve inspection interval. MiniLM cache warmup used host networking; offline cached execution passed. Each MiniLM shard held two sample records. Windows Docker Desktop and browser end-to-end behavior have not yet been independently verified.
- The capacity calculator is arithmetic, not a 10-million-vector benchmark.
