# Verification status

- Tested in the local in-memory/hash-vector configuration: duplicate inserts, duplicate prevention, result dedup, semantic-style representative routing over hashed vectors, metadata routing, broadcast overlap, simulated shard outage, chunk boundaries, and sample ingestion/search API event stream.
- Browser JavaScript syntax checked with Node. Browser end-to-end verification was blocked by the execution environment's navigation restriction.
- Docker Compose and actual Qdrant / FastEmbed MiniLM execution have not been run here (Docker unavailable). Before the client workshop, start the Compose stack, wait for the three databases, ingest the samples, check stored points in each Qdrant dashboard, test selective routing and stop/restart a database. The first MiniLM load requires network access to download model/tokenizer files.
- The capacity calculator is arithmetic, not a 10-million-vector benchmark.
