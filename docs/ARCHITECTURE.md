# Architecture: follow the data

![System and ingestion flows](architecture.svg)

## 1. Ingestion

PDF text → token spans → duplicate check → CPU embedding → placement → acknowledged shard write → routing registry.

Each record has a UUID, a 384-dimensional vector and payload (document, page, text, offsets, topic, fingerprint). With dedup disabled, repeat uploads create distinct UUIDs. With dedup enabled, an exact normalized-text fingerprint is checked against the registry, including duplicates in the current batch. It does not detect paraphrases or remove existing duplicates. A round-robin placement balances new records; topic placement makes metadata routing easy to demonstrate.

## 2. Search

![Search flow](retrieval.svg)

Embed once, select shard endpoints, search each with the same vector space and cosine metric, merge candidate scores and optionally rerank. Each shard returns `local_k` candidates; a small local limit can prevent a globally good result from being seen. Broadcast is the reference for selective routing, not proof of relevance. The UI shows the original global rank before reranking. Optional result deduplication removes identical fingerprints from the candidate list.

The registry knows endpoint membership and topics plus representative vectors. In semantic mode, max similarity to a small sample determines selection. Adaptive mode broadens scope if too few candidates or low similarity occurs. A similarity threshold is not a confidence estimate. Metadata hints are not automatic classification and are not access control.

## 3. Events and timing

The API yields one JSON line per completed stage. The browser renders each event as a step, highlights relevant shards, and displays actual chunk text, vector previews, returned candidates and acknowledged writes. Guided animation queues already received events for reading; switch it off during timing experiments. Server wall time includes model warmup and stream overhead; shard request time includes HTTP and collection checks. Baseline comparison executes additional requests after main timing.

## 4. From three containers to ten million records

| Step | Production consideration |
|---|---|
| Move databases to separate machines | Change configured endpoint URLs; private networking, authentication and TLS are needed. |
| Replace JSON registry | Durable catalog plus compact routing index of shard summaries, not full duplicate vector storage. Reconcile actual database counts and versions. |
| Control placement | Stable partition keys and virtual shards; plan moves/rebalances, write coordination and recovery. |
| Compare routing | Broadcast for correctness reference; measure recall against labeled evidence. Expand search if routing quality is insufficient. |
| Size and tune | 10M × 384 × 4 = 15.36 GB raw vectors; add index, payload, disk and memory overhead. Benchmark ANN recall and p95 under concurrency. |
| Handle failures | Replicas if required, explicit partial results, retry policy, backups and verified restore. |
| Secure data | Trusted authorization filters, scope-aware dedup and cache, untrusted-document isolation. |

For a production system, a native distributed database can avoid much of the custom orchestration. Independent databases here are intentional for teaching.

## References

- [Qdrant points and upserts](https://qdrant.tech/documentation/manage-data/points/)
- [Qdrant Query API and CPU embedding example](https://qdrant.tech/documentation/tutorials-develop/search-as-you-type/)
- [FastEmbed reranking](https://qdrant.tech/documentation/fastembed/fastembed-rerankers/) (optional next lesson, not implemented).
