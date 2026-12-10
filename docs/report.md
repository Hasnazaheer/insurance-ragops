# Technical report: scalable RAG for insurance policy questions

> **Measurement status.** Retrieval experiments, load tests and fault tests below are real measurements
> from a native (non-Docker) deployment on one laptop (Intel i7-1355U, 12 threads, 7.5 GB RAM, Windows),
> with a **simulated LLM** for load and fault tests. Two sets of results are **not yet measured**: the
> LLM-dependent quality metrics (section 4) and runs on the Docker Compose deployment.

## 1. Architecture

Diagrams: [architecture.md](architecture.md).

| Decision | Reason |
|---|---|
| Separate offline and online pipelines, sharing only Qdrant (and Redis) | Indexing load and failures stay away from user queries |
| A second embedding service used only by ingestion | OCR and bulk embedding cannot take query-embedding capacity |
| Redis Stream with a consumer group | Several workers, acknowledgement, retry, takeover of a crashed worker's job, dead letters; Redis was already needed for caching |
| nginx in front of every stateless tier | Balancing, passive health checks and retry on another replica, without code in the services |
| 3 Qdrant nodes, 3 shards, replication 2, write consistency 1 | Any one node can fail without losing a shard; writes continue while one replica is down |
| Deterministic point IDs, SHA-256 per file | Retried jobs overwrite instead of duplicating; identical files are rejected |
| New version upserted before the old one is deleted | No window in which a document is missing |
| Two abstention gates | A cosine-similarity threshold avoids paying for clearly off-topic questions; the prompt makes the LLM refuse when the passages lack the answer |

**Reliability.** Every inter-service call has a timeout and a bounded number of retries. Generation requests
are not replayed by the load balancer, so a call is never billed twice. The gateway admits a fixed number of
queries at once and returns 429 beyond that. The model server rejects work when its queue is full. A cache
outage is ignored, and a reranker outage falls back to the fused order.

**Security.** The API key is read from the environment (or a Docker secret file) and never logged. Logs hold
query length, not query text. Only the public API, Grafana and (on localhost) Prometheus, Alertmanager and
Qdrant node 1 publish ports. Uploads are limited by type and size and their names sanitised.

**Observability.** Each service exposes Prometheus metrics; the Grafana dashboard covers throughput,
P50/P95/P99, per-stage latency, errors, CPU, memory, tokens, estimated cost, ingestion throughput, queue
depth, Qdrant vectors, query latency, storage and replica health. Six alert rules cover latency, error
rate, instance down, whole service unavailable, LLM failures and ingestion failures. Logs are JSON with a
request ID that follows a query across services, collected by Alloy into Loki.

## 2. Data

Five UBL Insurers policy wordings (62 pages). Three are scanned images (motor, home, personal accident), so
the parser falls back to OCR. RapidOCR's default recognition model dropped most spaces in English text, so an
English PP-OCRv3 model is used. The Urdu translation of the complaints page is removed because the models are
English-only.

Facts about the corpus that affect answers:
- The file named `Policy-Wording-ScheduleEx.-Countries.pdf` is the **international** travel policy.
- The "home insurance" PDF is a set of **fire policy endorsements** and clauses, not a full home policy.
- The motor wording contains **no checklist of claim documents**; only notice and police-report duties.

## 3. Retrieval experiments

44 answerable questions. A chunk counts as relevant if it contains one of the question's evidence passages;
precision is Ragas-style average precision over ranks. All 71 evidence passages were checked to exist on
their cited page. One factor changes at a time from the baseline (256 tokens, 10% overlap, top-k 5, hybrid,
no reranker, jina-small).

| Config | Chunks | Context precision | Context recall | Hit rate | Retrieval ms | Context chars |
|---|---|---|---|---|---|---|
| baseline | 131 | 0.746 | 0.879 | 0.977 | 13.5 | 5,920 |
| chunk 512 | 66 | 0.774 | 0.905 | 0.977 | 12.2 | 12,066 |
| chunk 1024 | 34 | 0.759 | 0.920 | 1.000 | 14.1 | 23,761 |
| overlap 0% | 124 | 0.688 | 0.837 | 0.909 | 15.0 | 5,874 |
| **overlap 20% (deployed)** | 147 | **0.808** | 0.905 | 1.000 | 16.1 | 5,822 |
| top-k 3 | 131 | 0.752 | 0.830 | 0.932 | 18.6 | 3,548 |
| top-k 10 | 131 | 0.728 | 0.909 | 0.977 | 13.3 | 12,000 |
| rerank | 131 | 0.768 | 0.845 | 0.977 | 1,165.3 | 5,974 |
| dense only | 131 | 0.655 | 0.723 | 0.841 | 11.7 | 5,940 |
| bge-small | 131 | 0.738 | 0.883 | 0.932 | 21.7 | 5,944 |

Retrieval times are in-process on an in-memory index, so compare them with each other only.

**Trade-offs**
- **Hybrid search** is the largest single gain (recall +0.16 over dense only) at negligible latency. Policy
  questions hinge on exact terms that BM25 catches.
- **Overlap** helps: going from 0% to 20% raises precision by 0.12 for 19% more vectors and no extra context.
- **Chunk size and top-k** buy recall with context. Chunk 1024 gains 0.04 recall over the baseline but sends
  four times the text to the LLM, which costs tokens and time. We kept 256 tokens.
- **Reranking** with MiniLM added about 1.1 s per query on CPU and lowered recall, so it is off by default.
  The reranker was trained on web search queries, which may explain this.
- **Embedding model**: jina-small and bge-small are close; jina accepts 8,192 tokens, so it does not truncate
  the 1,024-token configuration.

Differences of a few hundredths rest on 44 questions and should not be over-read.

**Deployed configuration by category**

| Category | Questions | Precision | Recall |
|---|---|---|---|
| Simple | 16 | 0.759 | 0.969 |
| Complex / conditional | 11 | 0.780 | 0.955 |
| Cross-document | 10 | 0.936 | 0.717 |
| Exclusions | 7 | 0.782 | 0.952 |

Cross-document questions are the weak point: five chunks from one query often miss one of two or three
policies. Splitting the question per policy, or reserving slots per document, is the first improvement to try.

**Abstention threshold** (best cosine similarity)

| Group | Min | Mean | Max |
|---|---|---|---|
| Answerable | 0.804 | 0.871 | 0.934 |
| Unanswerable | 0.798 | 0.825 | 0.839 |
| Irrelevant | 0.674 | 0.731 | 0.866 |

(Measured on the baseline index.) At 0.77 no answerable question is refused and 4 of 5 irrelevant ones are
stopped before the LLM. The spacecraft question and all unanswerable ones look like insurance questions and
pass the threshold, so they depend on the LLM refusing. The threshold was chosen on the evaluation set itself,
so it is optimistic.

## 4. Answer quality and end-to-end latency (not yet measured)

These need an LLM API key. The metrics follow the Ragas definitions (implemented in
`evaluation/metrics.py`). Run `python -m evaluation.experiments --llm` and
`docker compose --profile eval run --rm evaluation`, then fill in from `evaluation/results/`.

| Config | Faithfulness | Relevancy | Precision | Recall | Correctness | Avg. latency | Cost / query |
|---|---|---|---|---|---|---|---|
| to be measured | | | | | | | |

Abstention accuracy (unanswerable / irrelevant) and false-abstention rate: to be measured.

## 5. Load testing

Locust, 45 s per scenario, replicas of api, retrieval, generation and query embedding scaled together,
retrieval cache off, **simulated LLM with 0.8 s latency**. These measure the infrastructure, not real RAG
performance. Raw data: `loadtest/results/native-mock.csv`.

![load test](../loadtest/results/native-mock.png)

| Users | RPS (1 / 2 / 4) | Average ms (1 / 2 / 4) | P95 ms (1 / 2 / 4) | Errors % (1 / 2 / 4) |
|---|---|---|---|---|
| 1 | 0.9 / 0.9 / 0.9 | 855 / 864 / 843 | 1000 / 1000 / 1060 | 0 / 0 / 0 |
| 10 | 8.3 / 8.6 / 8.3 | 824 / 801 / 836 | 1000 / 1000 / 1000 | 0 / 0 / 0 |
| 25 | 20.9 / 20.5 / 19.7 | 829 / 859 / 889 | 1100 / 1100 / 1100 | 0 / 0 / 0 |
| 50 | 27.2 / 34.2 / 29.9 | 1427 / 1075 / 1258 | 2000 / 1500 / 2000 | 0 / 0 / 0.15 |
| 100 | 25.3 / 29.9 / 33.2 | 3338 / 2793 / 2488 | 4200 / 4200 / 3400 | 0.62 / 0 / 0 |

CPU across all services at 100 users: 397% (1 replica), 681% (2), 794% (4) of one core.

- Up to 25 users the load generator sets the throughput; latency is almost entirely the simulated LLM delay.
- One replica saturates at about 27 requests/s. Two raise the peak by 26%. Four do not raise it further.
- The ceiling is the single machine: all replicas, Qdrant and Locust share 2 performance and 8 efficiency
  cores, with little free RAM. Real horizontal gains need more hosts or CPUs.
- **Bottleneck:** query embedding is the largest CPU consumer (about 150% with one replica, 400% with four),
  followed by retrieval. Scale `embedding-query` first.
- The 429 responses at 100 users with one replica are the gateway's intended backpressure.
- **Memory figures in the CSV are not usable.** They are Windows working sets, which shrink when the system
  pages idle memory out. Take memory from the Docker run (`docker stats`).

**External LLM limits.** With a real provider, its requests-per-minute and tokens-per-minute limits cap
throughput far below the figures above. A query here sends roughly 1,500 to 2,000 input tokens (about 5,800
characters of context plus the prompt). Check the limits of your account's tier and record them here.

## 6. Fault tolerance

From `reliability/results/native.md` (simulated LLM):

| Scenario | Observed | Result |
|---|---|---|
| 1 of 2 embedding replicas killed | 20 of 20 queries succeeded, slowest 3.4 s | pass |
| Qdrant node stopped | 20 of 20 succeeded, slowest 3.0 s | pass |
| LLM unreachable | 503 `llm_unavailable` with 5 source passages after 7.9 s | pass |
| Invalid PDF uploaded | job `failed`, next upload indexed | pass |
| Duplicate and renamed duplicate | both rejected, document count unchanged | pass |
| 400 queries, 200 at a time | 381 answered, 19 got 429, no other errors | pass |
| Irrelevant question | abstained (score 0.73) | pass |

The slowest queries after a replica dies include the 2 s connect timeout before nginx tries another one.

## 7. Limitations

- One nginx and one Redis instance are single points of failure. Queued jobs persist (AOF), but both would
  need redundancy in production.
- Everything runs on one host in Compose, so replication protects against process failure, not machine failure.
- No authentication or per-user rate limiting on the public API, including document upload.
- OCR leaves some errors, mainly missing spaces in headings, which show up in citation section names.
- Tables (injury percentages, premium grid) lose their layout in text extraction.
- English only.
- The evaluation set was written from the documents it tests; reference answers need independent checking.
- The load balancer and Qdrant behaviour were tested with native Windows builds; Docker DNS re-resolution and
  the monitoring containers have had configuration validation only.

## 8. Improvements

1. Query decomposition for cross-document questions.
2. Layout-aware parsing for tables and a better OCR engine.
3. A reranker suited to policy text, or an ONNX GPU model server.
4. Kubernetes with autoscaling on queue depth and CPU across several nodes.
5. API authentication, and OpenTelemetry tracing with Tempo.

## 9. Bonus features

| Feature | Status |
|---|---|
| Redis retrieval cache (invalidated when the index changes) | done |
| Hybrid dense + sparse search, optional reranking | done, evaluated |
| Asynchronous ingestion through a message queue | done with Redis Streams (not RabbitMQ or Kafka) |
| Document versioning and incremental indexing | done |
| CI with retrieval regression gate (LLM gate when a key secret exists) | written, not yet run on GitHub |
| Kubernetes, distributed tracing | not done |
