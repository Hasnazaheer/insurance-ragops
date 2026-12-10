# Insurance Policy Q&A - a scalable RAG system with RAGOps

Answers questions about UBL Insurers policy wordings (motor, home, personal accident, domestic and
international travel) with source citations, and says so when the documents do not contain the answer.

- Architecture and sequence diagrams: [docs/architecture.md](docs/architecture.md)
- Technical report (design, experiments, bottlenecks, limitations): [docs/report.md](docs/report.md)

## Stack

| Concern | Choice |
|---|---|
| Vector database | Qdrant, 3 nodes, 3 shards, replication factor 2 |
| Embeddings | `jinaai/jina-embeddings-v2-small-en` (dense) + `Qdrant/bm25` (sparse), via FastEmbed/ONNX |
| Reranker (optional) | `Xenova/ms-marco-MiniLM-L-6-v2` |
| LLM | Any OpenAI-compatible API; default Groq `openai/gpt-oss-20b` |
| Services | FastAPI, nginx load balancer, Redis Streams (queue) and Redis cache |
| Monitoring and logs | Prometheus, Alertmanager, Grafana, Loki, Grafana Alloy, cAdvisor |
| Load testing | Locust |
| Evaluation | Own implementation of the Ragas metric definitions plus deterministic evidence metrics |

## Quick start

Prerequisites: Docker Desktop (or Docker Engine) with Compose v2.24+, about **8 GB of memory available to
Docker** and 10 GB of disk. On Windows with WSL 2, put this in `%UserProfile%\.wslconfig` and restart Docker:

```ini
[wsl2]
memory=6GB
swap=4GB
```

```bash
cp .env.example .env          # then set LLM_API_KEY and GRAFANA_PASSWORD
docker compose up --build -d
```

The first build downloads the models into the images. After start-up the five bundled PDFs are queued for
indexing automatically; three of them are scans, so OCR takes several minutes. Follow it with:

```bash
curl http://localhost:8080/documents          # shows each document once it is indexed
docker compose logs -f ingestion-worker
```

| URL | What |
|---|---|
| http://localhost:8080 | Question page (`/docs` for the interactive API) |
| http://localhost:3000 | Grafana (`admin` / `GRAFANA_PASSWORD`): dashboards "RAG overview" and "RAG logs" |
| http://localhost:9090/alerts | Prometheus alert rules |
| http://localhost:9093 | Alertmanager |
| http://localhost:6333/dashboard | Qdrant (node 1) |

No API key yet? Set `LLM_BASE_URL=http://mock-llm:8000/v1` to run the whole system with a simulated LLM.
Answers are then placeholders, so use it for infrastructure tests only.

### Public "live URL" for Grafana

Set a strong `GRAFANA_PASSWORD` first, because this exposes Grafana to the internet.

```bash
docker compose --profile tunnel up -d tunnel
docker compose logs tunnel      # copy the https://....trycloudflare.com address
```

The address lasts while the container and your machine are running. For a permanent URL deploy the same
Compose project to a cloud VM.

## API

`POST /query`

```bash
curl -s http://localhost:8080/query -H "content-type: application/json" \
  -d '{"question": "Does motor insurance cover damage caused by flooding?"}'
```

| Request field | Default | Meaning |
|---|---|---|
| `question` | required | 3 to 2000 characters |
| `top_k` | 5 | chunks sent to the LLM (1 to 20) |
| `hybrid` | true | dense + BM25 with reciprocal rank fusion |
| `rerank` | false | cross-encoder reranking of 15 candidates |
| `include_contexts` | false | return the retrieved chunk text |

The response holds `answer`, `abstained`, `citations` (the sources the answer cites), `sources` (all
retrieved passages with document, page, section and version), `retrieval`, `usage` (tokens and estimated
cost), `timings_ms` and `request_id`.

| Status | Meaning |
|---|---|
| 200 | answered, or abstained (`abstained: true`) |
| 422 | invalid request |
| 429 | overloaded, or the LLM provider's rate limit; honour `Retry-After` |
| 503 | a dependency is down; if it is the LLM, the retrieved `sources` are still returned |

| Other endpoint | Purpose |
|---|---|
| `POST /documents` (multipart `file`) | upload a PDF, TXT or MD file; returns `job_id` or `duplicate` |
| `GET /jobs/{job_id}` | `queued`, `processing`, `indexed`, `duplicate` or `failed` |
| `GET /documents` | indexed documents with version and chunk count |
| `GET /health`, `GET /metrics` | on every service (metrics are not exposed through the public port) |

```bash
curl -F "file=@new-policy.pdf" http://localhost:8080/documents
```

Uploading a changed file under the same name creates a new version and removes the old vectors only after
the new ones are searchable.

## Scaling

```bash
docker compose up -d --scale api=2 --scale retrieval=2 --scale generation=2 --scale embedding-query=2
docker compose up -d --scale ingestion-worker=4
```

nginx re-resolves service names every 5 seconds, so no reload is needed. The monitoring stack can also be
run alone: `docker compose -f docker-compose.monitoring.yml up -d`.

Qdrant shard and replica counts are set when the collection is created (`QDRANT_SHARDS`,
`QDRANT_REPLICATION`). To change them, delete the collection and re-index.

## Dataset

The five PDFs in `data/documents/` are the snapshot downloaded from
https://ublinsurers.com/media/policy-wordings on 2026-12-10. If your instructor distributes an approved
snapshot, replace these files with it. They remain the property of UBL Insurers Limited and are included
for coursework only.

The evaluation set is [evaluation/dataset.jsonl](evaluation/dataset.jsonl): 54 questions with reference
answers, source document and page, and verbatim evidence passages (16 simple, 11 complex, 10
cross-document, 7 exclusions, 5 unanswerable, 5 irrelevant). Edit `evaluation/build_dataset.py` and rerun
it to change them.

## Evaluation

```bash
pip install -r requirements/dev.txt

# Retrieval experiments (no API key): chunk size, overlap, top-k, reranking, hybrid, embedding model
python -m evaluation.experiments

# The same configurations with answers and judge metrics (needs LLM_API_KEY in the environment)
python -m evaluation.experiments --llm

# End-to-end evaluation of the running system
docker compose --profile eval run --rm evaluation
```

Results are written to `evaluation/results/`. The judge waits out provider rate limits (`--rpm`) and caches
its verdicts, so an interrupted run can be restarted.

## Load and fault testing

Set `LLM_BASE_URL=http://mock-llm:8000/v1` and `CACHE_ENABLED=false` in `.env`, run `docker compose up -d`,
then:

```bash
python loadtest/run_matrix.py --mode docker --label docker-mock      # 1/2/4 replicas x 1..100 users
python loadtest/plot.py loadtest/results/docker-mock.csv
python reliability/fault_tests.py --mode docker
```

Keep runs against a real LLM separate and small, for example
`--label docker-real --replicas 1 --users 1 10`: provider rate limits will dominate beyond that.

## Running without Docker (development only)

`scripts/native_stack.py` runs the services as local processes with a real Qdrant cluster and nginx. Put the
[Qdrant release binary](https://github.com/qdrant/qdrant/releases) in `../.runtime/qdrant/` and an
[nginx build](https://nginx.org/en/download.html) in `../.runtime/`, then run
`python scripts/native_stack.py`. The load and fault scripts accept `--mode native`.

## Tests

```bash
python -m pytest -q
```

CI (`.github/workflows/ci.yml`) runs the tests, validates the Compose and Prometheus files, and fails if
retrieval recall on the evaluation set regresses.

## Layout

```
rag/                services and shared pipeline code
docker/             Dockerfiles
nginx/              load balancer configuration
monitoring/         Prometheus, alerts, Alertmanager, Loki, Alloy, Grafana dashboards
data/documents/     policy PDFs
evaluation/         dataset, metrics, experiments, end-to-end evaluation, results
loadtest/           Locust file, matrix runner, plots, results
reliability/        failure scenarios and results
scripts/            native test harness
docs/               architecture and report
```
