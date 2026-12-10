# Architecture

```mermaid
flowchart LR
    user([User]) -->|POST /query| lb
    admin([Operator]) -->|POST /documents| lb

    lb{{nginx load balancer}}

    subgraph online [Online pipeline - query processing]
        api[api gateway x N]
        retrieval[retrieval x N]
        embq[embedding-query x N<br/>dense + BM25 + reranker]
        generation[generation x N]
    end

    subgraph offline [Offline pipeline - ingestion]
        iapi[ingestion-api]
        queue[(Redis Stream)]
        worker[ingestion-worker x N<br/>parse, OCR, chunk]
        embi[embedding-ingest]
    end

    subgraph state [Shared vector store - 3 shards, replication 2]
        q1[(qdrant1)]
        q2[(qdrant2)]
        q3[(qdrant3)]
    end

    llm[[External LLM API]]

    lb --> api
    api --> retrieval
    retrieval --> embq
    retrieval -->|hybrid search| state
    retrieval -.cache.-> queue
    api --> generation --> llm

    lb --> iapi -->|job| queue --> worker
    worker --> embi
    worker -->|upsert| state

    subgraph obs [Monitoring stack]
        prom[Prometheus] --> am[Alertmanager]
        graf[Grafana] --> prom
        graf --> loki[Loki]
        alloy[Alloy] --> loki
        cad[cAdvisor] --> prom
    end

    online -.metrics.-> prom
    offline -.metrics.-> prom
    online -.logs.-> alloy
    offline -.logs.-> alloy
```

All arrows between services pass through the load balancer (omitted for readability), which is how
replicas are balanced and how a failed replica is skipped.

## Query sequence

```mermaid
sequenceDiagram
    participant U as User
    participant A as api
    participant R as retrieval
    participant E as embedding-query
    participant Q as Qdrant
    participant G as generation
    participant L as LLM API
    U->>A: question (X-Request-ID assigned)
    A->>R: /retrieve
    R->>E: /embed (dense + sparse)
    R->>Q: RRF hybrid query + best cosine score
    alt best score below threshold
        R-->>A: insufficient
        A-->>U: abstains, no LLM call
    else
        R-->>A: top-k chunks with metadata
        A->>G: /generate
        G->>L: prompt with numbered sources
        L-->>G: answer or INSUFFICIENT_CONTEXT
        G-->>A: answer + citations + token usage
        A-->>U: answer, sources (document, page, section), timings
    end
```

## Indexing sequence

1. `ingestion-api` validates the upload, rejects exact duplicates by SHA-256 and adds a job to the stream.
2. A worker in the consumer group takes the job and locks the document ID and content hash.
3. It parses the PDF (OCR for pages without a text layer), cleans and chunks it.
4. It embeds through `embedding-ingest` and upserts points with deterministic IDs.
5. Only then are points of the previous version deleted, so queries never see a gap.
6. Failures: invalid files go straight to a dead-letter stream; transient errors are retried up to three
   times; jobs of a crashed worker are claimed by another (`XAUTOCLAIM`).
