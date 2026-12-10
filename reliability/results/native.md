Run mode: native, simulated LLM.

| Scenario | Expected | Observed | Result |
|---|---|---|---|
| Embedding replica fails | Route requests to available replicas | 1 of 2 replicas killed; 20 queries -> {200: 20}, slowest 3.37s | PASS |
| Qdrant node fails | Continue retrieval where replication permits | qdrant2 stopped (3 shards, replication 2); 20 queries -> {200: 20}, slowest 2.95s | PASS |
| LLM API unavailable | Bounded retries and graceful error | HTTP 503 error=llm_unavailable reason='unreachable (ConnectError)', 5 sources returned, after 7.87s | PASS |
| Invalid document uploaded | Log failure without crashing ingestion | broken PDF -> failed (not a readable PDF (FileDataError)); next upload -> indexed | PASS |
| Duplicate document uploaded | Prevent duplicate indexing | same file -> duplicate, renamed copy -> duplicate, documents 6 -> 6 | PASS |
| High concurrent load | Load balancing or controlled backpressure | 400 queries, 200 at a time -> {200: 381, 429: 19}, slowest 7.5s | PASS |
| Relevant context unavailable | Abstain | HTTP 200, abstained=True, best score=0.7347 | PASS |
