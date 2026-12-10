"""Generate the Grafana dashboard JSON files:  python monitoring/grafana/make_dashboards.py"""
import json
from pathlib import Path

OUT = Path(__file__).parent / "dashboards"
PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}


def quantile(q, metric, by="le"):
    return f"histogram_quantile({q}, sum by ({by}) (rate({metric}_bucket[1m])))"


def panel(title, targets, unit="short", kind="timeseries", width=8, datasource=PROM):
    return {
        "title": title, "type": kind, "datasource": datasource, "_width": width,
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "targets": [{"refId": chr(65 + i), "expr": expr, "legendFormat": legend, "datasource": datasource}
                    for i, (expr, legend) in enumerate(targets)],
    }


def dashboard(uid, title, panels):
    x = y = 0
    for i, p in enumerate(panels, start=1):
        width = p.pop("_width")
        height = 5 if p["type"] == "stat" else 8 if p["type"] != "logs" else 12
        if x + width > 24:
            x, y = 0, y + 8
        p.update(id=i, gridPos={"x": x, "y": y, "w": width, "h": height})
        x += width
    return {"uid": uid, "title": title, "tags": ["rag"], "schemaVersion": 39, "refresh": "5s",
            "time": {"from": "now-30m", "to": "now"}, "panels": panels}


overview = dashboard("rag-overview", "RAG overview", [
    panel("Requests per second", [("sum(rate(rag_queries_total[1m]))", "qps")], "reqps", "stat", 6),
    panel("Error rate", [('100 * (sum(rate(rag_queries_total{outcome=~"error|rejected"}[5m])) or vector(0)) / '
                          'clamp_min(sum(rate(rag_queries_total[5m])), 0.001)', "errors")], "percent", "stat", 6),
    panel("Estimated LLM cost (24h)", [("sum(increase(llm_cost_usd_total[24h]))", "USD")], "currencyUSD", "stat", 6),
    panel("Indexed chunks in Qdrant", [("max(qdrant_collection_points)", "points")], "short", "stat", 6),
    panel("Throughput by outcome", [("sum by (outcome) (rate(rag_queries_total[1m]))", "{{outcome}}")], "reqps"),
    panel("End-to-end latency P50 / P95 / P99", [
        (quantile(0.5, "rag_e2e_duration_seconds"), "p50"),
        (quantile(0.95, "rag_e2e_duration_seconds"), "p95"),
        (quantile(0.99, "rag_e2e_duration_seconds"), "p99")], "s"),
    panel("Stage latency P95", [(quantile(0.95, "rag_stage_duration_seconds", "le, stage"), "{{stage}}")], "s"),
    panel("HTTP request rate per service", [("sum by (service) (rate(http_requests_total[1m]))", "{{service}}")],
          "reqps"),
    panel("HTTP 5xx / 429 per service", [
        ('sum by (service, status) (rate(http_requests_total{status=~"5..|429"}[1m]))', "{{service}} {{status}}")],
        "reqps"),
    panel("Dependency errors", [("sum by (dependency, reason) (rate(rag_upstream_errors_total[1m]))",
                                 "{{dependency}} {{reason}}")], "reqps"),
    panel("CPU per service instance (cores)", [("rate(process_cpu_seconds_total[1m])", "{{job}} {{instance}}")]),
    panel("Memory per service instance", [("process_resident_memory_bytes", "{{job}} {{instance}}")], "bytes"),
    panel("Container CPU (cAdvisor)", [
        ('sum by (container_label_com_docker_compose_service) '
         '(rate(container_cpu_usage_seconds_total{container_label_com_docker_compose_project="insurance-ragops"}[1m]))',
         "{{container_label_com_docker_compose_service}}")]),
    panel("Token consumption", [("sum by (direction) (rate(llm_tokens_total[5m])) * 60", "{{direction}} / min")]),
    panel("LLM API calls", [("sum by (outcome) (rate(llm_requests_total[1m]))", "{{outcome}}")], "reqps"),
    panel("Cumulative LLM cost", [("sum(llm_cost_usd_total)", "USD")], "currencyUSD"),
    panel("Ingestion throughput", [("sum(rate(ingestion_chunks_total[1m]))", "chunks/s"),
                                   ("sum(rate(ingestion_documents_total[1m]))", "documents/s")]),
    panel("Ingestion queue and failures", [("max(ingestion_queue_depth)", "queued"),
                                           ("max(ingestion_dead_letters)", "dead letters")]),
    panel("Documents by result", [("sum by (status) (ingestion_documents_total)", "{{status}}")]),
    panel("Qdrant storage per node", [("qdrant_storage_bytes", "{{node}}")], "bytes"),
    panel("Qdrant query latency P95", [
        ('histogram_quantile(0.95, sum by (le, instance) (rate(rest_responses_duration_seconds_bucket'
         '{endpoint=~".*points/query.*"}[5m])))', "{{instance}}")], "s"),
    panel("Qdrant vectors and replica health", [
        ("max by (instance) (collection_vectors)", "vectors {{instance}}"),
        ("max(collection_dead_replicas)", "dead replicas")]),
    panel("Retrieval cache hit ratio", [('sum(rate(rag_cache_requests_total{result="hit"}[5m])) / '
                                         'clamp_min(sum(rate(rag_cache_requests_total[5m])), 0.001)', "hit ratio")],
          "percentunit"),
    panel("Best retrieval score (median) and abstentions", [
        (quantile(0.5, "rag_top_dense_score"), "median top score"),
        ('sum(rate(rag_queries_total{outcome="abstained"}[5m])) / '
         'clamp_min(sum(rate(rag_queries_total[5m])), 0.001)', "abstention share")]),
    panel("Firing alerts", [('ALERTS{alertstate="firing"}', "{{alertname}} {{job}}")], "short", "timeseries", 8),
])

logs = dashboard("rag-logs", "RAG logs", [
    panel("Errors and warnings", [('{level=~"ERROR|WARNING"}', "")], kind="logs", width=24, datasource=LOKI),
    panel("Query trail (follow one request_id across services)",
          [('{service=~"api|retrieval|generation|embedding-query"} | json | request_id!="-"', "")],
          kind="logs", width=24, datasource=LOKI),
    panel("Ingestion", [('{service=~"ingestion.*"}', "")], kind="logs", width=24, datasource=LOKI),
])

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for data in (overview, logs):
        (OUT / f"{data['uid']}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print("wrote", data["uid"], len(data["panels"]), "panels")
