"""Failure scenarios from the assignment, run against a live system.

Docker (stack up, with LLM_BASE_URL=http://mock-llm:8000/v1 in .env):
    python reliability/fault_tests.py --mode docker
Native test harness:
    python reliability/fault_tests.py --mode native
Writes reliability/results/<mode>.md with the observed behaviour.
"""
import argparse
import concurrent.futures
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).parents[1]


class Docker:
    host = "http://localhost:8080"

    def compose(self, *args):
        return subprocess.run(["docker", "compose", *args], cwd=ROOT, check=True, capture_output=True,
                              text=True).stdout

    def scale(self, service, replicas):
        self.compose("up", "-d", "--no-recreate", "--wait", "--scale", f"{service}={replicas}", service)
        time.sleep(8)

    def kill_one(self, service):
        container = self.compose("ps", "-q", service).split()[0]
        subprocess.run(["docker", "kill", container], check=True, capture_output=True)

    def stop_service(self, service):
        self.compose("stop", service)

    def start_service(self, service):
        self.compose("start", service)
        time.sleep(10)

    def close(self):
        pass


def native():
    sys.path.insert(0, str(ROOT / "scripts"))
    from native_stack import PUBLIC, Stack

    stack = Stack(mock_llm=True, cache=False)
    stack.start()
    stack.wait_indexed()
    stack.host, stack.close = PUBLIC, stack.stop
    return stack


client = httpx.Client(timeout=90, trust_env=False)


def ask(host, question="Does motor insurance cover damage caused by flooding?"):
    started = time.perf_counter()
    try:
        response = client.post(f"{host}/query", json={"question": f"{question} (ref {uuid.uuid4().hex[:6]})"})
        body = response.json()
        return response.status_code, body, time.perf_counter() - started
    except (httpx.HTTPError, ValueError) as exc:
        return type(exc).__name__, {}, time.perf_counter() - started


def burst(host, n=20):
    outcomes = [ask(host) for _ in range(n)]
    return Counter(o[0] for o in outcomes), max(o[2] for o in outcomes)


def wait_job(host, job_id, seconds=180):
    deadline = time.time() + seconds
    while time.time() < deadline:
        status = client.get(f"{host}/jobs/{job_id}").json()
        if status["status"] not in ("queued", "processing"):
            return status
        time.sleep(1)
    return {"status": "timeout"}


def upload(host, name, data):
    return client.post(f"{host}/documents", files={"file": (name, data)})


# ------------------------------------------------------------------ scenarios
def embedding_replica_fails(system):
    system.scale("embedding-query", 2)
    system.kill_one("embedding-query")
    codes, slowest = burst(system.host)
    system.scale("embedding-query", 1)
    return codes == {200: 20}, f"1 of 2 replicas killed; 20 queries -> {dict(codes)}, slowest {slowest:.2f}s"


def qdrant_node_fails(system):
    system.stop_service("qdrant2")
    codes, slowest = burst(system.host)
    system.start_service("qdrant2")
    return codes == {200: 20}, (f"qdrant2 stopped (3 shards, replication 2); 20 queries -> {dict(codes)}, "
                                f"slowest {slowest:.2f}s")


def llm_unavailable(system):
    system.stop_service("mock-llm")
    status, body, seconds = ask(system.host)
    system.start_service("mock-llm")
    ok = status == 503 and body.get("error") == "llm_unavailable" and bool(body.get("sources")) and seconds < 60
    return ok, (f"HTTP {status} error={body.get('error')} reason={body.get('reason')!r}, "
                f"{len(body.get('sources', []))} sources returned, after {seconds:.2f}s")


def invalid_document(system):
    response = upload(system.host, f"broken-{uuid.uuid4().hex[:6]}.pdf", b"%PDF-1.4 this is not really a pdf")
    status = wait_job(system.host, response.json()["job_id"])
    good = upload(system.host, "after-failure.txt", f"Valid note {uuid.uuid4()}: theft is covered.".encode())
    next_status = wait_job(system.host, good.json()["job_id"])
    ok = status["status"] == "failed" and next_status["status"] == "indexed"
    return ok, f"broken PDF -> {status['status']} ({status.get('error')}); next upload -> {next_status['status']}"


def duplicate_document(system):
    before = client.get(f"{system.host}/documents").json()
    data = (ROOT / "data" / "documents" / "Motor-Insurance-Policy-Wording.pdf").read_bytes()
    same = upload(system.host, "Motor-Insurance-Policy-Wording.pdf", data).json()
    renamed = upload(system.host, "motor-copy.pdf", data).json()
    after = client.get(f"{system.host}/documents").json()
    ok = same["status"] == renamed["status"] == "duplicate" and len(before) == len(after)
    return ok, f"same file -> {same['status']}, renamed copy -> {renamed['status']}, documents {len(before)} -> {len(after)}"


def high_load(system):
    with concurrent.futures.ThreadPoolExecutor(max_workers=200) as pool:
        outcomes = list(pool.map(lambda _: ask(system.host), range(400)))
    codes = Counter(o[0] for o in outcomes)
    ok = set(codes) <= {200, 429} and codes[200] > 0
    return ok, f"400 queries, 200 at a time -> {dict(codes)}, slowest {max(o[2] for o in outcomes):.1f}s"


def context_unavailable(system):
    status, body, _ = ask(system.host, "What is the price of Bitcoin today?")
    return status == 200 and bool(body.get("abstained")), (
        f"HTTP {status}, abstained={body.get('abstained')}, best score={body.get('retrieval', {}).get('best_score')}")


SCENARIOS = [
    ("Embedding replica fails", "Route requests to available replicas", embedding_replica_fails),
    ("Qdrant node fails", "Continue retrieval where replication permits", qdrant_node_fails),
    ("LLM API unavailable", "Bounded retries and graceful error", llm_unavailable),
    ("Invalid document uploaded", "Log failure without crashing ingestion", invalid_document),
    ("Duplicate document uploaded", "Prevent duplicate indexing", duplicate_document),
    ("High concurrent load", "Load balancing or controlled backpressure", high_load),
    ("Relevant context unavailable", "Abstain", context_unavailable),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["docker", "native"], default="docker")
    args = parser.parse_args()
    system = native() if args.mode == "native" else Docker()
    lines = ["| Scenario | Expected | Observed | Result |", "|---|---|---|---|"]
    failed = 0
    try:
        for name, expected, scenario in SCENARIOS:
            try:
                ok, observed = scenario(system)
            except Exception as exc:
                ok, observed = False, f"test error: {type(exc).__name__}: {exc}"
            failed += not ok
            line = f"| {name} | {expected} | {observed} | {'PASS' if ok else 'FAIL'} |"
            lines.append(line)
            print(line, flush=True)
    finally:
        system.close()
    out = ROOT / "reliability" / "results" / f"{args.mode}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"Run mode: {args.mode}, simulated LLM.\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
