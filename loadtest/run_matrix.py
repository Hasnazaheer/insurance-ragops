"""Load-test matrix: replicas {1,2,4} x users {1,10,25,50,100}, with CPU and memory sampling.

Docker Compose deployment (run with the stack already up):
    python loadtest/run_matrix.py --mode docker --label docker-mock
Native processes on one machine (see scripts/native_stack.py):
    python loadtest/run_matrix.py --mode native --label native-mock

Use the mock LLM for infrastructure tests (LLM_BASE_URL=http://mock-llm:8000/v1) and keep those
results separate from runs against a real provider.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "loadtest" / "results"
SCALED = ["api", "retrieval", "generation", "embedding-query"]


class DockerBackend:
    def scale(self, replicas: int) -> None:
        flags = [x for s in SCALED for x in ("--scale", f"{s}={replicas}")]
        subprocess.run(["docker", "compose", "up", "-d", "--no-recreate", "--wait", *flags], cwd=ROOT, check=True)
        time.sleep(15)  # let nginx re-resolve the new replicas

    def sample(self) -> dict:
        """{service: (cpu_percent, memory_mb)} summed over replicas."""
        output = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}"],
                                capture_output=True, text=True, check=True).stdout
        usage: dict = {}
        for line in output.splitlines():
            row = json.loads(line)
            if not row["Name"].startswith("insurance-ragops-"):
                continue
            service = row["Name"].removeprefix("insurance-ragops-").rsplit("-", 1)[0]
            memory = row["MemUsage"].split("/")[0].strip()
            for unit, factor in (("GiB", 1024), ("MiB", 1), ("KiB", 1 / 1024), ("B", 1 / 1048576)):
                if memory.endswith(unit):
                    mb = float(memory[:-len(unit)]) * factor
                    break
            cpu, total = usage.get(service, (0.0, 0.0))
            usage[service] = (cpu + float(row["CPUPerc"].rstrip("%")), total + mb)
        return usage

    def close(self) -> None:
        pass


class NativeBackend:
    def __init__(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from native_stack import Stack

        self.stack = Stack(mock_llm=True, cache=False)
        self.stack.start()
        self.stack.wait_indexed()

    def scale(self, replicas: int) -> None:
        for service in SCALED:
            self.stack.scale(service, replicas)
        time.sleep(5)

    def sample(self) -> dict:
        return self.stack.usage()

    def close(self) -> None:
        self.stack.stop()


def warm_up(host: str) -> None:
    body = json.dumps({"question": "What does the motor policy cover?"}).encode()
    for _ in range(12):
        request = urllib.request.Request(f"{host}/query", body, {"content-type": "application/json"})
        urllib.request.urlopen(request, timeout=60).read()


def run_scenario(backend, host: str, label: str, replicas: int, users: int, seconds: int) -> dict:
    prefix = RESULTS / label / f"r{replicas}_u{users}"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    samples, done = [], threading.Event()

    def sampler():
        while not done.wait(3):
            try:
                samples.append(backend.sample())
            except Exception as exc:
                print("sample failed:", exc)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    subprocess.run([sys.executable, "-m", "locust", "-f", str(ROOT / "loadtest" / "locustfile.py"), "--headless",
                    "--host", host, "-u", str(users), "-r", str(max(1, users // 5)), "-t", f"{seconds}s",
                    "--csv", str(prefix), "--only-summary", "--loglevel", "WARNING", "--exit-code-on-error", "0"],
                   check=True, cwd=ROOT, capture_output=True)
    done.set()
    thread.join(timeout=15)

    with open(f"{prefix}_stats.csv", newline="") as handle:
        total = next(r for r in csv.DictReader(handle) if r["Name"] == "Aggregated")
    requests, failures = int(total["Request Count"]), int(total["Failure Count"])
    row = {
        "replicas": replicas, "users": users, "requests": requests,
        "throughput_rps": round(float(total["Requests/s"]), 2),
        "avg_ms": round(float(total["Average Response Time"]), 1),
        "p95_ms": float(total["95%"] or 0),
        "error_rate_pct": round(100 * failures / requests, 2) if requests else 0.0,
    }
    services = sorted({s for sample in samples for s in sample})
    for service in services:
        values = [sample[service] for sample in samples if service in sample]
        row[f"cpu_pct_{service}"] = round(sum(v[0] for v in values) / len(values), 1)
        row[f"mem_mb_{service}"] = round(max(v[1] for v in values), 1)
    row["cpu_pct_total"] = round(sum(row[f"cpu_pct_{s}"] for s in services), 1)
    row["mem_mb_total"] = round(sum(row[f"mem_mb_{s}"] for s in services), 1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["docker", "native"], default="docker")
    parser.add_argument("--host", default=None)
    parser.add_argument("--replicas", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--users", type=int, nargs="+", default=[1, 10, 25, 50, 100])
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    host = args.host or ("http://127.0.0.1:18080" if args.mode == "native" else "http://localhost:8080")
    os.environ.setdefault("PYTHONUTF8", "1")

    backend = NativeBackend() if args.mode == "native" else DockerBackend()
    rows = []
    try:
        for replicas in args.replicas:
            backend.scale(replicas)
            warm_up(host)
            for users in args.users:
                row = run_scenario(backend, host, args.label, replicas, users, args.seconds)
                rows.append(row)
                print({k: row[k] for k in ("replicas", "users", "throughput_rps", "avg_ms", "p95_ms",
                                           "error_rate_pct", "cpu_pct_total", "mem_mb_total")}, flush=True)
                fields = sorted({k for r in rows for k in r}, key=lambda k: k.startswith(("cpu_", "mem_")))
                with open(RESULTS / f"{args.label}.csv", "w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
