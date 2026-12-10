"""Run the whole system as local processes, for development and testing on a machine without Docker.

    python scripts/native_stack.py            # mock LLM
    python scripts/native_stack.py --real-llm # uses LLM_API_KEY from the environment

Uses the same service code, a real 3-node Qdrant cluster and nginx with a config derived from
nginx/nginx.conf. Redis is replaced by fakeredis. Expects these binaries (Windows or Linux):
    RUNTIME_DIR/qdrant/qdrant[.exe]   RUNTIME_DIR/nginx-*/nginx[.exe]  (or `nginx` on PATH)
Docker Compose is the supported deployment; this is only a test harness.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.getenv("RUNTIME_DIR", ROOT.parent / ".runtime")).resolve()
EXE = ".exe" if os.name == "nt" else ""
PUBLIC = "http://127.0.0.1:18080"

UPSTREAM_PORTS = {"api": 19000, "retrieval": 19100, "generation": 19200, "embedding-query": 19300,
                  "embedding-ingest": 19400, "ingestion-api": 19500, "mock-llm": 19600}
NGINX_NAMES = {"api": "api", "ingestion-api": "ingest_api", "retrieval": "retrieval", "generation": "generation",
               "embedding-query": "embed_q", "embedding-ingest": "embed_i"}
MODULES = {"api": "rag.gateway:app", "retrieval": "rag.retrieval_service:app",
           "generation": "rag.generation_service:app", "embedding-query": "rag.embedding_service:app",
           "embedding-ingest": "rag.embedding_service:app", "ingestion-api": "rag.ingestion_api:app",
           "mock-llm": "rag.mock_llm:app"}


class Stack:
    def __init__(self, mock_llm: bool = True, cache: bool = True, env: dict | None = None):
        self.mock_llm = mock_llm
        self.work = RUNTIME / "state"
        self.logs = RUNTIME / "logs"
        self.procs: dict[str, list[subprocess.Popen]] = {}
        self.env = {
            **os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(ROOT), "MODEL_THREADS": "2",
            "MODEL_CACHE": str(RUNTIME / "models"), "REDIS_URL": "redis://127.0.0.1:16379/0",
            "QDRANT_URL": "http://127.0.0.1:18333", "RETRIEVAL_URL": "http://127.0.0.1:18002",
            "GENERATION_URL": "http://127.0.0.1:18003", "CACHE_ENABLED": str(cache).lower(),
            "SEED_DIR": str(ROOT / "data" / "documents"), "INBOX_DIR": str(self.work / "inbox"),
            "QDRANT_STORAGE_ROOT": str(self.work / "qdrant"),
            "OCR_CACHE_DIR": str(ROOT / "evaluation" / "results" / "ocr_cache"), "NO_PROXY": "127.0.0.1,localhost",
            **(env or {}),
        }
        if mock_llm:
            self.env.update(LLM_BASE_URL="http://127.0.0.1:19600/v1", LLM_API_KEY="")

    # ------------------------------------------------------------------ helpers
    def _spawn(self, name: str, command: list[str], env: dict | None = None, cwd: Path = ROOT):
        log = open(self.logs / f"{name}-{len(self.procs.get(name, []))}.log", "ab")
        process = subprocess.Popen(command, cwd=cwd, env={**self.env, **(env or {})},
                                   stdout=log, stderr=subprocess.STDOUT)
        self.procs.setdefault(name, []).append(process)
        return process

    def _wait(self, url: str, seconds: int = 180) -> None:
        deadline = time.time() + seconds
        while time.time() < deadline:
            try:
                if httpx.get(url, timeout=2, trust_env=False).status_code < 500:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"{url} did not come up; see {self.logs}")

    def _uvicorn(self, service: str):
        port = UPSTREAM_PORTS[service] + len(self.procs.get(service, []))
        embed_url = "http://127.0.0.1:18001"
        env = {"SERVICE_NAME": service, "EMBEDDING_URL": embed_url}
        self._spawn(service, [sys.executable, "-m", "uvicorn", MODULES[service], "--port", str(port),
                              "--log-level", "warning"], env)
        return port

    # -------------------------------------------------------------------- nginx
    def _nginx_binary(self) -> str:
        found = sorted(RUNTIME.glob(f"nginx-*/nginx{EXE}"))
        return str(found[-1]) if found else shutil.which("nginx") or sys.exit("nginx not found")

    def _nginx_config(self) -> Path:
        text = (ROOT / "nginx" / "nginx.conf").read_text()
        for service, upstream in NGINX_NAMES.items():
            ports = [UPSTREAM_PORTS[service] + i for i, p in enumerate(self.procs.get(service, []))
                     if p.poll() is None] or [UPSTREAM_PORTS[service]]
            servers = " ".join(f"server 127.0.0.1:{p} max_fails=2 fail_timeout=5s;" for p in ports)
            text = re.sub(rf"(upstream {upstream}\s*\{{[^}}]*?)server [^;]+;", rf"\g<1>{servers}", text)
        qdrant = " ".join(f"server 127.0.0.1:{16401 + i} max_fails=1 fail_timeout=5s;" for i in range(3))
        text = re.sub(r"(upstream qdrant \{[^}]*?least_conn;)[^}]*?(keepalive)", rf"\1 {qdrant} \2", text)
        text = re.sub(r"\n\s*resolver [^\n]*", "", text)
        # Shared-memory zones exist for DNS re-resolution (unused here) and break reload on Windows.
        text = re.sub(r"zone \w+ 64k;", "", text)
        text = text.replace("/dev/stdout", "logs/access.log").replace("worker_processes auto;", "worker_processes 1;")
        for old, new in (("80", "18080"), ("8001", "18001"), ("8011", "18011"), ("8002", "18002"),
                         ("8003", "18003"), ("6333", "18333")):
            text = text.replace(f"listen {old};", f"listen 127.0.0.1:{new};")
        path = self.work / "nginx" / "conf" / "nginx.conf"
        for folder in ("conf", "logs", "temp"):
            (self.work / "nginx" / folder).mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def _nginx(self, *args: str) -> list[str]:
        return [self._nginx_binary(), "-p", str(self.work / "nginx"), "-c", "conf/nginx.conf", *args]

    def reload(self) -> None:
        self._nginx_config()
        subprocess.run(self._nginx("-s", "reload"), check=True, capture_output=True, cwd=self.work / "nginx")
        time.sleep(1.5)

    # ---------------------------------------------------------------- lifecycle
    def start_qdrant_node(self, number: int):
        storage = self.work / "qdrant" / f"qdrant{number}"
        storage.mkdir(parents=True, exist_ok=True)
        uri = f"http://127.0.0.1:{16420 + number}"
        command = [str(RUNTIME / "qdrant" / f"qdrant{EXE}"), "--uri", uri]
        if number > 1:
            command += ["--bootstrap", "http://127.0.0.1:16421"]
        self.procs.pop(f"qdrant{number}", None)
        self._spawn(f"qdrant{number}", command, cwd=storage, env={
            "QDRANT__CLUSTER__ENABLED": "true", "QDRANT__TELEMETRY_DISABLED": "true",
            "QDRANT__SERVICE__HTTP_PORT": str(16400 + number), "QDRANT__SERVICE__GRPC_PORT": str(16410 + number),
            "QDRANT__CLUSTER__P2P__PORT": str(16420 + number),
            "QDRANT__STORAGE__STORAGE_PATH": str(storage / "storage"),
            "QDRANT__STORAGE__SNAPSHOTS_PATH": str(storage / "snapshots")})
        self._wait(f"http://127.0.0.1:{16400 + number}/healthz", 60)

    def start_worker(self, count: int = 1):
        for _ in range(count):
            port = 19700 + len(self.procs.get("ingestion-worker", []))
            self._spawn("ingestion-worker", [sys.executable, "-m", "rag.ingestion_worker"], {
                "EMBEDDING_URL": "http://127.0.0.1:18011", "QDRANT_MIN_PEERS": "3", "METRICS_PORT": str(port)})

    def start(self, fresh: bool = True) -> None:
        if fresh and self.work.exists():
            shutil.rmtree(self.work, ignore_errors=True)
        self.work.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        self._spawn("redis", [sys.executable, "-c",
                              "from fakeredis import TcpFakeServer;"
                              "s=TcpFakeServer(('127.0.0.1',16379), server_type='redis'); s.serve_forever()"])
        for number in (1, 2, 3):
            self.start_qdrant_node(number)
        if self.mock_llm:
            self._uvicorn("mock-llm")
        ports = {service: self._uvicorn(service) for service in MODULES if service != "mock-llm"}
        self._nginx_config()
        self._spawn("lb", self._nginx(), cwd=self.work / "nginx")
        for port in ports.values():
            self._wait(f"http://127.0.0.1:{port}/health")
        self.start_worker(2)

    def wait_indexed(self, seconds: int = 900) -> dict:
        deadline = time.time() + seconds
        expected = len(list((ROOT / "data" / "documents").glob("*.pdf")))
        while time.time() < deadline:
            try:
                documents = httpx.get(f"{PUBLIC}/documents", timeout=5, trust_env=False).json()
                if len(documents) >= expected:
                    return documents
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(3)
        raise RuntimeError("indexing did not finish")

    # --------------------------------------------------------- fault injection
    def scale(self, service: str, replicas: int) -> None:
        running = [p for p in self.procs.get(service, []) if p.poll() is None]
        if len(running) != len(self.procs.get(service, [])):  # compact after a kill
            for process in running:
                process.terminate()
            self.procs[service], running = [], []
        while len(self.procs.get(service, [])) > replicas:
            self.procs[service].pop().terminate()
        new = [self._uvicorn(service) for _ in range(replicas - len(self.procs.get(service, [])))]
        for port in new:
            self._wait(f"http://127.0.0.1:{port}/health")
        self.reload()

    def kill_one(self, service: str) -> None:
        """Kill a replica abruptly and leave it in the load balancer, as a real crash would."""
        next(p for p in self.procs[service] if p.poll() is None).kill()

    def stop_service(self, service: str) -> None:
        for process in self.procs.get(service, []):
            process.kill()
            process.wait(timeout=20)

    def start_service(self, service: str) -> None:
        if service.startswith("qdrant"):
            self.start_qdrant_node(int(service[-1]))
            return
        self.procs[service] = []
        self._wait(f"http://127.0.0.1:{self._uvicorn(service)}/health")

    def usage(self) -> dict:
        """{service: (cpu_percent, memory_mb)} since the previous call."""
        if not hasattr(self, "_handles"):
            self._handles = {}
        result = {}
        for service, processes in self.procs.items():
            cpu = memory = 0.0
            for process in processes:
                if process.poll() is not None:
                    continue
                try:
                    parent = self._handles.setdefault(process.pid, psutil.Process(process.pid))
                    family = [parent] + [self._handles.setdefault(c.pid, c) for c in parent.children(recursive=True)]
                    for member in family:
                        cpu += member.cpu_percent()
                        memory += member.memory_info().rss / 1048576
                except psutil.Error:
                    pass
            name = "qdrant" if service.startswith("qdrant") else service
            old = result.get(name, (0.0, 0.0))
            result[name] = (old[0] + cpu, old[1] + memory)
        return result

    def stop(self) -> None:
        if (self.work / "nginx" / "logs" / "nginx.pid").exists():
            subprocess.run(self._nginx("-s", "stop"), capture_output=True, cwd=self.work / "nginx")
        for processes in self.procs.values():
            for process in processes:
                if process.poll() is None:
                    for child in psutil.Process(process.pid).children(recursive=True):
                        child.kill()
                    process.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-llm", action="store_true")
    parser.add_argument("--keep-state", action="store_true")
    arguments = parser.parse_args()
    stack = Stack(mock_llm=not arguments.real_llm)
    try:
        stack.start(fresh=not arguments.keep_state)
        print("indexed:", list(stack.wait_indexed()))
        print(f"ready at {PUBLIC}  (Ctrl+C to stop)")
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        pass
    finally:
        stack.stop()
