"""Query workload:  locust -f loadtest/locustfile.py --host http://localhost:8080

Questions come from the evaluation set. A random suffix defeats the retrieval cache unless
LOADTEST_CACHE_FRIENDLY=1, so the measurement reflects the full embedding and search path.
"""
import json
import os
import random
from pathlib import Path

from locust import HttpUser, between, task

DATASET = Path(__file__).parents[1] / "evaluation" / "dataset.jsonl"
QUESTIONS = [json.loads(line)["question"] for line in DATASET.read_text(encoding="utf-8").splitlines() if line]
CACHE_FRIENDLY = os.getenv("LOADTEST_CACHE_FRIENDLY") == "1"


class PolicyUser(HttpUser):
    wait_time = between(float(os.getenv("WAIT_MIN", "0.1")), float(os.getenv("WAIT_MAX", "0.5")))

    @task
    def ask(self):
        question = random.choice(QUESTIONS)
        if not CACHE_FRIENDLY:
            question = f"{question} (ref {random.randrange(10**9)})"
        with self.client.post("/query", json={"question": question}, name="/query",
                              timeout=120, catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
