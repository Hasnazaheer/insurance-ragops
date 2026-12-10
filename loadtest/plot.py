"""Comparative graphs from a matrix CSV:  python loadtest/plot.py loadtest/results/native-mock.csv"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PANELS = [("throughput_rps", "Throughput (requests/s)"), ("avg_ms", "Average latency (ms)"),
          ("p95_ms", "P95 latency (ms)"), ("error_rate_pct", "Error rate (%)"),
          ("cpu_pct_total", "CPU, all services (% of one core)"), ("mem_mb_total", "Memory, all services (MB)")]


def main(path: str) -> None:
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    figure, axes = plt.subplots(2, 3, figsize=(15, 8))
    for axis, (key, title) in zip(axes.flat, PANELS):
        for replicas, marker in zip(sorted({int(r["replicas"]) for r in rows}), "osD^v"):
            series = sorted((int(r["users"]), float(r[key])) for r in rows if int(r["replicas"]) == replicas)
            axis.plot(*zip(*series), marker=marker, label=f"{replicas} replica(s)")
        axis.set_title(title)
        axis.set_xlabel("concurrent users")
        axis.grid(alpha=0.3)
        axis.set_ylim(bottom=0)
    axes.flat[0].legend()
    figure.suptitle(f"Load test: {Path(path).stem}")
    figure.tight_layout()
    out = Path(path).with_suffix(".png")
    figure.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
