"""Show how long each part of a Serving release took (read-only).

Called by the "Release Serving to Kubernetes" workflow after the rollout. It joins
the durations measured by the workflow with the ones Kubernetes and Serving recorded
for the new pod, then prints one table in the log and in the job summary.

    python scripts/report_release_timings.py <timings.tsv> <pipeline run id>
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

NAMESPACE = "mlops"
SELECTOR = "app.kubernetes.io/name=mlops-serving"


def parse_time(value: str) -> datetime:
    # Container logs have nanoseconds; Python keeps microseconds.
    value = re.sub(r"(\.\d{6})\d+", r"\1", value.strip())
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def workflow_rows(text: str) -> list[tuple[str, float]]:
    rows = []
    for line in text.splitlines():
        name, _, milliseconds = line.rpartition("\t")
        if name and milliseconds.isdigit():
            rows.append((name, int(milliseconds) / 1000))
    return rows


def select_pod(pods: dict, run_id: str) -> dict | None:
    """Newest pod created for the approved pipeline run."""
    matching = [
        pod
        for pod in pods.get("items", [])
        if pod["metadata"].get("annotations", {}).get("mlops/run-id") == run_id
    ]
    return max(matching, key=lambda pod: pod["metadata"]["creationTimestamp"], default=None)


def pod_rows(pod: dict, log: str) -> list[tuple[str, float]]:
    """Consecutive phases of the pod; stops at the first phase that was not reached."""
    conditions = {
        item["type"]: item["lastTransitionTime"]
        for item in pod["status"].get("conditions", [])
        if item["status"] == "True"
    }
    statuses = pod["status"].get("containerStatuses") or [{}]
    started = statuses[0].get("state", {}).get("running", {}).get("startedAt")

    def logged(message: str) -> str | None:
        return next((line.split(" ", 1)[0] for line in log.splitlines() if message in line), None)

    points = [
        ("", pod["metadata"]["creationTimestamp"]),
        ("Pod: scheduling, image check, container start", started),
        ("Pod: Python and FastAPI start", logged("Started server process")),
        ("Pod: MLflow import, model download and load", logged("Application startup complete")),
        ("Pod: readiness probe accepted", conditions.get("Ready")),
    ]
    rows = []
    for (_, before), (name, after) in zip(points, points[1:]):
        if not before or not after:
            break
        # Kubernetes only records whole seconds, so a phase can look slightly negative.
        rows.append((name, max(0.0, (parse_time(after) - parse_time(before)).total_seconds())))
    return rows


def table(rows: list[tuple[str, float]]) -> str:
    lines = ["| Operation | Duration |", "|---|---:|"]
    lines += [f"| {name} | {seconds:.1f} s |" for name, seconds in rows]
    return "\n".join(lines)


def kubectl(*arguments: str) -> str:
    return subprocess.run(
        ["kubectl", "--namespace", NAMESPACE, "--request-timeout=15s", *arguments],
        check=True, capture_output=True, encoding="utf-8", errors="replace", timeout=30,
    ).stdout


def main(argv: list[str]) -> int:
    timings, run_id = Path(argv[0]), argv[1]
    rows = workflow_rows(timings.read_text(encoding="utf-8")) if timings.is_file() else []
    try:
        pod = select_pod(json.loads(kubectl("get", "pods", "-l", SELECTOR, "-o", "json")), run_id)
        if pod:
            name = pod["metadata"]["name"]
            rows += pod_rows(pod, kubectl("logs", name, "--timestamps", "--limit-bytes=20000"))
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        print(f"::warning::Pod timings are unavailable: {type(exc).__name__}")
    report = table(rows)
    print(report)
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(f"### Release timings\n\n{report}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
