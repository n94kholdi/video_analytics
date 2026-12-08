#!/usr/bin/env python3
"""S6 gate checklist. Prints one line per acceptance bullet and exits 0/1."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PLATFORM = ROOT.parent
COMPOSE = PLATFORM / "tarebar-deployment" / "docker-compose.production.yml"
SERVICE = ROOT / "app" / "insights" / "service.py"
API = ROOT / "app" / "api" / "main.py"
FRUIT = PLATFORM / "fruit-pipeline" / "src" / "fruit_pipeline" / "dashboard_api.py"


def run(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout
    )


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    residency = run(["scripts/load/inference_residency_test.py", "--jobs", "1000"])
    residency_ok = residency.returncode == 0
    detail = ""
    if residency.stdout.strip():
        payload = json.loads(residency.stdout)
        detail = (
            f"jobs={payload['jobs']} unloads={payload['adapter'].get('unloads')} "
            f"vram={payload['vram'].get('source')} growth={payload['vram'].get('growth_after_plateau_mb')}MB"
        )
    checks.append(("models stay resident over 1000 jobs", residency_ok, detail))

    leak = run(
        ["scripts/load/inference_residency_test.py", "--jobs", "300", "--leak-mb", "2"]
    )
    checks.append(
        ("VRAM growth detector fires on a real leak", leak.returncode != 0, "300 jobs, +2MB/job")
    )

    priority = run(
        ["scripts/load/inference_priority_test.py", "--fruit-jobs", "100", "--incident-jobs", "20"]
    )
    priority_ok = priority.returncode == 0
    priority_detail = ""
    if priority.stdout.strip():
        payload = json.loads(priority.stdout)
        priority_detail = (
            f"p95={payload['incident_end_to_end_ms']['p95']}ms "
            f"slo={payload['slo_ms']}ms"
        )
    checks.append(("incident p95 under fruit load", priority_ok, priority_detail))

    tests = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/inference"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    match = re.search(r"(\d+) passed", tests.stdout)
    checks.append(
        (
            "tests/inference",
            tests.returncode == 0,
            f"{match.group(1)} passed" if match else "no result line",
        )
    )

    compose_text = COMPOSE.read_text(encoding="utf-8")
    explicit = "NVIDIA_VISIBLE_DEVICES: all" not in compose_text
    pinned = len(re.findall(r"NVIDIA_VISIBLE_DEVICES:", compose_text))
    checks.append(("NVIDIA_VISIBLE_DEVICES explicit per service", explicit, f"{pinned} declarations"))

    service_text = SERVICE.read_text(encoding="utf-8")
    api_text = API.read_text(encoding="utf-8")
    fruit_text = FRUIT.read_text(encoding="utf-8")
    no_job_unload = (
        "empty_cache()" not in service_text.split("def _generate", 1)[-1]
        and "VIDEO_INSIGHT_AUTO_RELEASE_GPU" not in api_text
        and "FRUIT_PIPELINE_AUTO_RELEASE_GPU\", False" in fruit_text
        and "FRUIT_ALLOW_JOB_UNLOAD" in fruit_text
    )
    checks.append(("no unload after a job in any service", no_job_unload, "maintenance-only paths"))

    failed = [name for name, ok, _ in checks if not ok]
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {('- ' + detail) if detail else ''}")
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks pass")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
