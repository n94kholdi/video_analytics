#!/usr/bin/env python3
"""One assertion per S5 gate bullet. Exits non-zero if any bullet fails.

    cd video_analytics && .venv/bin/python scripts/load/fruit_gate_check.py
"""

from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from app.fruit.cadence import FruitCadence  # noqa: E402
from app.fruit.dispatcher import FruitDispatcher  # noqa: E402
from app.fruit.model import FruitMetrics, FruitStage, RunStatus  # noqa: E402
from app.fruit.settings import FruitSettings  # noqa: E402
from app.fruit.source import InMemoryFruitSource  # noqa: E402
from app.fruit.store import InMemoryStageStore, ProcessedFrameStore  # noqa: E402
from app.fruit.testing import (  # noqa: E402
    FakeClock,
    FakeQuality,
    FakeSam,
    build_harness,
    make_profile,
    run_simulation,
)
from app.fruit.worker import FruitRunExecutor, RecordingFinisher  # noqa: E402
from app.queue.memory import InMemoryBroker  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
NEXT = REPO / "Tarebar-Smart-Monitoring-Platform" / "src"
results: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str) -> None:
    results.append((name, bool(condition), detail))


def settings() -> FruitSettings:
    return FruitSettings(
        enabled=True,
        backend="memory",
        sweep_interval_seconds=15.0,
        max_claims_per_tick=16,
        max_in_flight=4,
        manual_reserved_slots=1,
    )


# 1. 80 cameras at 5 minutes sustain no backlog.
h = build_harness(FakeClock(), settings())
load = run_simulation(h, cameras=80, interval_minutes=5, duration_seconds=1800)
check(
    "80 cameras at 5 minutes sustain no backlog",
    load.dropped == 0 and load.final_depth == 0 and load.completed == load.due and load.max_depth <= 32,
    f"due={load.due} completed={load.completed} dropped={load.dropped} "
    f"maxDepth={load.max_depth} finalDepth={load.final_depth}",
)

# 2. Next.js no longer blocks on a long job.
route = NEXT / "app" / "api" / "fruit-sampling" / "run" / "route.ts"
instrumentation = NEXT / "instrumentation.ts"
service = NEXT / "modules" / "fruit-sampling" / "service.ts"
blocked = any(
    token in route.read_text(encoding="utf-8")
    for token in ("maxDuration = 600", "executeSamplingRun")
)
loop = any(
    token in instrumentation.read_text(encoding="utf-8")
    for token in ("fruitSamplingService", "setTimeout(loop")
)
runner_gone = not (NEXT / "modules" / "fruit-sampling" / "runner.ts").exists()
tick_gone = not (NEXT / "app" / "api" / "fruit-sampling" / "tick").exists()
queued = "queued: true" in service.read_text(encoding="utf-8")
check(
    "Next.js no longer blocks on a long job",
    not blocked and not loop and runner_gone and tick_gone and queued,
    f"route_blocking={blocked} loop={loop} runner_removed={runner_gone} "
    f"tick_route_removed={tick_gone} queued_run={queued}",
)

# 3. One failed job does not stop the others.
h = build_harness(FakeClock(), settings(), sam=FakeSam(fail_cameras={"cam-002"}))
for index in range(5):
    h.source.add_profile(make_profile(index, quality_enabled=False), next_due_at=h.clock.now)
h.sweep()
h.drain()
succeeded = [o for o in h.finisher.outcomes if o.status is RunStatus.SUCCEEDED]
isolation = len({o.camera_id for o in succeeded}) == 4 and bool(h.broker.dlq_entries("q.sam.fruit"))
check(
    "One failed job does not stop the others",
    isolation,
    f"succeeded={sorted(o.camera_id for o in succeeded)} dlq={len(h.broker.dlq_entries('q.sam.fruit'))}",
)

# 4. Timeout and stale-run recovery are independent of the web process.
h = build_harness(FakeClock(), settings())
h.source.add_profile(make_profile(0, quality_enabled=False), next_due_at=h.clock.now)
run = h.source.claim_due(h.clock.now, limit=1)[0].run
h.stages.start(run.run_id, FruitStage.COUNT, h.clock.now, 1)
h.clock.advance(h.settings.stale_after_seconds + 1)
recovered = h.stale()
worker_text = (REPO / "video_analytics" / "app" / "fruit" / "worker.py").read_text(encoding="utf-8")
independent = (
    len(recovered) == 1
    and h.source.run(run.run_id).status is RunStatus.FAILED
    and "urllib" not in worker_text.split("class FruitStaleRecovery")[1]
)
check(
    "Timeout and stale-run recovery are independent of the web process",
    independent,
    f"recovered={len(recovered)} run_status={h.source.run(run.run_id).status.value} "
    f"watchdog_uses_http={'urllib' in worker_text.split('class FruitStaleRecovery')[1]}",
)

# 5. Manual runs are preserved.
h = build_harness(FakeClock(), settings())
h.source.add_profile(make_profile(0, quality_enabled=False), next_due_at=None)
manual = h.source.add_manual_run("cam-000", scheduled_for=h.clock.now)
report = h.sweep()
h.drain()
manual_ok = (
    report.manual == 1
    and h.source.run(manual.run_id).status is RunStatus.SUCCEEDED
    and bool(h.finisher.by_run(manual.run_id))
)
check(
    "Manual runs are preserved",
    manual_ok,
    f"claimed={report.manual} run_status={h.source.run(manual.run_id).status.value}",
)

# 6. Each run stores only the processed image + prediction; no skipped frame.
clock = FakeClock()
aligned = -(-int(clock.now) // 1800) * 1800
clock.now = float(aligned)
cfg = FruitSettings(enabled=True, backend="memory")
cadence = FruitCadence(jitter_ratio=0.1, jitter_window_seconds=60.0)
source = InMemoryFruitSource(cadence=cadence)
broker = InMemoryBroker(clock=clock)
stages = InMemoryStageStore()
root = tempfile.mkdtemp(prefix="fruit-gate-")
artifacts = ProcessedFrameStore(root)
metrics = FruitMetrics()
executor = FruitRunExecutor(FakeSam(), FakeQuality(), artifacts, stages, RecordingFinisher(), cfg, metrics, clock)
dispatcher = FruitDispatcher(source, broker, executor, stages, cfg, metrics, cadence, clock)
source.add_profile(make_profile(0, count_minutes=5, quality_minutes=30), next_due_at=clock.now)
dispatcher.sweep()
for _ in range(100):
    if dispatcher.consume(max_items=1) == 0:
        break
two_stage_run = source.runs()[0]
images = artifacts.refs(two_stage_run.run_id)

skipped = build_harness(FakeClock(), settings(), sam=FakeSam(no_image_cameras={"cam-000"}))
skipped.source.add_profile(make_profile(0, quality_enabled=False), next_due_at=skipped.clock.now)
skipped.sweep()
skipped.drain()
skipped_run = skipped.source.runs()[0]
artifact_ok = (
    len(images) == 1
    and stages.get(two_stage_run.run_id, FruitStage.QUALITY).artifact_ref
    == stages.get(two_stage_run.run_id, FruitStage.COUNT).artifact_ref
    and len(skipped.artifacts.refs(skipped_run.run_id)) == 0
    and len(skipped.artifacts.skipped) >= 1
)
check(
    "Each run stores only the processed image + prediction; no skipped frame is stored",
    artifact_ok,
    f"two_stage_images={len(images)} skipped_images={len(skipped.artifacts.refs(skipped_run.run_id))} "
    f"skipped_notes={len(skipped.artifacts.skipped)}",
)

width = max(len(name) for name, _, _ in results)
for name, ok, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail}")
failed = [name for name, ok, _ in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} gate bullets pass")
raise SystemExit(1 if failed else 0)
