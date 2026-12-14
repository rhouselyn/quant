"""The external completion marker must release only an idle GPU."""
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "attention_sink_runner", Path(__file__).resolve().parents[1] / "scripts/run_attention_sink_experiment.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.mark.parametrize("stage", ["complete", "completed", "done", "backbones_finished", "failed", "resource_cap"])
def test_external_terminal_and_idle_gpu_can_proceed(stage):
    assert runner.external_gpu_ready(True, stage, 446, 0)


@pytest.mark.parametrize("stage,memory,utilization", [
    ("running", 446, 0), (None, 446, 0), ("complete", 1759, 0), ("complete", 446, 100),
])
def test_unknown_running_or_busy_gpu_cannot_proceed(stage, memory, utilization):
    assert not runner.external_gpu_ready(True, stage, memory, utilization)


def test_absent_external_batch_still_requires_idle_gpu():
    assert runner.external_gpu_ready(False, None, 446, 0)
    assert not runner.external_gpu_ready(False, None, 1759, 0)
