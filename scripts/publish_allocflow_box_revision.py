"""Freeze/publish the preregistered a005 only after its parent has completed."""
import os
from pathlib import Path
import sys


def main():
    root = Path(os.environ["QUANT_PROJECT_ROOT"])
    sys.path.insert(0, str(root / "outputs/research_worker_v1/host_a003"))
    import durable_research_worker as worker
    import run_allocflow_transfer as experiment
    assert experiment.ATTEMPT == "a005", "run the frozen a005 publication bundle"
    central = root / "outputs/research_worker_v1"
    assert experiment.read(central / "queue/state/allocflow_transfer_a004_report.json")["state"] == "done"
    parent = experiment.read(experiment.PARENT / "complete.json")
    for name, expected in parent["files"].items():
        assert experiment.sha(experiment.PARENT / name) == expected, ("parent differs", name)
    path = experiment.OUT / "jobs.json"
    if path.exists():
        for name, expected in experiment.read(experiment.OUT / "manifest.json")["files"].items():
            assert experiment.sha(name) == expected
        for job in experiment.read(path):
            worker.publish_job(central, job)
    else:
        experiment.publish()
    experiment.write(root / "outputs/allocflow_transfer_box_publication_v1/a001/complete.json",
                     dict(passed=True, parent_report_sha256=experiment.sha(experiment.PARENT / "complete.json"),
                          jobs_sha256=experiment.sha(path), manifest_sha256=experiment.sha(experiment.OUT / "manifest.json")))


if __name__ == "__main__":
    main()
