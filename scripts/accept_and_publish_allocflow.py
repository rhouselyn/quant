"""Accept a003 artifacts under the repaired system worker, then publish a004."""
import os
from pathlib import Path
import sys


def main():
    root = Path(os.environ["QUANT_PROJECT_ROOT"])
    host = root / "outputs/research_worker_v1/host_a003"
    sys.path.insert(0, str(host))
    import durable_research_worker as worker
    import psutil
    from worker_boundary_maintenance import shared_json
    central = root / "outputs/research_worker_v1"
    owner = shared_json(central / "queue/worker.lock")
    process = psutil.Process(owner["pid"])
    assert abs(process.create_time() - owner["create_time"]) < .001
    assert any(str(host / "durable_research_worker.py").lower() == x.strip('"').lower()
               for x in process.cmdline()), "recovery must use the repaired system host"
    maintenance = shared_json(central / "atomic_upgrade_a003/confirmation/complete.json")
    assert maintenance["passed"] and maintenance["research_interrupted"] is False
    import run_allocflow_transfer as experiment
    assert experiment.ATTEMPT == "a004", "run the frozen a004 recovery bundle"
    from allocflow_recovery import accept_recovery
    receipt = accept_recovery(root)
    assert receipt["passed"] and len(receipt["accepted_heads"]) == 5
    jobs_path = experiment.OUT / "jobs.json"
    if jobs_path.exists():
        manifest = experiment.read(experiment.OUT / "manifest.json")
        for name, expected in manifest["files"].items():
            assert experiment.sha(name) == expected, ("publication resume SHA mismatch", name)
        jobs = experiment.read(jobs_path)
        worker.validate_jobs(worker.original.scan_jobs(central) + [j for j in jobs
            if not (central / "queue/inbox" / (j["id"] + ".json")).exists()])
        for job in jobs:
            worker.publish_job(central, job)
    else:
        experiment.publish()
    experiment.write(root / "outputs/allocflow_transfer_recovery_v1/a001/publication.json",
                     dict(passed=True, accepted_heads=receipt["accepted_heads"],
                          recovery_sha256=experiment.sha(root / "outputs/allocflow_transfer_recovery_v1/a001/accepted/recovery.json"),
                          jobs_sha256=experiment.sha(jobs_path), worker=owner))
    print("accepted five complete heads; published recovery with seven remaining heads", flush=True)


if __name__ == "__main__":
    main()
