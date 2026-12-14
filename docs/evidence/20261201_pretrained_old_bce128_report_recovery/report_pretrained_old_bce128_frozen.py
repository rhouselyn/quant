"""Finish the registered audit with the same frozen source used by recovery04."""
from pathlib import Path
import shutil

import resume_pretrained_old_bce128_frozen as pinned
import report_pretrained_old_bce128 as report


def main():
    job = report.batch
    job.torch.set_num_threads(4)
    with job.threadpool_limits(limits=4):
        pinned.verify_frozen_inputs()
        for name, digest in job.read(job.OUT / 'report_manifest.json')['files'].items():
            assert job.sha(name) == digest, name
        recovery = job.OUT / 'recovery_05_report'
        recovery.mkdir(exist_ok=True)
        for name in ('report_failed.json', 'report.err.log', 'report.log'):
            source = job.OUT / name
            if source.exists():
                target = recovery / name
                if target.exists():
                    assert job.sha(source) == job.sha(target)
                else:
                    shutil.copy2(source, target)
        identity = dict(reason='Report waiter exited before recovery04; finish without retraining',
            input_manifest=job.sha(job.OUT / 'input_manifest.json'),
            files={str(p.resolve()): job.sha(p) for p in (Path(__file__), Path(pinned.__file__), Path(report.__file__))},
            remap=dict(original=str(pinned.CURRENT_FINANCIAL), frozen=str(pinned.FROZEN_FINANCIAL),
                       expected_sha256=job.sha(pinned.FROZEN_FINANCIAL)))
        job.immutable(job.OUT / 'report_frozen_recovery_manifest.json', identity)
        job.verify_inputs = pinned.verify_frozen_inputs
        report.main(False)
        print('Frozen-source audit and publication complete', flush=True)


if __name__ == '__main__':
    main()
