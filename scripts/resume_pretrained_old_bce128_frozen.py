"""Resume the frozen old-BCE batch while mutable financial_return research continues."""
import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/pretrained_old_bce128_v1'
FROZEN_SRC = OUT/'source/src'
CURRENT_FINANCIAL = (ROOT/'src/quant_mvp/financial_return.py').resolve()
FROZEN_FINANCIAL = (FROZEN_SRC/'quant_mvp/financial_return.py').resolve()

# Pin the already-manifested quant_mvp package before importing the mutable
# root runner.  The root runner itself and every other input remain verified
# against the existing immutable manifest.
sys.path.insert(0, str(FROZEN_SRC))
import quant_mvp.financial_return as frozen_financial
sys.path.insert(0, str(ROOT/'scripts'))
import run_pretrained_old_bce128 as job


def verify_frozen_inputs():
    assert Path(frozen_financial.__file__).resolve() == FROZEN_FINANCIAL
    for name, digest in job.read(OUT/'input_manifest.json')['files'].items():
        path = Path(name).resolve()
        checked = FROZEN_FINANCIAL if path == CURRENT_FINANCIAL else path
        assert job.sha(checked) == digest, f'Frozen input changed: {path} -> {checked}'


def resume():
    job.torch.set_num_threads(4)
    job.previous.state = job.state
    job.previous.OUT = job.OUT
    identity = job.sha(OUT/'input_manifest.json')
    with job.previous.exclusive(OUT/'supervisor.lock'):
        verify_frozen_inputs()
        job.audit_task()
        job.train(('old', 'old_adapter'), 'cpu')
        job.build_windows(identity)
        with job.previous.exclusive(ROOT/'outputs/dataset_v2/gpu.lock', wait=True):
            verify_frozen_inputs()
            job.previous.OUT = job.PRIOR
            for family in ('kronos', 'chronos'):
                job.extract(family, identity)
            job.train(('kronos', 'chronos'), 'cuda')
        verify_frozen_inputs()
        job.lock_and_predict()
        rows = job.report()
        verify_frozen_inputs()
        files = [OUT/name for name in ('task_audit.json', 'windows.json', 'validation_lock.json',
                 'training_loss.csv', 'signals.csv', 'member_logits.csv', 'quality.csv',
                 'weekly.parquet', 'metrics.csv', 'yearly.csv', 'paired.csv', 'cuts.csv')]
        job.write(OUT/'complete.json', dict(status='complete', heads=24, updates=2400,
            weekly_rows=rows, input_manifest=identity,
            files={str(path): job.sha(path) for path in files}))
        job.state('complete', heads=24, updates=2400, weekly_rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'verify'))
    args = parser.parse_args()
    try:
        with job.threadpool_limits(limits=4):
            if args.command == 'verify':
                verify_frozen_inputs()
                print('Frozen old-BCE inputs verified')
            else:
                resume()
    except Exception:
        job.state('failed', traceback=traceback.format_exc())
        raise

