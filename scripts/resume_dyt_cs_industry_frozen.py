"""Resume the already-prepared industry-residual batch from its frozen manifest."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_dyt_cs_industry as worker


if __name__ == '__main__':
    worker.bind()
    try:
        manifest = worker.q.read(worker.OUT/'input_manifest.json')
        worker.q.verify(manifest)
        if sys.argv[1:] == ['verify']:
            print('industry manifest verified')
        else:
            worker.run(manifest)
    except Exception as error:
        worker.q.state('failed', error=repr(error))
        raise
