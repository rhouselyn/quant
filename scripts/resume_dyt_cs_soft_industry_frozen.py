"""Resume the prepared soft-industry batch from its immutable manifest."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_dyt_cs_soft_industry as worker


if __name__ == '__main__':
    worker.bind()
    try:
        manifest = worker.q.read(worker.OUT/'input_manifest.json')
        worker.q.verify(manifest)
        worker.run(manifest)
    except worker.DependencyBlocked as error:
        worker.q.state('blocked', reason=str(error))
        raise SystemExit(2)
    except Exception as error:
        worker.q.state('failed', error=repr(error))
        raise
