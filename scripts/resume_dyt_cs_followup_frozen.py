"""Resume the already-prepared DyT/CS follow-up without rebuilding frozen source."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_dyt_cs_followup as worker


if __name__ == '__main__':
    worker.bind()
    try:
        manifest = worker.q.read(worker.OUT/'input_manifest.json')
        worker.q.verify(manifest)
        worker.run(manifest)
    except Exception as error:
        worker.q.state('failed', error=repr(error))
        raise
