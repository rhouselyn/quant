"""Resume soft-industry v1 through the separately frozen deterministic preflight a2."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_dyt_cs_soft_industry as worker


ATTEMPT = "dyt_cs_soft_industry_preflight_a2"
ATTEMPT_DIR = worker.OUT / "recovery_a2"
AMENDMENT = ROOT / "docs/research_20261203_soft_industry_preflight_a2.md"
CHECK = ROOT / "scripts/check_dyt_cs_soft_industry_a2.py"
PARENT_CHECK = ROOT / "scripts/check_dyt_cs_soft_industry.py"


def expected_manifest():
    files = [worker.OUT / "input_manifest.json", Path(__file__), CHECK, AMENDMENT]
    return {
        "attempt": ATTEMPT,
        "parent_attempt": worker.OUT.name,
        "files": {str(path): worker.q.sha(path) for path in files},
        "change": "exact mean-pool bridge CPU only; full-universe CUDA gate unchanged",
    }


def prepare():
    worker.bind()
    parent = worker.q.read(worker.OUT / "input_manifest.json")
    worker.q.verify(parent)
    manifest = expected_manifest()
    worker.q.immutable(ATTEMPT_DIR / "input_manifest.json", manifest)
    return manifest


def run():
    amendment = prepare()
    worker.q.verify(amendment)
    parent = worker.q.read(worker.OUT / "input_manifest.json")
    original_run = worker.subprocess.run

    def redirected_run(argv, *args, **kwargs):
        command = list(argv)
        command = [CHECK if Path(str(value)) == PARENT_CHECK else value for value in command]
        return original_run(command, *args, **kwargs)

    worker.subprocess.run = redirected_run
    try:
        worker.run(parent)
        worker.q.verify(amendment)
    finally:
        worker.subprocess.run = original_run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    worker.bind()
    try:
        if args.prepare:
            prepare()
            print(f"prepared {ATTEMPT}")
        else:
            run()
    except Exception as error:
        worker.q.state("failed", attempt=ATTEMPT, error=repr(error))
        raise
