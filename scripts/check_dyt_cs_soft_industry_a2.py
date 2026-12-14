"""Run exact mean-pool bridges on CPU, then retain the full CUDA gates."""
from pathlib import Path

import check_dyt_cs_soft_industry as original


ATTEMPT = "dyt_cs_soft_industry_preflight_a2"
AMENDMENT = original.w.ROOT / "docs/research_20261203_soft_industry_preflight_a2.md"


def main():
    original.CODE = original.CODE.replace(".cuda().eval()", ".cpu().eval()")
    original.CODE = original.CODE.replace("device='cuda'", "device='cpu'")
    original.main()
    note = original.w.q.read(original.w.OUT / "preflight.json")
    note.update(
        attempt=ATTEMPT,
        bridge_device="cpu",
        cuda_gate="full-universe forward/backward/update retained",
        parent_checks_sha256=original.w.q.sha(Path(original.__file__)),
        checks_sha256=original.w.q.sha(Path(__file__)),
        amendment_sha256=original.w.q.sha(AMENDMENT),
    )
    original.w.q.write(original.w.OUT / "preflight.json", note)


if __name__ == "__main__":
    main()
