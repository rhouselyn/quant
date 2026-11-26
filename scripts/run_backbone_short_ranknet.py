"""Queue four short-side RankNet backbone fits and replay with the B0 long leg."""
import argparse
from pathlib import Path
import runpy

import numpy as np
import torch
import yaml

import run_backbone_complementarity as parent
from complementary_books_data import cfg_for, read, sha256, write
from run_backbone_ranknet_seeds import SEEDS, check_scores, saved, validate
from quant_mvp.training_state import require_committed_epochs


ROOT = parent.ROOT
BASE = ROOT / "outputs/backbone_complementarity_v1"
PAIRS = ROOT / "outputs/backbone_ranknet_seeds_v1"
MIX = ROOT / "outputs/backbone_ranknet_legs_v1"
OUT = ROOT / "outputs/backbone_short_ranknet_v1"
SRC = OUT / "source"
PROTOCOL = ROOT / "docs/research_20261119_short_ranknet_protocol.md"
ARM = "SHORT_ONLY"
parent.OUT, parent.SRC = OUT, SRC


def short_source(content):
    code = content.decode("utf8")
    edits = (
        ("def boundary_ranknet(score, available, eligible, returns, divisor):",
         "def boundary_ranknet(score, available, eligible, returns, divisor, short_only=False):"),
        ("for signal, utility, (ids, inside, outside), k in zip(",
         "for side, (signal, utility, (ids, inside, outside), k) in enumerate(zip("),
        ("hard_books(score.detach(), available, eligible), (LONG, SHORT)):",
         "hard_books(score.detach(), available, eligible), (LONG, SHORT))):\n"
         "        if short_only and side == 0:\n"
         "            continue"),
        ("return sum(objectives)/2", "return sum(objectives)/len(objectives)"),
        ('if self.kind == "rank":', 'if self.kind in ("rank", "rank_short"):'),
        ("boundary_ranknet(z, mask, eligible, returns, len(ts))",
         'boundary_ranknet(z, mask, eligible, returns, len(ts), short_only=self.kind == "rank_short")'),
    )
    for old, new in edits:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    return code.encode("utf8")


def check_loss(path):
    loss = runpy.run_path(str(path))["boundary_ranknet"]
    score = torch.linspace(-1, 1, 35, dtype=torch.float64)[None].requires_grad_()
    available = torch.ones_like(score, dtype=torch.bool)
    returns = -score.detach() * .05
    chosen, rest = score[:, :10], score[:, 10:15]
    w = (returns[:, :10, None] - returns[:, None, 10:15]).abs()
    expected = (w * torch.nn.functional.softplus(rest[:, None, :] - chosen[:, :, None])).sum() / w.sum()
    actual = loss(score, available, available, returns, 1, short_only=True)
    torch.testing.assert_close(actual, expected)
    gradient = torch.autograd.grad(actual, score)[0][0]
    assert (gradient[:10] < 0).all() and (gradient[10:15] > 0).all()
    assert torch.count_nonzero(gradient[15:]) == 0


def prepare():
    original = read(BASE / "input_manifest.json")
    source = {}
    for name, digest in original["source"].items():
        path = BASE / "source" / name
        assert sha256(path) == digest, path
        content = path.read_bytes()
        if path.name == "portfolio_auxiliary.py":
            content = short_source(content)
            aux = SRC / name
        parent.frozen_file(SRC / name, content)
        source[name] = sha256(SRC / name)
    check_loss(aux)

    training = BASE / "training_portfolios.npz"
    rank_cfg = yaml.safe_load((BASE / "RANK.yaml").read_text(encoding="utf8"))
    assert rank_cfg["portfolio_auxiliary"] == "rank" and Path(rank_cfg["portfolio_input"]) == training
    assert rank_cfg["portfolio_input_sha256"] == sha256(training) == read(training.with_suffix(".json"))["sha256"]
    parent.frozen_file(OUT / "base_dev.yaml", (BASE / "base_dev.yaml").read_bytes())
    for seed in SEEDS:
        cfg = dict(rank_cfg, seed=seed, portfolio_auxiliary="rank_short")
        parent.frozen_file(OUT / f"seed{seed}/short.yaml", yaml.safe_dump(cfg).encode("utf8"))

    previous = read(PAIRS / "complete.json")["input_hashes"]
    mix = read(MIX / "complete.json")["files"]
    frozen = read(PAIRS / "input_manifest.json")["inputs"]
    traces = [PAIRS / "complete.json", MIX / "complete.json", BASE / "input_manifest.json", BASE / "RANK.yaml"]
    for root, manifest, names in ((PAIRS, previous, ("specs.json", "validation_locks.json", "input_manifest.json")),
                                  (MIX, mix, ("weekly.parquet", "input_manifest.json"))):
        for name in names:
            path = root / name
            assert sha256(path) == manifest[name], path
            traces.append(path)
    data = [training, training.with_suffix(".json"), parent.OLD, parent.TAPE,
            parent.TAPE.with_name("eligibility.parquet"), *[d / "manifest.json" for d in (parent.TRAIN, parent.VAL, parent.HIST)]]
    for path in data:
        assert sha256(path) == frozen[str(path)], path
    controls = read(PAIRS / "specs.json")
    prior_locks = read(PAIRS / "validation_locks.json")
    assert {(s["seed"], s["arm"]) for s in controls} == {(s, a) for s in SEEDS for a in ("B0", "RANK")}
    for spec in controls:
        run, lock, score, score_lock = (Path(spec[k]) for k in ("run", "lock", "history", "history_lock"))
        assert sha256(lock) == prior_locks[f'{spec["seed"]}/{spec["arm"]}']
        assert read(lock) == read(score_lock)
        check_scores(run, score, "test", score_lock)
        traces += [lock, score_lock, score, score.with_suffix(".json")]
    helpers = ("complementary_books_data.py", "complementary_books_report.py", "eval_weekly_architecture.py",
               "evaluate_dataset_three_year.py", "run_backbone_complementarity.py", "eval_dataset_experiments.py", "r1111_common.py")
    for name in helpers:
        path = ROOT / "scripts" / name
        assert sha256(path) == original["inputs"][str(path)]
        traces.append(path)
    scripts = [Path(__file__), Path(__file__).with_name("report_backbone_short_ranknet.py"),
               ROOT / "scripts/run_backbone_ranknet_seeds.py"]
    manifest = dict(source=source, inputs={str(p): sha256(p) for p in [PROTOCOL, *scripts, *traces, *data]})
    parent.frozen_file(OUT / "input_manifest.json", parent.json.dumps(manifest, indent=2).encode("utf8"))
    return controls, manifest


def fit_and_score(manifest):
    specs = []
    for seed in SEEDS:
        stage = OUT / f"seed{seed}"
        run = stage / "runs" / f"research_SHORT_RANK_F0_s{seed}_a1"
        cfg = stage / "short.yaml"
        parent.state("training", seed=seed, run=str(run))
        resume = (run / "training_state.pt").is_file()
        if not (resume and saved(run)["completed_epochs"] == 8 and (run / "resources.json").is_file()):
            parent.command("run_weekly_architecture.py", "train", "--root", OUT, "--dev-data", parent.TRAIN,
                           "--cfg", cfg, "--run", run, "--device", "cuda", *(["--resume"] if resume else []))
        require_committed_epochs(run, range(1, 9))
        assert cfg_for(run) == yaml.safe_load(cfg.read_text(encoding="utf8"))
        ident = saved(run)["identity"]
        rank_parent = BASE / "runs/research_RANK_F0_s42_a1"
        original = saved(rank_parent)["identity"]
        for k in ("data", "runtime", "auxiliary"):
            assert ident[k] == original[k], k
        src = Path("src/quant_mvp")
        assert ident["source"] == {p.name: h for n, h in manifest["source"].items() if (p := Path(n)).parent == src}
        gradient = read(run / "portfolio_gradient_scale.json")
        np.testing.assert_allclose(gradient["scale"] * gradient["auxiliary_norm"] / gradient["baseline_norm"], .25, rtol=1e-6)
        val, hist = (stage / f"scores/{phase}.parquet" for phase in ("validation", "test"))
        parent.state("locking_validation", seed=seed)
        if not val.is_file():
            parent.command("score_dataset_standard.py", "validation", "--run", run, "--snapshot", parent.VAL,
                           "--out", val, "--device", "cuda")
        check_scores(run, val, "validation")
        lock = validate(run, val, stage / "selection")
        specs.append(dict(seed=seed, arm=ARM, run=str(run), lock=str(lock), history=str(hist), gradient=gradient))
    assert len(specs) == 4
    write(OUT / "validation_locks.json", {str(s["seed"]): sha256(Path(s["lock"])) for s in specs})
    for spec in specs:
        seed = spec["seed"]
        run, hist, lock = (Path(spec[k]) for k in ("run", "history", "lock"))
        if not hist.is_file():
            parent.state("scoring_history", seed=seed)
            parent.command("score_dataset_standard.py", "test", "--run", run, "--snapshot", parent.HIST,
                           "--out", hist, "--lock", lock, "--device", "cuda")
        check_scores(run, hist, "test", lock)
    write(OUT / "specs.json", specs)
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check:
        parent.state("preparing")
    try:
        controls, manifest = prepare()
        if args.check:
            print("Short-side loss, data and historical controls verified.", flush=True)
            return
        with parent.gpu():
            specs = fit_and_score(manifest)
        parent.state("reporting")
        for path, expected in manifest["inputs"].items():
            assert sha256(Path(path)) == expected, path
        from report_backbone_short_ranknet import publish
        publish(OUT, controls, specs)
        parent.state("complete")
    except Exception as exc:
        if not args.check:
            parent.state("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
