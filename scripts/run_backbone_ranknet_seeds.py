"""Train four replicas of the frozen cross-boundary RankNet experiment."""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

import run_backbone_complementarity as parent
from complementary_books_data import cfg_for, read, sha256, write
from prepare_rolling_anchor_seed_vectors import OUT as ANCHOR, run_path
from quant_mvp.training_state import require_committed_epochs


SEEDS = (43, 44, 45, 46)
ARMS = ("B0", "RANK")
PARENT = parent.OUT
OUT = PARENT.with_name("backbone_ranknet_seeds_v1")
PROTOCOL = parent.ROOT / "docs/research_20261119_ranknet_seeds_protocol.md"
TRAINING = PARENT / "training_portfolios.npz"
parent.OUT = OUT


def saved(run):
    return torch.load(run / "training_state.pt", map_location="cpu", weights_only=True)


def check_scores(run, path, phase, lock=None):
    epochs = read(lock)["epochs"] if lock else list(range(1, 9))
    meta = read(path.with_suffix(".json"))
    snapshot = parent.HIST if lock else parent.VAL
    expected = dict(stage=phase, snapshot_id=read(snapshot / "manifest.json")["snapshot_id"],
                    epochs=epochs, checkpoint_sha256={str(e): sha256(run / f"epoch_{e}.pt") for e in epochs},
                    config_sha256=sha256(run / "config.yaml"), preprocessing_sha256=sha256(run / "preprocessing.json"),
                    lock_sha256=sha256(lock) if lock else None, scores_sha256=sha256(path))
    assert all(meta[k] == v for k, v in expected.items()), path


def prepare():
    manifest = read(PARENT / "input_manifest.json")
    for relpath, digest in manifest["source"].items():
        assert sha256(parent.SRC / relpath) == digest, relpath
    expected = yaml.safe_load((PARENT / "base_dev.yaml").read_text(encoding="utf8"))
    rank = yaml.safe_load((PARENT / "RANK.yaml").read_text(encoding="utf8"))
    training = read(TRAINING.with_suffix(".json"))
    assert sha256(TRAINING) == training["sha256"] == rank["portfolio_input_sha256"]
    assert Path(rank["portfolio_input"]) == TRAINING and rank["portfolio_auxiliary"] == "rank"
    assert {k: v for k, v in rank.items() if not k.startswith("portfolio_")} == expected
    assert all(not expected.get(k) for k in ("market_history", "random_pair_weight", "daily_path",
                                           "daily_weekly_blocks", "portfolio_auxiliary"))
    source_dir = Path("src/quant_mvp")
    plain = {p.name: h for name, h in manifest["source"].items()
             if (p := Path(name)).parent == source_dir and p.name != "portfolio_auxiliary.py"}
    plain["hierarchy_engine.py"] = manifest["inputs"][str(parent.ROOT / source_dir / "hierarchy_engine.py")]
    reference = saved(PARENT / "runs/research_B0_F0_s42_a1")["identity"]
    legacy = parent.ROOT / "outputs/kit_transfer_seed_v1/source/cae99164efd062cb/src/quant_mvp"
    known_inactive = {"dataset_store.py", "hierarchy_engine.py", "financial_return.py", "model.py"}
    inputs = [PROTOCOL, Path(__file__), Path(__file__).with_name("report_backbone_ranknet_seeds.py"),
              PARENT / "input_manifest.json", PARENT / "base_dev.yaml", PARENT / "RANK.yaml", TRAINING,
              TRAINING.with_suffix(".json"), parent.OLD, parent.TAPE, parent.TAPE.with_name("eligibility.parquet"),
              *[p / "manifest.json" for p in (parent.TRAIN, parent.VAL, parent.HIST)]]
    for path in inputs:
        if str(path) in manifest["inputs"]:
            assert sha256(path) == manifest["inputs"][str(path)], path
    audit = {}
    for seed in SEEDS:
        run = run_path(seed, "B0", 2018)
        cfg = cfg_for(run)
        assert cfg == dict(expected, seed=seed, source_sha256=cfg["source_sha256"]), run
        require_committed_epochs(run, range(1, 9))
        ident = saved(run)["identity"]
        for k in ("data", "auxiliary", "runtime"):
            assert ident[k] == reference[k], (seed, k)
        assert plain.keys() == ident["source"].keys()
        differences = {p for p in plain if plain[p] != ident["source"][p]}
        assert differences == (known_inactive if seed <= 44 else set()), (seed, differences)
        for file in differences:
            assert ident["source"][file] == sha256(legacy / file)
        old = ANCHOR / f"seed{seed}/B0"
        val, hist = (old / f"direct_scores/{stage}.parquet" for stage in ("validation", "test"))
        lock = old / "direct_selection/lock.json"
        check_scores(run, val, "validation")
        check_scores(run, hist, "test", lock)
        inputs += [run / "training_state.pt", val.with_suffix(".json"), hist.with_suffix(".json"), lock]
        audit[str(seed)] = dict(run=str(run), source_difference=sorted(differences),
                                reuse_validation=str(val), reuse_history=str(hist), reuse_lock=str(lock))
        parent.frozen_file(OUT / f"seed{seed}/RANK.yaml", yaml.safe_dump(dict(rank, seed=seed)).encode("utf8"))
    parent.frozen_file(OUT / "base_dev.yaml", (PARENT / "base_dev.yaml").read_bytes())
    return dict(inputs={str(p): sha256(p) for p in inputs}, baseline_reuse=audit,
                frozen_source=str(parent.SRC), training=training)


def validate(run, val, selection):
    lock = selection / "lock.json"
    if not lock.is_file():
        parent.command("evaluate_dataset_three_year.py", "select", "--run", run, "--scores", val,
                       "--snapshot", parent.VAL, "--out", selection, "--tape", parent.TAPE,
                       "--eligibility", parent.TAPE.with_name("eligibility.parquet"))
    meta = read(lock)
    assert (meta["validation_weeks"], meta["budget"], meta["seed"], meta["cost_bps"], meta["borrow_annual"]) == (
        153, 8, cfg_for(run)["seed"], 10, .0835)
    assert meta["validation_scores_sha256"] == sha256(val)
    assert meta["config_sha256"] == sha256(run / "config.yaml")
    assert meta["tape_sha256"] == sha256(parent.TAPE)
    return lock


def run_pairs(audit):
    specs = []
    for seed in SEEDS:
        base = OUT / f"seed{seed}"
        reused = audit[str(seed)]
        run, val, hist, old_lock = (Path(reused[k]) for k in ("run", "reuse_validation", "reuse_history", "reuse_lock"))
        parent.state("locking_validation", seed=seed, arm="B0")
        lock = validate(run, val, base / "selection/B0")
        assert read(lock) == read(old_lock), (lock, old_lock)
        specs.append(dict(seed=seed, arm="B0", run=str(run), validation=str(val), history=str(hist),
                          lock=str(lock), history_lock=str(old_lock)))

        run = base / "runs" / f"research_RANK_F0_s{seed}_a1"
        cfg_path = base / "RANK.yaml"
        parent.state("training", seed=seed, arm="RANK", run=str(run))
        resume = (run / "training_state.pt").is_file()
        finished = resume and saved(run)["completed_epochs"] == 8 and (run / "resources.json").is_file()
        if not finished:
            parent.command("run_weekly_architecture.py", "train", "--root", OUT,
                           "--dev-data", parent.TRAIN, "--cfg", cfg_path, "--run", run, "--device", "cuda",
                           *(["--resume"] if resume else []))
        require_committed_epochs(run, range(1, 9))
        assert cfg_for(run) == yaml.safe_load(cfg_path.read_text(encoding="utf8"))
        calibration = read(run / "portfolio_gradient_scale.json")
        np.testing.assert_allclose(calibration["scale"] * calibration["auxiliary_norm"],
                                   .25 * calibration["baseline_norm"], rtol=1e-6, atol=0)
        val, hist = (base / f"scores/RANK/{stage}.parquet" for stage in ("validation", "test"))
        parent.state("locking_validation", seed=seed, arm="RANK")
        if not val.is_file():
            parent.command("score_dataset_standard.py", "validation", "--run", run, "--snapshot", parent.VAL,
                           "--out", val, "--device", "cuda")
        check_scores(run, val, "validation")
        lock = validate(run, val, base / "selection/RANK")
        specs.append(dict(seed=seed, arm="RANK", run=str(run), validation=str(val), history=str(hist),
                          lock=str(lock), history_lock=str(lock), calibration=calibration))
    assert len(specs) == 8
    write(OUT / "validation_locks.json", {f"{s['seed']}/{s['arm']}": sha256(Path(s["lock"])) for s in specs})
    for spec in specs:
        run, hist, lock = (Path(spec[k]) for k in ("run", "history", "history_lock"))
        if not hist.is_file():
            parent.state("scoring_history", seed=spec["seed"], arm=spec["arm"])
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
        frozen = prepare()
        if args.check:
            print("B0 audit passed", frozen["baseline_reuse"], flush=True)
            return
        parent.frozen_file(OUT / "input_manifest.json", parent.json.dumps(frozen, indent=2).encode("utf8"))
        with parent.gpu():
            specs = run_pairs(frozen["baseline_reuse"])
        parent.state("reporting")
        from report_backbone_ranknet_seeds import publish
        publish(specs, frozen["training"])
        parent.state("complete")
    except Exception as exc:
        if not args.check:
            parent.state("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
