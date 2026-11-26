"""Add short RankNet to Muon P6 with the existing linear heads held fixed."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
import yaml

import run_p4_p6_short_ranknet as short
import run_pseries_linear_seeds as p
import run_p6_linear_native_bce as native


q = short.q
ROOT = q.ROOT
OUT = ROOT / "outputs/p6_linear_short_ranknet_v1"
SRC = OUT / "source"
FAMILY = "P6_MUON_SQRELU"
SEEDS = (42, 43, 44, 45, 46)
PROTOCOL = ROOT / "docs/research_20261123_p6_linear_short_ranknet_protocol.md"
PARENT = ROOT / "outputs/p6_muon_linear_seeds_v1"
DEPENDENCIES = ("bce_local_updates_v1", "p6_linear_native_bce_v1")


def bind():
    q.OUT, q.SRC = OUT, SRC
    short.OUT, short.SRC = OUT, SRC


def parents():
    rows = q.read(PARENT / "specs.json")
    assert {s["seed"] for s in rows} == set(SEEDS) and all(s["arm"] == FAMILY for s in rows)
    return [dict(s, family=FAMILY) for s in sorted(rows, key=lambda s: s["seed"])]


def prepare():
    bind()
    OUT.mkdir(parents=True, exist_ok=True)
    source = short.freeze_source()
    short.cpu_check()
    aux = ROOT / "outputs/backbone_complementarity_v1/training_portfolios.npz"
    assert q.sha(aux) == q.read(aux.with_suffix(".json"))["sha256"]
    files = [PROTOCOL, Path(__file__), ROOT / "scripts/report_p6_linear_short_ranknet.py",
             PARENT / "specs.json", PARENT / "report/complete.json",
             ROOT / "outputs/p6_linear_frozen_bce_v1/weekly.parquet",
             ROOT / "outputs/bce_final_audit_v1/complete_calendar_signals.csv",
             aux, aux.with_suffix(".json"), q.TAPE, q.TAPE.with_name("eligibility.parquet")]
    specs = parents()
    for spec in specs:
        for phase in ("validation", "test"):
            q.verify_scores(spec, phase)
        native.load_linear(spec["seed"])
        run = Path(spec["run"])
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf8"))
        assert cfg["optimizer"] == "muon" and cfg["temporal_ffn_activation"] == "squared_relu"
        assert cfg["epochs"] == 8 and cfg["within_group_pair_weight"] == .1
        folder = OUT / FAMILY / f"seed{spec['seed']}"
        folder.mkdir(parents=True, exist_ok=True)
        candidate = dict(cfg, portfolio_auxiliary="rank_short", portfolio_input=str(aux),
                         portfolio_input_sha256=q.sha(aux))
        text = yaml.safe_dump(candidate)
        for name, content in (("short.yaml", text), ("base_dev.yaml", yaml.safe_dump(cfg))):
            path = folder / name
            if path.exists():
                assert path.read_text(encoding="utf8") == content
            else:
                path.write_text(content, encoding="utf8")
            files.append(path)
        files += [Path(spec[k]) for k in ("lock", "validation_scores", "test_scores")]
        files += [Path(spec[k]).with_suffix(".json") for k in ("validation_scores", "test_scores")]
        files += [run / name for name in ("config.yaml", "preprocessing.json", "training_state.pt")]
        files += [run / f"epoch_{e}.pt" for e in range(1, 9)]
        head = PARENT / FAMILY / f"seed{spec['seed']}"
        files += [head / name for name in ("heads.pt", "validation_lock.json",
                                           "long_training_state.pt", "short_training_state.pt")]
    for directory in (q.TRAIN, q.STANDARD / "validation", q.STANDARD / "history"):
        files += [directory / "manifest.json"]
        for name, digest in q.read(directory / "manifest.json")["files"].items():
            assert q.sha(directory / name) == digest
            files.append(directory / name)
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name and Path(name).is_file() and Path(name).suffix == ".py" and Path(name).resolve().is_relative_to(ROOT):
            files.append(Path(name).resolve())
    result = dict(files={str(f): q.sha(f) for f in sorted(set(files))}, source=source,
                  seeds=list(SEEDS), dependencies=list(DEPENDENCIES), fits=5, epochs=8,
                  linear="frozen original OOF heads", bce="same old fixed_5")
    q.immutable(OUT / "input_manifest.json", result)
    return result


def run(manifest):
    bind()
    with q.exclusive(OUT / "supervisor.lock"):
        for name in DEPENDENCIES:
            directory = ROOT / "outputs" / name
            while True:
                note = q.read(directory / "state.json")
                if note["status"] == "complete":
                    assert (directory / "complete.json").is_file()
                    break
                if name == "p6_linear_native_bce_v1" and note["status"] == "failed":
                    # This predecessor only orders GPU use; this batch uses the old frozen BCE.
                    q.state("predecessor_ended_failed", dependency=name, predecessor=note)
                    break
                if note["status"] in ("failed", "halted", "dependency_failed", "complete_with_failures"):
                    raise RuntimeError(f"Predecessor {name}: {note}")
                q.state("waiting_dependency", dependency=name, predecessor=note)
                time.sleep(30)
        q.verify(manifest)
        base, new = parents(), []
        with q.exclusive(q.DATA / "gpu.lock", wait=True):
            for spec in base:
                q.verify(manifest)
                seed = spec["seed"]
                stage = OUT / FAMILY / f"seed{seed}"
                arm = FAMILY + "_SHORT_RANK"
                run = stage / "runs" / f"research_{arm}_F0_s{seed}_a1"
                cfg = stage / "short.yaml"
                old_cfg = yaml.safe_load((Path(spec["run"]) / "config.yaml").read_text(encoding="utf8"))
                new_cfg = yaml.safe_load(cfg.read_text(encoding="utf8"))
                assert {k: v for k, v in new_cfg.items() if not k.startswith("portfolio_")} == old_cfg
                resume = (run / "training_state.pt").exists()
                q.state("training", seed=seed, run=str(run))
                if not (resume and (run / "resources.json").exists()):
                    q.command("run_weekly_architecture.py", "train", "--root", stage, "--dev-data", q.TRAIN,
                              "--cfg", cfg, "--run", run, "--device", "cuda", *(["--resume"] if resume else []))
                saved = torch.load(run / "training_state.pt", map_location="cpu", weights_only=True)
                old = torch.load(Path(spec["run"]) / "training_state.pt", map_location="cpu", weights_only=True)
                assert saved["completed_epochs"] == 8 and json.loads(saved["config_json"]) == new_cfg
                assert all(saved["identity"][k] == old["identity"][k] for k in ("data", "auxiliary", "runtime"))
                assert saved["identity"]["source"] == {f.name: q.sha(f) for f in (SRC / "src/quant_mvp").glob("*.py")}
                cal = q.read(run / "portfolio_gradient_scale.json")
                assert abs(cal["scale"] * cal["auxiliary_norm"] / cal["baseline_norm"] - .25) < 1e-8
                validation, history, lock = stage / "validation.parquet", stage / "test.parquet", stage / "selection/lock.json"
                q.state("locking_validation", seed=seed)
                if not validation.exists():
                    q.command("score_dataset_standard.py", "validation", "--run", run, "--snapshot",
                              q.STANDARD / "validation", "--out", validation, "--device", "cuda")
                if not lock.exists():
                    q.command("evaluate_dataset_three_year.py", "select", "--run", run, "--scores", validation,
                              "--snapshot", q.STANDARD / "validation", "--out", lock.parent,
                              "--tape", q.TAPE, "--eligibility", q.TAPE.with_name("eligibility.parquet"))
                item = dict(family=FAMILY, seed=seed, arm=arm, run=str(run), lock=str(lock),
                            validation_scores=str(validation), test_scores=str(history))
                q.verify_scores(item, "validation")
                new.append(item)
            q.immutable(OUT / "validation_locks.json",
                        {f"{s['seed']}/{s['arm']}": q.sha(s["lock"]) for s in base + new})
            for spec in new:
                q.state("scoring_history", seed=spec["seed"])
                if not Path(spec["test_scores"]).exists():
                    q.command("score_dataset_standard.py", "test", "--run", spec["run"], "--snapshot",
                              q.STANDARD / "history", "--lock", spec["lock"], "--out", spec["test_scores"], "--device", "cuda")
                q.verify_scores(spec, "test")
        q.immutable(OUT / "specs.json", base + new)
        q.state("reporting")
        from report_p6_linear_short_ranknet import publish
        publish(base, new)
        q.verify(manifest)
        q.state("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    try:
        manifest = prepare()
        if args.run:
            run(manifest)
    except Exception as error:
        if args.run:
            q.state("failed", error=repr(error))
        raise
