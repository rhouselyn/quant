"""Prepare, preflight, train, and report the industry-cluster fixed-route MoE trial."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
OUT = ROOT / "outputs/industry_cluster_moe_v1"
SOURCE = OUT / "frozen_source"
PROTOCOL = ROOT / "docs/research_20261202_industry_cluster_moe_protocol.md"
TRAIN = ROOT / "outputs/dataset_v2/snapshots/BQ_F0_r2"
STANDARD = ROOT / "outputs/dataset_v2/standard_v1/snapshots"
TAPE = ROOT / "outputs/dataset_v2/replay_inputs_full/raw_open.parquet"
ELIGIBILITY = TAPE.with_name("eligibility.parquet")
OOF = ROOT / "outputs/p6_muon_linear_seeds_v1/P6_MUON_SQRELU/seed42/oof_source.parquet"
PARENT_RUN = ROOT / "outputs/p6_muon_seeds_v1/seed42/runs/research_P6_MUON_SQRELU_F0_s42_a1"
PARENT_VALIDATION = ROOT / "outputs/p6_muon_seeds_v1/seed42/scores/P6_MUON_SQRELU/validation.parquet"
PARENT_TEST = ROOT / "outputs/p6_muon_seeds_v1/seed42/scores/P6_MUON_SQRELU/test.parquet"
PARENT_LOCK = ROOT / "outputs/p6_muon_seeds_v1/seed42/selections/P6_MUON_SQRELU/lock.json"
PYTHON = ROOT / "outputs/pretrained_longshort_v1/venv/Scripts/python.exe"
ATTENTION_REPORT_JOB = "attention_sink_a003_report"
ARMS = ("IC2_FFN4_L4", "IC2_FFN64_L4", "IC2_FFN384_L4")
WIDTHS = dict(zip(ARMS, (4, 64, 384)))
FEATURES = ("ret1 ret2 ret5 ret10 ret20 ret60 oc hl close_pos vol5 vol20 vol60 "
            "mom5 mom20 mom60 vlog vchg volume_z5 volume_z20 volume_z60 range5 "
            "range20 range60 amount_z20 d_on d_in dfront d_onn d_back d_mon score_long").split()


def load_base():
    scripts = str(SOURCE / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    base = importlib.import_module("run_grouped_ffn_single_seed")
    base.OUT = OUT
    base.SOURCE = SOURCE
    base.PROTOCOL = PROTOCOL
    base.ARMS = ARMS
    return base


def canonical_labels(labels: np.ndarray) -> np.ndarray:
    members = {int(label): tuple(np.where(labels == label)[0].tolist()) for label in set(labels)}
    order = {old: new for new, old in enumerate(sorted(members, key=lambda key: members[key]))}
    return np.asarray([order[int(label)] for label in labels], dtype=np.int64)


def industry_signatures(frame: pd.DataFrame, universe: pd.DataFrame) -> np.ndarray:
    from sklearn.preprocessing import StandardScaler

    x = StandardScaler().fit_transform(frame[FEATURES])
    row_gradients = -x * frame.target.to_numpy()[:, None]
    stock = (pd.DataFrame(row_gradients, columns=FEATURES)
             .assign(symbol=frame.symbol.to_numpy()).groupby("symbol").mean())
    industry = (stock.join(universe.set_index("symbol")[["industry_id"]])
                .groupby("industry_id").mean().reindex(range(29)))
    if industry.isna().any().any():
        raise ValueError("an industry lacks a complete training-period gradient signature")
    return StandardScaler().fit_transform(industry)


def build_industry_routes() -> dict:
    base = load_base()
    path = OUT / "groups/industry_gradient_ward.json"
    universe_path = TRAIN / "universe.csv"
    input_hashes = {"oof": base.sha(OOF), "universe": base.sha(universe_path)}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("input_sha256") != input_hashes:
            raise ValueError("frozen industry routes have different inputs")
        return payload

    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    universe = pd.read_csv(universe_path)[["symbol", "industry_id", "industry_l1"]]
    frame = pd.read_parquet(OOF, columns=["date", "symbol", "long_r", *FEATURES])
    frame = frame.loc[frame.date.lt(pd.Timestamp("2018-01-01"))].merge(
        universe[["symbol", "industry_id"]], on="symbol", how="inner")
    frame["target"] = frame.long_r - frame.groupby("date").long_r.transform("mean")
    frame = frame.loc[np.isfinite(frame[["target", *FEATURES]]).all(axis=1)].copy()
    full = industry_signatures(frame, universe)
    first = industry_signatures(frame.loc[frame.date.lt(pd.Timestamp("2014-01-01"))], universe)
    second = industry_signatures(frame.loc[frame.date.ge(pd.Timestamp("2014-01-01"))], universe)

    candidates = []
    fitted = {}
    for groups in range(2, 11):
        labels = canonical_labels(AgglomerativeClustering(n_clusters=groups, linkage="ward").fit_predict(full))
        left = canonical_labels(AgglomerativeClustering(n_clusters=groups, linkage="ward").fit_predict(first))
        right = canonical_labels(AgglomerativeClustering(n_clusters=groups, linkage="ward").fit_predict(second))
        counts = np.bincount(labels, minlength=groups)
        item = {
            "k": groups,
            "silhouette": float(silhouette_score(full, labels)),
            "industry_counts": counts.tolist(),
            "min_industries": int(counts.min()),
            "max_industries": int(counts.max()),
            "split_ari": float(adjusted_rand_score(left, right)),
        }
        candidates.append(item)
        fitted[groups] = labels
    allowed = [item for item in candidates if item["min_industries"] >= 3]
    if not allowed:
        raise ValueError("no Ward candidate satisfies the frozen minimum industries per family")
    selected = max(allowed, key=lambda item: (item["silhouette"], -item["k"]))
    labels = fitted[selected["k"]]

    names = universe.drop_duplicates("industry_id").set_index("industry_id").industry_l1
    families = []
    for group in range(selected["k"]):
        ids = np.where(labels == group)[0].tolist()
        families.append({
            "group": group,
            "industry_ids": ids,
            "industry_names": [str(names.loc[industry]) for industry in ids],
            "stocks": int(universe.industry_id.isin(ids).sum()),
        })
    by_industry = dict(enumerate(labels.tolist()))
    route_ids = [int(by_industry[int(industry)]) for industry in universe.industry_id]
    payload = {
        "schema_version": 1,
        "input_sha256": input_hashes,
        "source_rows": int(len(frame)),
        "eligible_stocks": int(frame.symbol.nunique()),
        "features": FEATURES,
        "target": "weekly long_r minus same-date cross-sectional mean",
        "gradient": "stock mean(-standardized_x * target), then equal stock mean within industry",
        "industry_signature_scaling": "coordinate z-score across 29 industries",
        "algorithm": "Ward agglomerative clustering with Euclidean geometry",
        "k_range": [2, 10],
        "minimum_industries_per_family": 3,
        "selection": "maximum full-training silhouette; smaller k breaks exact ties",
        "stability": "2010-2013 versus 2014-2017 ARI, diagnostic only",
        "candidates": candidates,
        "selected": selected,
        "families": families,
        "n_groups": int(selected["k"]),
        "final_counts": np.bincount(route_ids, minlength=selected["k"]).tolist(),
        "symbols_sha256": hashlib.sha256(json.dumps(universe.symbol.tolist()).encode()).hexdigest(),
        "group_ids": route_ids,
    }
    base.write_json(path, payload)
    assignment = universe.copy()
    assignment["industry_family"] = route_ids
    assignment.to_csv(OUT / "groups/industry_gradient_ward_assignments.csv", index=False)
    centroid = pd.DataFrame(full, columns=FEATURES)
    centroid.insert(0, "industry_l1", [str(names.loc[index]) for index in range(29)])
    centroid.insert(0, "industry_id", range(29))
    centroid["industry_family"] = labels
    centroid.to_csv(OUT / "groups/industry_gradient_centroids.csv", index=False)
    return payload


def prepare() -> dict:
    base = load_base()
    if not SOURCE.is_dir() or not PROTOCOL.is_file():
        raise ValueError("freeze source and protocol before preparation")
    parent = yaml.safe_load((PARENT_RUN / "config.yaml").read_text(encoding="utf-8"))
    required = (parent["seed"], parent["epochs"], parent["d_model"], parent["n_layers"],
                parent["attn_ffn_mult"], parent["optimizer"], parent["temporal_ffn_activation"])
    if required != (42, 8, 128, 4, 3, "muon", "squared_relu"):
        raise ValueError(f"unexpected parent configuration: {required}")
    if parent["fit_cutoff"] != "2018-01-01T00:00:00+08:00" or parent["within_group_pair_weight"] != .1:
        raise ValueError("parent training protocol changed")

    routes = build_industry_routes()
    if routes["selected"] != {"k": 2, "silhouette": 0.23433618670533293,
                              "industry_counts": [21, 8], "min_industries": 8,
                              "max_industries": 21, "split_ari": 0.20653533458411508}:
        raise ValueError(f"training-only cluster result changed: {routes['selected']}")
    route_path = OUT / "groups/industry_gradient_ward.json"
    configs = {}
    for arm, neurons in WIDTHS.items():
        grouped = {
            "layer": 3,
            "neurons": neurons,
            "routing": "file",
            "group_ids_path": str(route_path.resolve()),
            "group_ids_sha256": base.sha(route_path),
        }
        config = dict(parent, temporal_grouped_ffn=grouped)
        config_path = OUT / "configs" / f"{arm}.yaml"
        base.immutable_text(config_path, yaml.safe_dump(config, sort_keys=False))
        configs[arm] = config_path
    base.immutable_text(OUT / "base_dev.yaml", yaml.safe_dump(parent, sort_keys=False))
    rule = {
        "seed": 42,
        "arms": list(ARMS),
        "epochs": 8,
        "layer": 3,
        "expert_neurons": WIDTHS,
        "routes": {"algorithm": "ward", "selected_k": 2,
                   "minimum_industries_per_family": 3,
                   "selected_silhouette": routes["selected"]["silhouette"],
                   "split_ari": routes["selected"]["split_ari"]},
        "parent": "P6_MUON_SQRELU seed42",
        "selection": "2018-2020 full153 per-leg 10bp net Sharpe; early tie; best+/-1",
        "evaluation": "2021+ already-read history; L20/S10/LS50; 10bp and 8.35% main",
        "stop": "three single-seed capacity arms; no learned router, multilayer, block expert, or multiseed",
    }
    base.immutable_json(OUT / "rule_lock.json", rule)
    paths = [
        PROTOCOL, ROOT / "scripts/prepare_industry_cluster_moe_source.py", Path(__file__),
        OUT / "frozen_manifest.json", OUT / "rule_lock.json", OUT / "base_dev.yaml",
        route_path, OUT / "groups/industry_gradient_ward_assignments.csv",
        OUT / "groups/industry_gradient_centroids.csv", OOF, TAPE, ELIGIBILITY,
        *configs.values(), PARENT_VALIDATION, PARENT_VALIDATION.with_suffix(".json"),
        PARENT_TEST, PARENT_TEST.with_suffix(".json"), PARENT_LOCK,
    ]
    paths += list(SOURCE.rglob("*.py"))
    paths += [PARENT_RUN / name for name in ("config.yaml", "preprocessing.json", "training_state.pt",
                                               "train_verification.json", "training_protocol.json")]
    paths += [PARENT_RUN / f"epoch_{epoch}.pt" for epoch in range(1, 9)]
    paths += base.snapshot_files(TRAIN)
    paths += base.snapshot_files(STANDARD / "validation")
    paths += base.snapshot_files(STANDARD / "history")
    manifest = {
        "files": {str(path.resolve()): base.sha(path) for path in sorted(set(paths))},
        "source": str(SOURCE.resolve()),
        "parent_run": str(PARENT_RUN.resolve()),
        "arms": {arm: str(path.resolve()) for arm, path in configs.items()},
        "clustering": {"selected": routes["selected"], "families": routes["families"]},
    }
    base.immutable_json(OUT / "input_manifest.json", manifest)
    return manifest


def _partial_and_full_cpu_checks() -> dict:
    base = load_base()
    base.preflight()
    sys.path.insert(0, str(SOURCE / "src"))
    from quant_mvp.financial_return import build_model
    from quant_mvp.grouped_ffn import GroupedNeuronFFN
    from quant_mvp.overnight_variants import SquaredReLU, muon_parameter_names
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(17)
    original = nn.Sequential(nn.Linear(8, 12), SquaredReLU(), nn.Linear(12, 8))
    grouped = GroupedNeuronFFN(original, groups=3, neurons=12)
    x0 = torch.randn(9, 5, 8, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)
    ids = torch.arange(9, dtype=torch.long) % 3
    y0, y1 = original(x0), grouped(x1, ids)
    torch.testing.assert_close(y0, y1, rtol=2e-6, atol=2e-7)
    y0.square().sum().backward(); y1.square().sum().backward()
    torch.testing.assert_close(x0.grad, x1.grad, rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(original[0].weight.grad,
                               sum(layer.weight.grad for layer in grouped.group_in),
                               rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(original[0].bias.grad,
                               sum(layer.bias.grad for layer in grouped.group_in),
                               rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(original[2].weight.grad,
                               sum(layer.weight.grad for layer in grouped.group_out),
                               rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(original[2].bias.grad, grouped.output_bias.grad,
                               rtol=3e-5, atol=2e-6)
    if grouped.shared_in is not None or grouped.shared_out is not None:
        raise AssertionError("full FFN expert unexpectedly retained a shared hidden branch")

    parent = yaml.safe_load((PARENT_RUN / "config.yaml").read_text(encoding="utf-8"))
    preprocessing = json.loads((PARENT_RUN / "preprocessing.json").read_text(encoding="utf-8"))
    routes = np.asarray(build_industry_routes()["group_ids"], dtype=np.int64)
    parameter_checks = {}
    for arm, neurons in WIDTHS.items():
        cfg = yaml.safe_load((OUT / "configs" / f"{arm}.yaml").read_text(encoding="utf-8"))
        torch.manual_seed(42); baseline = build_model(parent, np.arange(580) // 20, preprocessing)
        torch.manual_seed(42); candidate = build_model(cfg, np.arange(580) // 20, preprocessing)
        extra = sum(p.numel() for p in candidate.parameters()) - sum(p.numel() for p in baseline.parameters())
        expected = (2 - 1) * neurons * (2 * 128 + 1)
        if extra != expected:
            raise AssertionError((arm, extra, expected))
        names = muon_parameter_names(candidate)
        if not any(name.endswith("ffn.group_in.0.weight") for name in names):
            raise AssertionError(f"Muon route missing grouped matrices for {arm}")
        block = candidate.encoder.blocks[3].ffn
        if neurons == 384 and block.shared_in is not None:
            raise AssertionError("384-neuron arm is not a full FFN expert")
        if not torch.equal(candidate.temporal_group_ids.cpu(), torch.from_numpy(routes)):
            raise AssertionError("industry-family route buffer differs from frozen route file")
        buffer = io.BytesIO(); torch.save(candidate.state_dict(), buffer); buffer.seek(0)
        torch.manual_seed(42); restored = build_model(cfg, np.arange(580) // 20, preprocessing)
        restored.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True), strict=True)
        parameter_checks[arm] = {"neurons": neurons, "added_parameters": extra,
                                 "shared_neurons": 384 - neurons}
    report = json.loads((OUT / "preflight.json").read_text(encoding="utf-8"))
    report.update({
        "pass": True,
        "full_ffn_expert": True,
        "full_ffn_gradient_conservation": True,
        "actual_config_checks": parameter_checks,
        "industry_families": 2,
    })
    base.write_json(OUT / "preflight_cpu.json", report)
    (OUT / "preflight.json").unlink()
    return report


def preflight_cuda() -> dict:
    base = load_base()
    sys.path.insert(0, str(SOURCE / "src"))
    from quant_mvp.grouped_ffn import GroupedNeuronFFN
    from quant_mvp.overnight_variants import SquaredReLU
    from torch import nn

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA preflight requires an available CUDA device")
    results = {}
    for neurons in WIDTHS.values():
        torch.manual_seed(1000 + neurons)
        original = nn.Sequential(nn.Linear(128, 384), SquaredReLU(), nn.Linear(384, 128)).cuda()
        grouped = GroupedNeuronFFN(original, groups=2, neurons=neurons).cuda()
        x0 = torch.randn(8, 4, 128, device="cuda", requires_grad=True)
        x1 = x0.detach().clone().requires_grad_(True)
        ids = torch.arange(8, device="cuda", dtype=torch.long) % 2
        y0, y1 = original(x0), grouped(x1, ids)
        torch.testing.assert_close(y0, y1, rtol=3e-5, atol=3e-6)
        y0.square().mean().backward(); y1.square().mean().backward()
        torch.testing.assert_close(x0.grad, x1.grad, rtol=8e-5, atol=8e-6)
        if not all(torch.isfinite(parameter.grad).all() for parameter in grouped.parameters()
                   if parameter.grad is not None):
            raise AssertionError(f"non-finite CUDA gradient for neurons={neurons}")
        results[str(neurons)] = {"max_abs_output_error": float((y0 - y1).abs().max().item()),
                                 "finite_gradients": True}
        del original, grouped, x0, x1, y0, y1
    torch.cuda.synchronize()
    report = {"pass": True, "device": torch.cuda.get_device_name(),
              "actual_hidden_width": 384, "arms": results}
    base.write_json(OUT / "preflight_cuda.json", report)
    return report


def report() -> None:
    base = load_base()
    stage = OUT / "report"
    if not (stage / "metrics.csv").exists():
        args = ["evaluate", "--snapshot", STANDARD / "history",
                "--validation-snapshot", STANDARD / "validation", "--out", stage,
                "--tape", TAPE, "--eligibility", ELIGIBILITY,
                "--member", PARENT_RUN, PARENT_VALIDATION, PARENT_LOCK, PARENT_TEST]
        for arm in ARMS:
            paths = base.arm_paths(arm)
            args += ["--member", paths["run"], paths["validation"], paths["lock"], paths["test"]]
        base.command("evaluate_dataset_three_year.py", *args)
    metrics = pd.read_csv(stage / "metrics.csv")
    main = metrics.loc[(metrics.phase == "test") & (metrics.trade_bps == 10)
                       & np.isclose(metrics.borrow_annual, .0835)
                       & (metrics.missing_penalty == 0)
                       & (metrics.coverage_scope == "full_calendar")]
    columns = ["portfolio", "book", "weeks", "cagr", "sharpe", "mean_turnover",
               "max_drawdown", "missing_filled_positions"]
    summary = main[columns].sort_values(["book", "portfolio"]).to_dict("records")
    artifacts = [stage / name for name in ("metrics.csv", "paired.csv", "weekly.parquet",
                                            "yearly.csv", "summary.json", "report.md")]
    complete = {
        "status": "complete",
        "seed": 42,
        "arms": ["P6_MUON_SQRELU", *ARMS],
        "clustering": json.loads((OUT / "groups/industry_gradient_ward.json").read_text(encoding="utf-8")),
        "main_test": summary,
        "artifacts": {str(path.resolve()): base.sha(path) for path in artifacts},
    }
    base.write_json(OUT / "complete.json", complete)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def publish_jobs() -> list[dict]:
    base = load_base()
    sys.path.insert(0, str(ROOT / "scripts"))
    import durable_research_worker as durable

    manifest = OUT / "input_manifest.json"
    env = {
        "QUANT_PROJECT_ROOT": str(ROOT),
        "PYTHONPATH": os.pathsep.join((str(SOURCE / "src"), str(SOURCE / "scripts"))),
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "USE_TF": "0", "USE_FLAX": "0",
    }
    command = [str(PYTHON), "-B", "-u", str(SOURCE / "scripts/run_industry_cluster_moe.py")]
    cpu_id = "industry_cluster_moe_a002_preflight_cpu"
    cuda_id = "industry_cluster_moe_a002_preflight_cuda"
    arm_ids = {arm: f"industry_cluster_moe_a002_train_{WIDTHS[arm]}" for arm in ARMS}
    report_id = "industry_cluster_moe_a002_report"
    jobs = [
        {"id": cpu_id, "attempt": "industry-cluster-moe-a002", "priority": 258, "resource": "cpu",
         "cwd": str(SOURCE), "hash_manifest": str(manifest), "resume_safe": True,
         "commands": [[*command, "preflight-cpu"]], "outputs": [str(OUT / "preflight_cpu.json")],
         "needs_states": [], "order_after": [], "order_after_paths": [], "env": env},
        {"id": cuda_id, "attempt": "industry-cluster-moe-a002", "priority": 259, "resource": "gpu",
         "cwd": str(SOURCE), "hash_manifest": str(manifest), "resume_safe": True,
         "commands": [[*command, "preflight-cuda"]], "outputs": [str(OUT / "preflight_cuda.json")],
         "needs_states": [cpu_id], "order_after": [], "order_after_paths": [], "env": env},
    ]
    previous = ATTENTION_REPORT_JOB
    for arm in ARMS:
        job_id = arm_ids[arm]
        jobs.append({
            "id": job_id, "attempt": "industry-cluster-moe-a002", "priority": 268, "resource": "gpu",
            "cwd": str(SOURCE), "hash_manifest": str(manifest), "resume_safe": True,
            "commands": [[*command, "train", "--arm", arm]],
            "outputs": [str(OUT / "arms" / f"{arm}.json")],
            "needs_states": [cuda_id], "order_after": [previous], "order_after_paths": [], "env": env,
        })
        previous = job_id
    jobs.append({
        "id": report_id, "attempt": "industry-cluster-moe-a002", "priority": 269, "resource": "cpu",
        "cwd": str(SOURCE), "hash_manifest": str(manifest), "resume_safe": True,
        "commands": [[*command, "report"]], "outputs": [str(OUT / "complete.json")],
        "needs_states": list(arm_ids.values()), "order_after": [], "order_after_paths": [], "env": env,
    })
    worker_root = ROOT / "outputs/research_worker_v1"
    existing = {job["id"] for job in durable.original.scan_jobs(worker_root)}
    if ATTENTION_REPORT_JOB not in existing:
        raise ValueError(f"missing registered ordering job: {ATTENTION_REPORT_JOB}")
    for job in jobs:
        durable.publish_job(worker_root, job)
    base.immutable_json(OUT / "jobs.json", jobs)
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("preflight-cpu", "preflight-cuda", "train", "report"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        manifest = prepare()
        jobs = publish_jobs()
        print(json.dumps({"status": "prepared", "files": len(manifest["files"]),
                          "jobs": [job["id"] for job in jobs]}, ensure_ascii=False), flush=True)
    elif args.stage == "preflight-cpu":
        print(json.dumps(_partial_and_full_cpu_checks(), ensure_ascii=False), flush=True)
    elif args.stage == "preflight-cuda":
        print(json.dumps(preflight_cuda(), ensure_ascii=False), flush=True)
    elif args.stage == "train":
        load_base().train_arm(args.arm)
    elif args.stage == "report":
        report()
    else:
        parser.error("choose --prepare or a stage")


if __name__ == "__main__":
    main()

