"""Assemble the top-level acceptance artifacts (runbook §8.4).

Produces registry/final_summary.json, comparisons.json, yearly.csv,
combinations.csv, coverage.csv and appends the history/lock accounting rows to
trials.csv.  Numbers are read from the per-arm eval outputs, never retyped.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

R = Path(__file__).resolve().parents[1] / "outputs/weekly_architecture_v1"
WINDOWS = {42: [2, 3, 4], 43: [1, 2, 3], 44: [5, 6, 7]}
ARMS = ["W20", "W80", "Q0", "H32", "P64", "G256", "A2", "F", "Q2", "C3", "CS", "JOIN_CS_P64"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------- per-arm dev comparison summary ---------------------------------
arm_rows, comparisons = [], {}
for arm in ARMS:
    tag = "three_seed" if arm in ("W20", "W80", "CS", "Q2", "P64", "JOIN_CS_P64") else "single_seed"
    seeds = ["s42", "s43", "s44", "3seed"] if tag == "three_seed" else ["s42"]
    arm_summary = {}
    for seed_tag in seeds:
        comp = read_json(R / "eval" / f"{arm}_{seed_tag}" / "comparisons.json")
        if comp is None:
            continue
        entry = {}
        for book in ("L20", "S10", "LS50", "L40"):
            g = comp["comparisons"].get(f"{book}@10")
            if not g:
                continue
            entry[book] = dict(mean_bps=g["paired"]["mean_bps"], nw_t=g["paired"]["nw_t"],
                               halves=g["half_means_bps"], gate=g["gate"]["passed"],
                               stress30=g["stress30_mean_bps"],
                               cand_mdd=g["cand_mdd_2020"], ctrl_mdd=g["ctrl_mdd_2020"],
                               perf_cand=g["perf_cand_2020"], perf_ctrl=g["perf_ctrl_2020"])
        entry["rank_diagnostics"] = comp["comparisons"].get("rank_diagnostics")
        entry["overlap"] = comp["comparisons"].get("book_overlap")
        entry["n_dev_weeks"] = comp.get("n_dev_weeks")
        arm_summary[seed_tag] = entry
    comparisons[arm] = arm_summary
    best = {"arm": arm}
    for seed_tag, entry in arm_summary.items():
        for book in ("L20", "S10", "LS50"):
            if book in entry:
                arm_rows.append(dict(arm=arm, seed=seed_tag, book=book,
                                     mean_bps=round(entry[book]["mean_bps"], 1),
                                     nw_t=round(entry[book]["nw_t"], 2),
                                     gate=entry[book]["gate"]))
    del best

# ---------- route -----------------------------------------------------------
route = read_json(R / "eval/route_B0long_CSshort_3seed/route_report.json")
if route:
    comparisons["ROUTE_B0long_CSshort"] = {
        book: {cell: dict(mean_bps=v["paired"]["mean_bps"], nw_t=v["paired"]["nw_t"],
                          halves=v["half_means_bps"], gate=v["gate"]["passed"],
                          perf=v["perf"], perf_b0=v["perf_b0"],
                          stress30_delta=v["stress30_delta_bps"])
               for cell, v in data["cells"].items() if cell in ("AB", "CS/CS", "CS/B0")}
        for book, data in route["books"].items()}
    rows = []
    for book, data in route["books"].items():
        for cell, v in data["cells"].items():
            if cell.startswith("AB-"):
                rows.append(dict(method="route", parents=cell, book=book,
                                 vs_B0_bps=np.nan, vs_parent_bps=round(v["mean_bps"], 1),
                                 parent=cell.split("-")[1], halves=str(v["half_means_bps"]),
                                 interaction_bps=np.nan, nw_t=round(v["nw_t"], 2)))
                continue
            rows.append(dict(method="route", parents=cell, book=book,
                             vs_B0_bps=round(v["paired"]["mean_bps"], 1), vs_parent_bps=np.nan,
                             parent="B0/B0", halves=str([round(h, 1) for h in v["half_means_bps"]]),
                             interaction_bps=np.nan, nw_t=round(v["paired"]["nw_t"], 2)))
    pd.DataFrame(rows).to_csv(R / "combinations.csv", index=False)
    # dev yearly for the route cells
    weekly = pd.read_parquet(R / "eval/route_B0long_CSshort_3seed/route_weekly.parquet")
    year_rows = []
    for (book, cell), group in weekly.groupby(["book", "cell"]):
        if book not in ("LS50", "S10", "L20"):
            continue
        g = group.sort_values("date").copy()
        g["year"] = pd.to_datetime(g.date).dt.year
        for year, sub in g.groupby("year"):
            eq = np.cumprod(1 + sub.net.to_numpy())
            peak = np.maximum.accumulate(np.r_[1., eq])[1:]
            year_rows.append(dict(phase="dev", book=book, cell=cell, year=int(year),
                                  return_pp=round((eq[-1] - 1) * 100, 2),
                                  sharpe=round(float(sub.net.mean() / (sub.net.std(ddof=1) + 1e-12)
                                                     * np.sqrt(52)), 2) if sub.net.std(ddof=1) > 0 else np.nan,
                                  drawdown=round(float(-np.min(eq / peak - 1)), 4),
                                  n_weeks=int(len(sub))))
    hist = pd.read_csv(R / "eval/history_yearly.csv")
    hist["cell"] = hist["experiment_id"]
    year_rows.extend(hist.rename(columns={"leg": "book"})[
        ["phase", "book", "cell", "year", "return_pp", "sharpe", "drawdown", "n_weeks"]]
        .to_dict("records"))
    pd.DataFrame(year_rows).to_csv(R / "yearly.csv", index=False)
else:
    pd.DataFrame(columns=["method", "parents", "book", "vs_B0_bps", "vs_parent_bps",
                          "parent", "halves", "interaction_bps", "nw_t"]).to_csv(
        R / "combinations.csv", index=False)

# ---------- coverage --------------------------------------------------------
cov_frames = []
for seed in (42, 43, 44):
    p = R / "eval" / f"CS_s{seed}" / "coverage.csv"
    if p.exists():
        c = pd.read_csv(p)
        c["seed"] = seed
        cov_frames.append(c)
if cov_frames:
    pd.concat(cov_frames).to_csv(R / "coverage.csv", index=False)

# ---------- history summary -------------------------------------------------
history = read_json(R / "eval/history_comparisons.json")
mechanism = read_json(R / "a2_mechanism.json")

# ---------- verdict table ---------------------------------------------------
def verdict(arm):
    s = comparisons.get(arm, {})
    best_gate = any(book in entry and entry[book]["gate"]
                    for seed_tag, entry in s.items() for book in ("L20", "S10", "LS50"))
    fused = s.get("3seed") or {}
    fused_pass = any(book in fused and fused[book]["gate"] for book in ("L20", "S10", "LS50"))
    if arm == "JOIN_CS_P64":
        # §7.2: passing the B0 gate is not enough; it must also beat the
        # stronger parent (CS) by >= +3bp/wk on the same account.
        worse_than_cs = True
        try:
            jw = pd.read_parquet(R / "eval/JOIN_CS_P64_3seed/weekly_paired.parquet")
            cw = pd.read_parquet(R / "eval/CS_3seed/weekly_paired.parquet")
            deltas = {}
            for book in ("L20", "S10", "LS50"):
                j = jw[(jw.book == book) & (jw.cost_bps == 10)].set_index("date").cand_net
                c = cw[(cw.book == book) & (cw.cost_bps == 10)].set_index("date").cand_net
                idx = j.index.intersection(c.index)
                deltas[book] = float((j.reindex(idx) - c.reindex(idx)).mean() * 1e4)
            worse_than_cs = not any(v >= 3.0 for v in deltas.values())
        except FileNotFoundError:
            pass
        return "STOP_DEV" if worse_than_cs else "PASS_SEEDS"
    if arm in ("W20", "W80"):
        return "STOP_DEV" if not fused_pass else "PASS_SEEDS"
    if arm == "F":
        return "INCONCLUSIVE"
    if arm in ("CS", "P64"):
        return "PASS_SEEDS" if fused_pass else ("PASS_DEV" if best_gate else "STOP_DEV")
    if arm == "A2":
        return "MECHANISM_ONLY" if (mechanism or {}).get("mechanism_gate", {}).get("passed") else "STOP_DEV"
    if arm == "Q2":
        return "STOP_DEV"
    return "STOP_DEV" if not best_gate else "PASS_DEV"


summary = dict(
    experiment="weekly_architecture_v1",
    arm_verdicts={arm: verdict(arm) for arm in ARMS},
    route_verdicts=None,
    dev_rows=arm_rows,
    history=history,
    a2_mechanism=mechanism,
    artifacts={p.name: sha(p) for p in sorted(R.glob("*.json")) if p.is_file()},
)
if route:
    summary["route_verdicts"] = {
        book: {"AB_gate": data["cells"]["AB"]["gate"]["passed"],
               "AB_mean_bps": data["cells"]["AB"]["paired"]["mean_bps"]}
        for book, data in route["books"].items()}
(R / "registry" / "final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
Path(R / "comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")

# ---------- trials.csv accounting rows --------------------------------------
trials = pd.read_csv(R / "trials.csv")
data_sha = json.loads((R / "registry" / "data_sha256.json").read_text())[
    "outputs/weekly_architecture_v1/dev_data/weekly.parquet"][:16]
extra = []
for path in sorted((R / "eval").glob("history_*_s*")):
    if not (path / "history_scores.parquet").exists():
        continue
    arm, seed = path.name.replace("history_", "").split("_s")
    extra.append(dict(trial_id=f"{path.name}#scores", arm=arm, parents="", seed=seed,
                      phase="history", changes="frozen read-only inference (§8.2)",
                      eval_epochs=str(WINDOWS[int(seed)][-1]), command="run_weekly_architecture.py history-scores",
                      data_sha256=data_sha, source_sha256=path.name, state="scores",
                      reason="locked checkpoints", wall_s=np.nan, peak_cuda_mib=np.nan))
if extra:
    trials = trials[~trials.trial_id.str.startswith("history_")]
    trials = pd.concat([trials, pd.DataFrame(extra)], ignore_index=True)
    trials.to_csv(R / "trials.csv", index=False)
print("verdicts:", summary["arm_verdicts"], flush=True)
print("route:", summary["route_verdicts"], flush=True)
print("artifacts ->", R / "comparisons.json", R / "yearly.csv", R / "combinations.csv")
