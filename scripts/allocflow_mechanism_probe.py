"""Paired diagnostic of the frozen a004 policy on its original development weeks."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "outputs/allocflow_transfer_small_v1/a004"
OUTPUT = ROOT / "outputs/allocflow_mechanism_probe_v1/a001"
sys.path.insert(0, str(PARENT / "source/scripts"))
os.environ["QUANT_PROJECT_ROOT"] = str(ROOT)
import run_allocflow_transfer as experiment
import allocflow_data as data


def formula_orders(panel, side, use_teacher):
    roster = panel["roster_" + side]
    score = panel["policy_score_" + side]
    fractions = data._teacher(roster, score if side == "L" else -score)
    orders = np.zeros_like(score, dtype=float)
    for i, row in enumerate(roster):
        valid = row >= 0
        n = int(valid.sum())
        if n:
            gross = min(1, n / 20) if side == "L" else .72 * min(1, n / 10)
            orders[i, row[valid]] = gross * (fractions[i, valid] if use_teacher else 1 / n)
            assert abs(orders[i].sum() - gross) < 1e-12
    return orders


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    experiment.OUT = PARENT
    original = experiment.read(PARENT / "complete.json")
    for name in ("fixed_validation_weeks.parquet", "validation_panel.json", "manifest.json"):
        assert experiment.sha(PARENT / name) == original["files"][name]
    for path, digest in experiment.read(PARENT / "manifest.json")["files"].items():
        assert experiment.sha(path) == digest
    panel = experiment.load_panel("validation")
    dates = pd.DatetimeIndex(panel["dates"])
    assert len(dates) == 153 and dates.is_unique
    weeks = pd.read_parquet(PARENT / "fixed_validation_weeks.parquet")
    new, targets, metrics, pairs = [], [], [], []
    for side in ("L", "S"):
        heads = [experiment.loaded_head(side, "FLOW", s)[0] for s in (42, 43)]
        policy = experiment.policy
        deploy = experiment.deploy
        def signed_deploy(head, panel, i, ids, stock, context, side, seed):
            if seed > 0:
                return deploy(head, panel, i, ids, stock, context, side, seed)
            noise = -policy.stable_noise(str(panel["dates"][i]), panel["symbols"][ids], -seed, side).to(stock.dtype)
            return policy.euler(head, noise.expand(stock.shape[0], -1), stock, context)
        for fee in (10, 30):
            books = {}
            for label in ("Equal", "Teacher"):
                orders = formula_orders(panel, side, label == "Teacher")
                f = experiment.fixed_book(panel, orders, side, fee)
                i, j = np.nonzero(orders)
                t = pd.DataFrame(dict(date=dates[i], symbol=panel["symbols"][j], target=orders[i,j]))
                arm = side + "_" + label
                new.append(f.assign(arm=arm)); targets.append(t.assign(arm=arm, fee=fee))
                books[label] = f
            experiment.deploy = signed_deploy
            try:
                f, t, _ = experiment.evaluate_book(panel, heads + heads, [42,43,-42,-43], side, fee)
            finally:
                experiment.deploy = deploy
            arm = side + "_PairedNoise"
            new.append(f.assign(arm=arm)); targets.append(t.assign(arm=arm, fee=fee))
            books["PairedNoise"] = f
            for label, name in [("IL","FLOW_IL"),("RL","FLOW_RL"),("Gaussian","GAUSS_RL"),("DET","DET_RL")]:
                books[label] = weeks[weeks.arm.eq(f"{side}_{name}_ens") & weeks.fee.eq(fee)]
            baseline = data.baseline_weeks(ROOT,"validation","L_TAIL40" if side=="L" else "S_DIRECT90")
            books["Strong"] = baseline[baseline.fee.eq(fee)]
            for label, f in books.items():
                assert pd.DatetimeIndex(f.date).equals(dates)
                metrics.append(dict(side=side, fee=fee, policy=label, **experiment.performance(f)))
            for a,b in [("Teacher","Equal"),("Teacher","Strong"),("IL","Teacher"),("RL","IL"),("RL","Teacher"),
                        ("RL","Gaussian"),("RL","DET"),("PairedNoise","RL"),("PairedNoise","Gaussian"),("PairedNoise","Strong")]:
                f,g=books[a],books[b]
                delta=(f.net.to_numpy()-g.net.to_numpy())*1e4
                pairs.append(dict(side=side, fee=fee, comparison=a+"-"+b, **experiment.paired_interval(f,g),
                                  **{str(y):delta[dates.year==y].mean() for y in set(dates.year)}))
    fresh=pd.concat(new,ignore_index=True)
    intended=pd.concat(targets,ignore_index=True)
    audits=experiment.audit_targets("validation",fresh,intended)
    assert len(audits)==12 and len(fresh)==12*153
    OUTPUT.mkdir(parents=True,exist_ok=False)
    fresh.to_parquet(OUTPUT/"weeks.parquet",index=False)
    intended.to_parquet(OUTPUT/"targets.parquet",index=False)
    pd.DataFrame(metrics).to_csv(OUTPUT/"metrics.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUTPUT/"pairs.csv",index=False)
    experiment.write(OUTPUT/"receipt.json",dict(parent=experiment.sha(PARENT/"complete.json"),
        script=experiment.sha(__file__), audits=audits, files={p.name:experiment.sha(p) for p in OUTPUT.iterdir()}))
    print("audited books",len(audits),"max error",max(x["max_abs_error"] for x in audits))


if __name__ == "__main__":
    main()
