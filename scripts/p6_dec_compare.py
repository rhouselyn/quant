"""Paired validation ledgers for the December P6 arms and their factorial contrasts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from run_p6_dec_queue import control, note, obj, sha

FEES = ((10, .0835), (30, .12))
KEYS = ["mode", "book", "fee", "date"]


def member(out, arm, seed):
    if arm == "A":
        ref = control(seed)
        return tuple(Path(ref[k]) for k in ("run", "validation_scores", "lock"))
    here = out / arm / f"s{seed}"
    return here/f"runs/research_DEC_{arm}_F0_s{seed}_a1", here/"validation.parquet", here/"selection/lock.json"


def fused_score(rows, epochs):
    pieces = [rows.loc[rows.epoch.eq(e)].set_index(["date","symbol"]).sort_index().score for e in epochs]
    if any(not part.index.equals(pieces[0].index) for part in pieces[1:]):
        raise ValueError("checkpoint candidate keys differ")
    # This is the score field of the frozen raw-unit probability fusion.
    return pd.Series(np.mean([p.to_numpy() for p in pieces], axis=0), index=pieces[0].index,
                     name="score").reset_index()


def ledger(out, arm, seed, grid, calendar, parent_lock):
    import evaluate_dataset_three_year as replay
    run, file, lockfile = member(out, arm, seed)
    lock = obj(lockfile)
    cfg = yaml.safe_load((run/"config.yaml").read_text(encoding="utf8"))
    if cfg.get("p6_dec_arm", "A") != arm or lock["validation_scores_sha256"] != sha(file):
        raise ValueError("unmatched validation score/arm identity")
    epochs = list(range(1,9))
    replay.verify_financial_scores(file, run, cfg, epochs)
    scores = replay.valid_scores(file, replay.START, replay.TEST_START, epochs, cfg)
    sets = {"locked":lock, "parent_lock":parent_lock, "epoch8":{"long_epochs":[8], "short_epochs":[8]}}
    rows = []
    by_window = {}
    for mode, selection in sets.items():
        legs = []
        for k in ("long_epochs","short_epochs"):
            window = tuple(selection[k])
            if window not in by_window:
                by_window[window] = fused_score(scores, window)
            legs.append(by_window[window])
        frame = replay.score_pair(grid, *legs, calendar)
        for book in ("S10","L20","LS50"):
            for fee, borrow in FEES:
                weekly, _ = replay.run_book(frame, calendar, replay.SCOPES[book], fee, borrow)
                rows.append(weekly.assign(mode=mode,book=book,fee=fee,arm=arm))
    result = pd.concat(rows,ignore_index=True)
    if result.duplicated(KEYS).any() or len(result) != 18*153 or not np.isfinite(result.net).all():
        raise ValueError("invalid weekly ledger")
    return result


def interval(delta):
    n = len(delta)
    starts = np.random.default_rng(42).integers(0, n-7, size=(5000, int(np.ceil(n/8))))
    return (starts[:,:,None]+np.arange(8)).reshape(5000,-1)[:,:n]


def table(path, frame):
    tmp = path.with_suffix(".partial")
    if path.suffix == ".parquet":
        frame.to_parquet(tmp,index=False)
    else:
        frame.to_csv(tmp,index=False)
    tmp.replace(path)


def compare(root, out, arm, seed=42):
    import evaluate_dataset_three_year as replay
    here = out / arm / f"s{seed}"
    ref = "Q32MATH" if arm in ("Q40","V40","F416","F421") else "A"
    base = root / "outputs/dataset_v2"
    val = base / "standard_v1/snapshots/validation"
    tape = base / "replay_inputs_full/raw_open.parquet"
    grid, calendar, _ = replay.phase_proxy(val,replay.snapshot(val),tape,tape.with_name("eligibility.parquet"),phase="validation")
    parent_lock = obj(member(out,"A",seed)[2])
    frames = {name:ledger(out,name,seed,grid,calendar,parent_lock) for name in dict.fromkeys(["A",ref,arm])}
    archive = pd.read_parquet(root/"outputs/p6_muon_seeds_v1/report/weekly.parquet",
            filters=[("phase","=","validation"),("arm","=","P6_MUON_SQRELU"),("seed","=",seed),("ensemble","=",False)])
    locked = frames["A"].query("mode=='locked'").set_index(["book","fee","date"]).sort_index()
    archive["date"] = pd.to_datetime(archive.date)
    archive = archive.rename(columns={"trade_bps":"fee"}).set_index(["book","fee","date"]).sort_index()
    assert archive.index.equals(locked.index)
    for col in ("net","turnover","trading_cost","borrow_cost","gross_ret"):
        np.testing.assert_allclose(locked[col], archive[col], atol=1e-12, rtol=0)
    metrics, gaps = [], []
    keys = KEYS[:-1]
    for name,f in frames.items():
        for case,g in f.groupby(keys):
            metrics.append(dict(zip(keys,case),arm=name,**replay.metrics(g.sort_values("date"))))
    metrics = pd.DataFrame(metrics)
    for cmp in dict.fromkeys(["A",ref]):
        joint = frames[arm].set_index(KEYS)[["net"]].join(
            frames[cmp].set_index(KEYS)[["net"]],lsuffix="_new",rsuffix="_ref",validate="one_to_one").sort_index()
        for case,g in joint.groupby(level=keys):
            a,b = (g[k].to_numpy()*1e4 for k in ("net_new","net_ref"))
            delta = a-b
            idx = interval(delta)
            lo,hi = np.quantile(delta[idx].mean(1),[.025,.975])
            k = int(np.ceil(len(delta)/10))
            tail = np.sort(a[idx],axis=1)[:,:k].mean(1)-np.sort(b[idx],axis=1)[:,:k].mean(1)
            tl,th = np.quantile(tail,[.025,.975])
            gaps.append(dict(zip(keys,case),reference=cmp,mean_bps=delta.mean(),lo_bps=lo,hi_bps=hi,
                            worst10_delta_bps=np.sort(a)[:k].mean()-np.sort(b)[:k].mean(),
                            worst10_lo_bps=tl,worst10_hi_bps=th,ex_best3_bps=np.sort(delta)[:-3].mean()))
    g = pd.DataFrame(gaps)
    main = g.query("reference==@ref and book=='S10'").set_index(["mode","fee"])
    deltas = {str(f):float(main.loc[("locked",f),"mean_bps"]) for f,_ in FEES}
    dd = metrics.query("mode=='locked' and book=='S10'").set_index(["arm","fee"]).max_drawdown
    passed = all(deltas[str(f)]>0 and dd[arm,f]<=dd[ref,f] for f,_ in FEES) and main.loc[("epoch8",10),"mean_bps"]>=0
    weekly = pd.concat(frames.values(),ignore_index=True)
    for filename,data in (("weekly.parquet",weekly),("paired.csv",g),("metrics.csv",metrics)):
        table(here/filename,data)
    note(here/"complete.json",dict(status="executed",arm=arm,seed=seed,reference=ref,eligible=bool(passed),
         locked_s10_delta_bps=deltas,weeks=153,files={k:sha(here/k) for k in ("weekly.parquet","paired.csv","metrics.csv")}))


def factorial(out):
    frames = {}
    for arm in ("B","C","D"):
        p = out/arm/"s42"
        assert obj(p/"complete.json")["files"]["weekly.parquet"] == sha(p/"weekly.parquet")
        f = pd.read_parquet(p/"weekly.parquet").set_index(KEYS).sort_index()
        frames[arm] = f.loc[f.arm.eq(arm),"net"]
        baseline = f.loc[f.arm.eq("A"),"net"]
        if "A" in frames:
            pd.testing.assert_series_equal(baseline,frames["A"])
        frames["A"] = baseline
    a,b,c,d = (frames[k] for k in "ABCD")
    effects = pd.DataFrame({"B-A":b-a,"C-A":c-a,"D-C":d-c,"D-B":d-b,"D-A":d-a,"interaction":d-c-b+a})*1e4
    assert np.isfinite(effects).all().all()
    rows = []
    for case,part in effects.groupby(level=KEYS[:-1]):
        idx = interval(part)
        for label in part:
            x = part[label].to_numpy()
            lo,hi = np.quantile(x[idx].mean(1),[.025,.975])
            rows.append(dict(mode=case[0],book=case[1],fee=int(case[2]),contrast=label,
                             mean_bps=float(x.mean()),lo_bps=float(lo),hi_bps=float(hi)))
    note(out/"factorial.json",dict(seed=42,weeks=153,effects=rows))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Publish the paired A/B/C/D factorial validation report")
    parser.add_argument("ledger_directory", type=Path)
    factorial(parser.parse_args().ledger_directory)
