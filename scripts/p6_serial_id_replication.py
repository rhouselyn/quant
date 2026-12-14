"""Register paired seed43/44 trials for the validation-selected identity-first FFN."""
from pathlib import Path
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(os.environ.get("QUANT_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
WIDTH = ROOT / "outputs/p6_dec_design_v1/width"
OLD = WIDTH / "a001"
ATTEMPT = "a002_serial_id"
OUT = WIDTH / ATTEMPT
WORKER = ROOT / "outputs/research_worker_v1"
PROTOCOL = ROOT / "docs/research_20261211_p6_serial_id_replication_protocol.md"
NAME = Path(__file__).name


def report():
    from p6_dec_compare import KEYS, interval, obj, sha, table, note
    combined = []
    rows = []
    for seed in (42, 43, 44):
        ledgers = {}
        for arm in ("SERIAL_ID", "SERIAL"):
            path = (OLD if seed == 42 or arm == "SERIAL" else OUT) / arm / f"s{seed}"
            rec = obj(path/"complete.json")
            assert (rec["arm"],rec["seed"],rec["status"]) == (arm,seed,"executed")
            assert rec["files"]["weekly.parquet"] == sha(path/"weekly.parquet")
            raw = pd.read_parquet(path/"weekly.parquet")
            for name in ("A",arm):
                f = raw.loc[raw.arm.eq(name)].set_index(KEYS).sort_index()
                assert f.index.is_unique and len(f) == 153*18
                if name in ledgers:
                    pd.testing.assert_series_equal(f.net,ledgers[name].net)
                ledgers[name] = f
        for ref in ("A","SERIAL"):
            a, b = ledgers["SERIAL_ID"], ledgers[ref]
            assert a.index.equals(b.index)
            for case,g in a.groupby(level=KEYS[:-1]):
                z = b.loc[g.index]
                x,y = g.net.to_numpy(),z.net.to_numpy()
                delta = (x-y)*10000
                assert len(delta)==153 and np.isfinite(delta).all()
                lo, hi = np.quantile(delta[interval(delta)].mean(1),[.025,.975])
                rows.append(dict(seed=seed,mode=case[0],book=case[1],fee=int(case[2]),reference=ref,
                                 mean_bps=delta.mean(),ci_lo_bps=lo,ci_hi_bps=hi,
                                 mdd_delta=drawdown(x)-drawdown(y)))
                combined.append(pd.DataFrame(dict(seed=seed,mode=case[0],book=case[1],fee=int(case[2]),reference=ref,
                    date=g.index.get_level_values("date"),candidate_net=x,reference_net=y,delta_bps=delta)))
    df = pd.DataFrame(rows)
    checks = {}
    for ref in ("A","SERIAL"):
        locked = df.query("mode=='locked' and book=='S10' and reference==@ref")
        checks[ref] = {}
        for fee, g in locked.groupby("fee"):
            assert sorted(g.seed.tolist())==[42,43,44]
            values = g.set_index("seed").sort_index().mean_bps
            checks[ref][str(fee)] = dict(mean_bps=float(values.mean()),new_seed_mean_bps=float(values.loc[[43,44]].mean()),
                n_positive=int(values.gt(0).sum()),pass_gate=bool(values.mean()>0 and values.gt(0).sum()>=2))
    table(OUT/"paired.csv",df)
    table(OUT/"weekly_deltas.parquet",pd.concat(combined,ignore_index=True))
    note(OUT/"replication.json",dict(seeds=[42,43,44],weeks=153,checks=checks,
         hashes={n:sha(OUT/n) for n in ("paired.csv","weekly_deltas.parquet")}))


def drawdown(rets):
    nav = np.r_[1.,np.cumprod(1+rets)]
    return float((1-nav/np.maximum.accumulate(nav)).max())


def publish():
    import durable_research_worker as w
    from run_p6_dec_queue import note,obj,sha
    jobs_file = OUT/"jobs.json"
    if jobs_file.exists():
        jobs = obj(jobs_file)
    else:
        # All new paths are private to this attempt; the parent tree remains read-only.
        assert not OUT.exists()
        old_inputs = obj(OLD/"input_manifest.json")
        for name,value in old_inputs["files"].items():
            assert sha(name)==value, name
        src = OUT/"source"
        shutil.copytree(OLD/"source",src,ignore=shutil.ignore_patterns("*.pyc","__pycache__"))
        runner = src/"scripts"/NAME
        shutil.copy2(Path(__file__),runner)
        shutil.copy2(PROTOCOL,src/PROTOCOL.name)
        files = dict(old_inputs["files"])
        files.update({str(p):sha(p) for p in src.rglob("*") if p.is_file()})
        files.update({str(OLD/n):sha(OLD/n) for n in ("cpu.json","cuda.json","jobs.json","input_manifest.json")})
        gate = OLD/"SERIAL_ID/s42/complete.json"
        assert obj(gate)["eligible"] is True
        gate_copy = OUT/"SERIAL_ID/s42/complete.json"
        gate_copy.parent.mkdir(parents=True)
        shutil.copy2(gate,gate_copy)
        files.update({str(p):sha(p) for p in (gate_copy,gate)})
        for arm in ("SERIAL_ID","SERIAL"):
            folder = OLD/arm/"s42"
            files.update({str(folder/n):sha(folder/n) for n in ("complete.json","weekly.parquet")})
        manifest = OUT/"input_manifest.json"
        templates = {v["id"]:v for v in obj(OLD/"jobs.json")}
        jobs = []
        refs = []
        for seed in (43,44):
            folder = OUT/"SERIAL_ID"/f"s{seed}"
            folder.mkdir(parents=True)
            config_42 = yaml.safe_load((OLD/"SERIAL_ID/s42/candidate.yaml").read_text(encoding="utf8"))
            config_s = yaml.safe_load((OLD/"SERIAL"/f"s{seed}"/"candidate.yaml").read_text(encoding="utf8"))
            config_s["p6_dec_arm"] = "SERIAL_ID"
            assert config_s == dict(config_42,seed=seed)
            cfg = folder/"candidate.yaml"
            cfg.write_text(yaml.safe_dump(config_s,sort_keys=False),encoding="utf8")
            base = folder/"base_dev.yaml"
            shutil.copy2(OLD/"SERIAL"/f"s{seed}"/"base_dev.yaml",base)
            files.update({str(p):sha(p) for p in (cfg,base)})
            deps = ["p6dec_width_a001_cuda","p6dec_width_a001_serial_id_42_compare"]
            for stage in ("train","score","select","compare"):
                template = templates[f"p6dec_width_a001_serial_{seed}_{stage}"]
                key = f"p6dec_width_a002_serial_id_{seed}_{stage}"
                args = [sys.executable,"-B","-u",str(src/"scripts/run_p6_dec_queue.py"),stage,"--group","width",
                        "--attempt",ATTEMPT,"--arm","SERIAL_ID","--seed",str(seed)]
                output = folder/("complete.json" if stage=="compare" else stage+"_receipt.json")
                job = dict(template,id=key,attempt="p6-dec-width-a002-serial-id",cwd=str(src),hash_manifest=str(manifest),
                           env=dict(template["env"],PYTHONPATH=os.pathsep.join(map(str,(src/"src",src/"scripts")))),
                           needs_states=deps,outputs=[str(output)],commands=[args],priority=180+seed-43)
                jobs.append(job)
                deps=[key]
            refs.extend([key,f"p6dec_width_a001_serial_{seed}_compare"])
        jobs.append(dict(jobs[-1],id="p6dec_width_a002_serial_id_report",resource="cpu",needs_states=refs,
                         outputs=[str(OUT/"replication.json"),str(OUT/"paired.csv"),str(OUT/"weekly_deltas.parquet")],
                         commands=[[sys.executable,"-B","-u",str(runner),"report"]]))
        w.validate_jobs(w.original.scan_jobs(WORKER)+jobs)
        note(manifest, dict(old_inputs,files=files))
        note(jobs_file,jobs)
    for j in jobs:
        w.publish_job(WORKER,j)
        assert w.read(WORKER/"queue/inbox"/(j["id"]+".json"))==j
    print("registered",len(jobs),"jobs in",OUT)


if __name__=="__main__":
    if sys.argv[1:] == ["publish"]:
        publish()
    elif sys.argv[1:] == ["report"]:
        report()
    else:
        raise SystemExit("expected publish or report")
