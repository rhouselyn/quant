"""Reconstruct the exact input panel and seven weekly outputs of the three archived stock encoders."""
import json
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT, OUT = study.ROOT, Path(__file__).resolve().parent.parent
EXT = ROOT / "outputs/weekly_extension_v1/a001"
OLD = ROOT / "data/sw_580_observed_features_2000_fri_path30"
DAILY = ROOT / "data/sw_file_20/raw_ak2000"
IDENTITY = ROOT / "outputs/bce_old_roster_vectors_v1/inputs.json"
SEEDS = (42, 43, 44)
END = pd.Timestamp("2026-10-23")
DAYS = pd.date_range("2026-10-09", "2026-11-20", freq="W-FRI")
KEY = ["date", "symbol"]
FIELDS = ["open", "high", "low", "close", "volume", "amount"]


def run(seed):
    return ROOT / "outputs" / ("abl2000_base" if seed == 42 else f"abl2000_base_s{seed}")


def cache(seed):
    return ROOT / "outputs/directional_2018" / ("features.npz" if seed == 42 else f"features_s{seed}.npz")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def dump(name, value):
    save(OUT/name, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def bundle():
    item, = Path(__file__).resolve().parent.glob("q1_*.zip")
    assert sha(item) == read(EXT/"ready.json")["package"]
    return item


def preflight():
    archive = read(IDENTITY)
    assert len(read(EXT/"complete.json")["anchors"]) == 4
    names = pd.read_csv(OLD/"universe.csv").symbol
    assert len(names) == names.nunique() == 580
    for seed in SEEDS:
        for p in (run(seed)/"best.pt", run(seed)/"config.yaml", cache(seed)):
            assert archive[str(p)] == sha(p), p
        cfg = yaml.safe_load((run(seed)/"config.yaml").read_text(encoding="utf8"))
        assert cfg["train_end"] == 939 and len(cfg["feature_names"]) == 30
    with zipfile.ZipFile(bundle()) as package:
        assert package.testzip() is None
    dump("ready.json", dict(bundle=sha(bundle()), old_features=sha(OLD/"weekly.parquet"),
                            ids=sha(IDENTITY), seeds=SEEDS, anchors=DAYS.strftime("%Y-%m-%d").tolist()))


def build():
    dest = OUT/"panel"
    if not dest.exists():
        raw_dir = OUT/"daily"
        raw_dir.mkdir(exist_ok=True)
        filters = [("date", ">=", pd.Timestamp("2026-10-20")), ("date", "<=", DAYS[-1])]
        hf = pd.read_parquet(EXT/"hfq.parquet", columns=KEY+FIELDS, filters=filters)
        raw = pd.read_parquet(EXT/"raw.parquet", columns=KEY+["volume", "amount"], filters=filters)
        supplement = hf.merge(raw, on=KEY, how="left", suffixes=("", "_raw"), validate="one_to_one")
        for col in ("amount", "volume"):
            supplement[col] = supplement[col+"_raw"].fillna(supplement[col])
        grouped = {n: g[KEY+FIELDS].sort_values("date") for n, g in supplement.groupby("symbol")}
        match = {}
        for n in pd.read_csv(OLD/"universe.csv").symbol:
            old = pd.read_parquet(DAILY/f"{n}.parquet")
            old = old[old.date <= END].sort_values("date")
            add = grouped[n]
            a = old.loc[old.date >= "2026-10-20", KEY+FIELDS].reset_index(drop=True)
            b = add[add.date <= END].reset_index(drop=True)
            pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-12, atol=1e-10)
            match[n] = len(a)
            assert old.date.is_unique and add.date.is_unique
            full = pd.concat((old, add[add.date > END]), ignore_index=True)
            save(raw_dir/f"{n}.parquet", lambda p: full.to_parquet(p, index=False))
        dump("daily_overlap.json", match)
        lib = OUT/"builder"
        with zipfile.ZipFile(bundle()) as package:
            package.extractall(lib)
        scratch = OUT/("stage_"+uuid.uuid4().hex)
        subprocess.run([sys.executable, "-B", str(lib/"scripts/prepare_hierarchy_580_mon.py"),
                        "--freq", "W-FRI", "--start", "2000-01-07", "--n-weeks", "1403",
                        "--valid-start", "939", "--path-set", "path6", "--raw-only", "--raw-dir", str(raw_dir),
                        "--universe", str(OLD/"universe.csv"), "--cutoff", "2026-11-20", "--out", str(scratch)],
                       cwd=ROOT, check=True)
        scratch.rename(dest)
    cfg = yaml.safe_load((run(42)/"config.yaml").read_text(encoding="utf8"))
    cols = KEY+FIELDS+cfg["feature_names"]+["observed"]
    old = pd.read_parquet(OLD/"weekly.parquet", columns=cols).set_index(KEY).sort_index()
    new = pd.read_parquet(dest/"weekly.parquet", columns=cols).set_index(KEY).sort_index()
    assert len(old) == 1399*580 and len(new) == 1403*580
    pd.testing.assert_frame_equal(old, new.loc[old.index], check_dtype=False, atol=1e-12, rtol=1e-12)
    m1, m2 = [pd.read_csv(p/"market_features.csv").set_index("date") for p in (OLD, dest)]
    pd.testing.assert_frame_equal(m1, m2.loc[m1.index], check_dtype=False, atol=1e-12, rtol=1e-12)
    dump("built.json", dict(stock_weeks=len(old), market_weeks=len(m1), daily_overlap=sum(read(OUT/"daily_overlap.json").values()),
                            files={p: sha(dest/p) for p in ("weekly.parquet", "market_features.csv", "universe.csv")}))


def encode(seed):
    sys.path.insert(0, str(OUT/"builder/src"))
    from quant_mvp.hierarchy import HierarchicalRanker
    from quant_mvp.hierarchy_data import arrays
    from quant_mvp.hierarchy_engine import make_batch
    cfg = yaml.safe_load((run(seed)/"config.yaml").read_text(encoding="utf8"))
    panel = OUT/"panel"
    for p, h in read(OUT/"built.json")["files"].items():
        assert sha(panel/p) == h
    cfg.update(cache_path=str(panel/"weekly.parquet"), universe_path=str(panel/"universe.csv"),
               market_path=str(panel/"market_features.csv"), n_days=1403)
    data = arrays(cfg)
    dates = pd.DatetimeIndex(data[6])
    ix = dates.get_indexer(DAYS)
    assert min(ix) >= 0 and np.all(np.diff(ix) == 1)
    torch.set_num_threads(2)
    model = HierarchicalRanker(cfg, data[8]).cpu().eval()
    model.load_state_dict(torch.load(run(seed)/"best.pt", weights_only=True, map_location="cpu"))
    z, scores = [], []
    with torch.inference_mode():
        for block in (ix[:4], ix[4:]):
            _, embedding, score, _ = model(*make_batch(data, block.tolist(), cfg, "cpu"))
            z.append(embedding.numpy())
            scores.append(score.numpy())
    values = dict(score=np.concatenate(scores), z=np.concatenate(z), dates=DAYS.to_numpy(dtype="datetime64[D]"),
                  available=data[4][ix], symbols=np.asarray(data[7], dtype=str))
    errors = {}
    with np.load(cache(seed), allow_pickle=False) as original:
        at = pd.DatetimeIndex(original["dates"]).get_indexer(DAYS[:3])
        assert min(at) >= 0
        np.testing.assert_array_equal(original["symbols"], values["symbols"])
        np.testing.assert_array_equal(original["available"][at], values["available"][:3])
        for k in ("score", "z"):
            prev, current = original[k][at], values[k][:3]
            np.testing.assert_allclose(prev, current, atol=2e-5, rtol=1e-4, equal_nan=True)
            errors[k] = float(np.nanmax(np.abs(prev-current)))
    path = OUT/f"s{seed}.npz"
    def store(tmp):
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **values)
    save(path, store)
    dump(f"s{seed}.json", dict(seed=seed, bridge_stock_weeks=3*580, max_error=errors, sha256=sha(path)))


def verify():
    reports = [read(OUT/f"s{s}.json") for s in SEEDS]
    symbols = available = None
    for s, report in zip(SEEDS, reports):
        assert sha(OUT/f"s{s}.npz") == report["sha256"]
        with np.load(OUT/f"s{s}.npz") as f:
            np.testing.assert_array_equal(f["dates"], DAYS)
            if available is not None:
                np.testing.assert_array_equal(f["available"], available)
                np.testing.assert_array_equal(f["symbols"], symbols)
            symbols, available = f["symbols"], f["available"]
            assert f["z"].shape == (7,580,128) and np.isfinite(f["score"][available]).all()
            assert np.isfinite(f["z"][available]).all()
    dump("complete.json", dict(encoders=reports, panel=read(OUT/"built.json"),
                               scoreable={str(d.date()):int(n) for d,n in zip(DAYS,available.sum(1))}))


def publish(attempt):
    package, = (EXT/"source").glob("q1_*.zip")
    inputs = [IDENTITY, EXT/"complete.json", EXT/"ready.json", EXT/"raw.parquet", EXT/"hfq.parquet",
              *(OLD/p for p in ("weekly.parquet","market_features.csv","universe.csv")),
              *(DAILY/(s+".parquet") for s in pd.read_csv(OLD/"universe.csv").symbol),
              *(p for s in SEEDS for p in (run(s)/"config.yaml",run(s)/"best.pt",cache(s)))]
    steps = {"preflight":["ready.json"], "build":["built.json","daily_overlap.json"]}
    steps.update({f"s{s}":[f"s{s}.json",f"s{s}.npz"] for s in SEEDS})
    steps["verify"] = ["complete.json"]
    study.publish("legacy_extension",attempt,Path(__file__),ROOT/"docs/research_20261203_legacy_extension_protocol.md",
                  [package,EXT/"source/run_cross_rank_expert.py"],inputs,steps,prerequisite="weekly_extension_a001_verify")


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "publish":
        publish(sys.argv[2])
    elif stage in [f"s{s}" for s in SEEDS]:
        encode(int(stage[1:]))
    else:
        {"preflight":preflight, "build":build, "verify":verify}[stage]()
