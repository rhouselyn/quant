"""Build an isolated, overlap-verified Q1 bridge for four newly matured weeks."""
import hashlib
import importlib.metadata
import json
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import weekly_policy_study as study
from run_cross_rank_expert import save, sha

ROOT,OUT=study.ROOT,Path(__file__).resolve().parent.parent
OLD=ROOT/"outputs/dataset_v2/standard_v1/snapshots/history"
DAILY=ROOT/"data/akshare_580_daily"
UNIVERSE=ROOT/"data/sw_580_observed_features_2000_fri_path30/universe.csv"
CAL=ROOT/"data/ashare_v2/calendar/sina_trade_dates.parquet"
FIELDS=["open","high","low","close","volume","amount"]
BOUND=pd.Timestamp("2026-11-02")
WEEKS=pd.to_datetime(["2026-10-30","2026-11-06","2026-11-13","2026-11-20"])


def dump(name,value):
    save(OUT/name,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))


def old_file(kind):
    return DAILY/("daily_"+kind)/"daily.parquet"


def library_bundle(attempt):
    folder=ROOT/"outputs/weekly_extension_v1"/"packages";folder.mkdir(parents=True,exist_ok=True)
    members=[ROOT/"scripts"/name for name in ("build_dataset_snapshot.py","prepare_hierarchy_580_mon.py")]
    members.extend(sorted((ROOT/"src/quant_mvp").rglob("*.py")))
    signature=hashlib.sha256("".join(p.relative_to(ROOT).as_posix()+sha(p) for p in members).encode()).hexdigest()
    path=folder/("q1_"+signature[:20]+".zip")
    if not path.exists():
        def create(tmp):
            with zipfile.ZipFile(tmp,"w") as z:
                for p in members:
                    info=zipfile.ZipInfo(p.relative_to(ROOT).as_posix())
                    z.writestr(info,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        save(path,create)
    return path


def preflight():
    m=json.loads((OLD/"manifest.json").read_text())
    assert m["n_stocks"]==580 and m["n_weeks"]==1400
    for p in (UNIVERSE,CAL,old_file("raw"),old_file("hfq")):
        assert m["sources"][str(p)]==sha(p)
    bundle,=Path(__file__).resolve().parent.glob("q1_*.zip")
    with zipfile.ZipFile(bundle) as z:
        assert hashlib.sha256(z.read("scripts/build_dataset_snapshot.py")).hexdigest()==m["builder_sha256"]
        assert z.testzip() is None
    version=importlib.metadata.version("akshare")
    dump("ready.json",dict(akshare=version,package=sha(bundle),universe=sha(UNIVERSE),weeks=[d.date().isoformat() for d in WEEKS]))


def fetch(item):
    import akshare as ak
    symbol,kind=item
    path=OUT/"observations"/(symbol+"_"+kind+".parquet")
    if not path.exists():
        code,exchange=symbol.split(".");vendor=("sh" if exchange=="SS" else "sz")+code
        assert exchange in ("SS","SZ")
        for attempt in range(4):
            try:
                f=ak.stock_zh_a_daily(symbol=vendor,start_date="20261020",end_date="20261130",adjust="hfq" if kind=="hfq" else "")
                if f is None or f.empty:raise ValueError("no overlap returned")
                f=f[["date",*FIELDS]].copy();f["date"]=pd.to_datetime(f.date);f["symbol"]=symbol
                f=f.sort_values("date")
                assert f.date.is_unique and f.date.between("2026-10-20","2026-11-30").all() and (f.date<=BOUND).any()
                save(path,lambda p:f.to_parquet(p,index=False))
                break
            except Exception as exc:
                if attempt==3:return dict(symbol=symbol,kind=kind,error=type(exc).__name__+" "+str(exc)[:150])
                time.sleep(2**attempt)
    f=pd.read_parquet(path,columns=["date"])
    return dict(symbol=symbol,kind=kind,rows=len(f),new=int((f.date>BOUND).sum()),sha256=sha(path))


def acquire():
    assert json.loads((OUT/"ready.json").read_text())["akshare"]==importlib.metadata.version("akshare")
    (OUT/"observations").mkdir(exist_ok=True)
    items=[(s,k) for s in sorted(pd.read_csv(UNIVERSE).symbol) for k in ("raw","hfq")]
    receipts=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(fetch,items,chunksize=1):
            receipts.append(row)
            if len(receipts)%50==0:print("daily tables",len(receipts),"/",len(items),flush=True)
    dump("acquisition.json",dict(tables=receipts,provider="akshare.stock_zh_a_daily",version=importlib.metadata.version("akshare")))
    bad=[r for r in receipts if "error" in r]
    assert not bad,(len(bad),bad[:3])
    dump("acquired.json",dict(objects=len(receipts),receipt=sha(OUT/"acquisition.json")))


def merge():
    receipt=json.loads((OUT/"acquisition.json").read_text())
    assert sha(OUT/"acquisition.json")==json.loads((OUT/"acquired.json").read_text())["receipt"]
    differences=[];joins={}
    for kind in ("raw","hfq"):
        old=pd.read_parquet(old_file(kind),columns=["date","symbol",*FIELDS])
        assert old.date.max()==BOUND
        overlap={s:g.set_index("date")[FIELDS].sort_index() for s,g in old[old.date>="2026-10-20"].groupby("symbol")}
        extra=[]
        for r in receipt["tables"]:
            if r["kind"]!=kind:continue
            s=r["symbol"];p=OUT/"observations"/(s+"_"+kind+".parquet");assert sha(p)==r["sha256"]
            f=pd.read_parquet(p);a=overlap[s];b=f.loc[f.date<=BOUND].set_index("date")[FIELDS].sort_index()
            if not a.index.equals(b.index):
                differences.append(dict(symbol=s,kind=kind,field="dates",old=len(a),new=len(b)))
            common=a.index.intersection(b.index)
            for col in FIELDS:
                x=a.loc[common,col].to_numpy();y=b.loc[common,col].to_numpy()
                if not np.allclose(x,y,rtol=1e-12,atol=1e-10,equal_nan=True):
                    v=np.abs(x-y);mx=float(np.nanmax(v)) if np.isfinite(v).any() else None
                    differences.append(dict(symbol=s,kind=kind,field=col,max_abs=mx))
            extra.append(f[f.date>BOUND])
        new=pd.concat(extra,ignore_index=True)
        assert not new.duplicated(["date","symbol"]).any()
        joins[kind]=dict(rows=len(new),dates={str(d.date()):int(n) for d,n in new.groupby("date").size().items()})
        if not differences:
            full=pd.concat([old,new[old.columns]],ignore_index=True)
            save(OUT/(kind+".parquet"),lambda p:full.to_parquet(p,index=False))
    dump("overlap.json",dict(issues=differences,coverage=joins))
    assert not differences,(len(differences),differences[:5])
    dump("merged.json",dict(files={k:sha(OUT/(k+".parquet")) for k in joins},overlap=sha(OUT/"overlap.json")))


def snapshot():
    sealed=json.loads((OUT/"merged.json").read_text())
    for k,digest in sealed["files"].items():assert sha(OUT/(k+".parquet"))==digest
    bundle,=Path(__file__).resolve().parent.glob("q1_*.zip")
    assert sha(bundle)==json.loads((OUT/"ready.json").read_text())["package"]
    run=OUT/"builder"
    with zipfile.ZipFile(bundle) as z:z.extractall(run)
    sys.path.insert(0,str(run/"scripts"));sys.path.insert(0,str(run/"src"))
    import build_dataset_snapshot as builder
    dest=OUT/"snapshot"
    if not dest.exists():
        # The upstream builder owns a .partial directory. A fresh name makes retries independent.
        import uuid
        scratch=OUT/("stage_"+uuid.uuid4().hex)
        builder.build(OUT/"raw.parquet",OUT/"hfq.parquet",UNIVERSE,CAL,"2026-12-01",scratch)
        scratch.rename(dest)
    manifest=json.loads((dest/"manifest.json").read_text())
    assert manifest["builder_sha256"]==json.loads((OLD/"manifest.json").read_text())["builder_sha256"]
    for n,h in manifest["files"].items():assert sha(dest/n)==h
    dump("built.json",dict(snapshot=sha(dest/"manifest.json"),id=manifest["snapshot_id"]))


def verify():
    dest=OUT/"snapshot";assert sha(dest/"manifest.json")==json.loads((OUT/"built.json").read_text())["snapshot"]
    old=pd.read_parquet(OLD/"weekly.parquet").set_index(["date","symbol"]).sort_index()
    new=pd.read_parquet(dest/"weekly.parquet").set_index(["date","symbol"]).sort_index()
    pd.testing.assert_frame_equal(old,new.loc[old.index,old.columns],check_exact=False,atol=1e-12,rtol=1e-12)
    labels=pd.read_parquet(OLD/"labels.parquet");key=["date","symbol"]
    original=labels[labels.valid].set_index(key).sort_index();more=pd.read_parquet(dest/"labels.parquet").set_index(key).sort_index()
    cols=["ret","decision_at","entry_at","exit_at","label_available_at","valid"]
    pd.testing.assert_frame_equal(original[cols],more.loc[original.index,cols],check_exact=False,atol=1e-12,rtol=1e-12)
    events=[];last=None
    for d in WEEKS:
        w=more.xs(d);pairs=w.loc[w.valid,["entry_at","exit_at"]].drop_duplicates()
        assert len(pairs)==1 and int(w.valid.sum())>0
        start,end=pairs.iloc[0];assert d.date()<start.date()<end.date() and (last is None or last==start)
        last=end;events.append(dict(week=str(d.date()),entry=str(start),exit=str(end),valid=int(w.valid.sum())))
    assert last.date().isoformat()=="2026-11-30"
    dump("complete.json",dict(weekly_prefix=len(old),valid_label_prefix=len(original),anchors=events,snapshot=sha(dest/"manifest.json"),
                              raw_receipt=sha(OUT/"acquisition.json"),overlap=sha(OUT/"overlap.json")))


def publish(attempt):
    bundle=library_bundle(attempt);src=ROOT/"outputs/side_experts_v1/a001/source"
    study.publish("weekly_extension",attempt,Path(__file__),ROOT/"docs/research_20261203_weekly_extension_protocol.md",
                  [src/"run_cross_rank_expert.py",bundle],[old_file("raw"),old_file("hfq"),UNIVERSE,CAL,OLD/"manifest.json",
                  OLD/"weekly.parquet",OLD/"labels.parquet"],{"preflight":["ready.json"],"acquire":["acquired.json","acquisition.json"],
                  "merge":["merged.json","overlap.json"],"snapshot":["built.json","snapshot/manifest.json"],
                  "verify":["complete.json"]},prerequisite="pure_short_extension_a001_extension")


if __name__=="__main__":
    if sys.argv[1]=="publish":publish(sys.argv[2])
    else:{"preflight":preflight,"acquire":acquire,"merge":merge,"snapshot":snapshot,"verify":verify}[sys.argv[1]]()
