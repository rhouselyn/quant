"""Four paired B0 backbone runs with direct hard selections."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits

from complementary_books_data import (
    B0_EARLY, B0_MIDDLE, DATASET, FINAL, ROOT, STANDARD, TAPE, TRAIN,
    cfg_for, evaluation_frame, identity, read, sha256, training_frame, write,
)
from complementary_books_report import condition, ledger, paired, summary
from eval_weekly_architecture import fuse_epochs, pick_targets
from evaluate_dataset_three_year import score_pair
from backbone_complementarity_loss import self_check

OUT = ROOT / "outputs/backbone_complementarity_v1"
SRC = OUT / "source"
OOF = ROOT / "outputs/complementary_books_v1"
OLD = ROOT / "outputs/bce_final_audit_v1/complete_calendar_signals.csv"
PROTOCOL = ROOT / "docs/research_20261119_backbone_complementarity_protocol.md"
RESULT = ROOT / "docs/research_20261119_backbone_complementarity_results.md"
ARMS = {"B0": None, "RANK": "rank", "MEAN": "mean", "JOINT": "joint"}
FEES = ((10, .0835), (30, .12))
HIST = STANDARD / "history"
VAL = STANDARD / "validation"


def state(status, **kwargs):
    stamp = pd.Timestamp.now(tz="Asia/Shanghai").isoformat()
    write(OUT/"state.json", dict(status=status, updated_at=stamp, pid=os.getpid(), **kwargs))
    print(stamp, status, kwargs, flush=True)


@contextmanager
def gpu():
    lock = DATASET / "gpu.lock"
    token = dict(pid=os.getpid(), task=OUT.name)
    while True:
        try:
            with lock.open("x", encoding="utf8") as fd:
                json.dump(token, fd)
            break
        except FileExistsError:
            state("waiting_gpu", owner=lock.read_text(encoding="utf8"))
            time.sleep(20)
    try:
        yield
    finally:
        if read(lock) == token:
            lock.unlink()


def command(script, *args):
    subprocess.run([sys.executable, "-u", str(SRC/"scripts"/script), *map(str,args)],
                   cwd=ROOT, check=True)


def frozen_file(path, payload):
    if path.exists():
        assert path.read_bytes()==payload, f"frozen source mismatch: {path}"
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(payload)


def freeze():
    files = [*sorted((ROOT/"src/quant_mvp").glob("*.py")),
             *sorted((ROOT/"scripts").glob("*.py"))]
    # Approval of the previous batch does not change the engine used by other queued work.
    for path in files:
        content = path.read_bytes()
        if path.name=="hierarchy_engine.py":
            code = content.decode("utf8").replace("\r\n","\n")
            hooks = [
                ("def train(cfg, out, defer_test=False, resume=None, device=None):",
                 "from .portfolio_auxiliary import PortfolioAuxiliary\n\n\n"
                 "def train(cfg, out, defer_test=False, resume=None, device=None):"),
                ("    identity=training_identity(cfg,data,device)",
                 "    portfolio = PortfolioAuxiliary(cfg,data,device,out) if cfg.get('portfolio_auxiliary') else None\n"
                 "    identity=training_identity(cfg,data,device)"),
                ("            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')",
                 "            if portfolio is not None:\n"
                 "                loss = portfolio.loss(loss,scores,mask,temporal,ts,epoch)\n"
                 "            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')"),
            ]
            for old,new in hooks:
                assert code.count(old)==1, old
                code=code.replace(old,new)
            content=code.encode("utf8")
        frozen_file(SRC/path.relative_to(ROOT),content)
    loss = ROOT/"scripts/backbone_complementarity_loss.py"
    frozen_file(SRC/"src/quant_mvp/portfolio_auxiliary.py",loss.read_bytes())
    used = [*files, PROTOCOL, OLD, TAPE, TAPE.with_name("eligibility.parquet"),
            *[p/"manifest.json" for p in (TRAIN,VAL,HIST)],
            *[OOF/f"{phase}_B0_scores.{ext}" for phase in ("selector","bce") for ext in ("npz","json")]]
    cfg = cfg_for(FINAL["B0"])
    assert cfg["seed"]==42 and cfg["epochs"]==8 and not cfg.get("portfolio_auxiliary")
    frozen_file(OUT/"base_dev.yaml", yaml.safe_dump(cfg).encode("utf8"))
    expected = dict(inputs={str(p):sha256(p) for p in used},
                    baseline=identity(FINAL["B0"]),
                    source={str(p.relative_to(SRC)):sha256(p) for p in sorted(SRC.rglob("*.py"))})
    manifest = OUT/"input_manifest.json"
    if manifest.exists():
        assert read(manifest)==expected
    else:
        write(manifest,expected)
    return cfg


def targets(frame, long_col="score_long", short_col="score_short"):
    if (long_col,short_col)!=("score_long","score_short"):
        frame=frame.rename(columns={long_col:"score_long",short_col:"score_short"})
    books={}
    for date, group in frame.groupby("date",sort=True):
        names = pick_targets(group,20,10,.5,.5)
        books[date] = tuple(tuple(s for direction,s in names if direction==side) for side in (1,-1))
    return books


def nominal(frame, books):
    indexed = frame.set_index(["date","symbol"])
    outcomes=[]
    for week,(long,short) in books.items():
        selected=indexed.loc[week]
        l=selected.loc[list(long),"long_r"].fillna(0.).sum()/20
        s=-selected.loc[list(short),"short_r"].fillna(0.).sum()/10
        s-=.0835*selected.borrow_days.iloc[0]/365*len(short)/10
        outcomes.append((l,s))
    return np.asarray(outcomes)


def build_labels(config):
    from quant_mvp.hierarchy_data import arrays
    from quant_mvp.financial_return import training_anchors

    path=OUT/"training_portfolios.npz"
    note=OUT/"training_portfolios.json"
    if path.exists() and note.exists():
        assert read(note)["sha256"]==sha256(path)
        return path,read(note)
    data=arrays(config)
    dates=pd.DatetimeIndex(data[6])
    symbols=pd.Index(data[7]).astype(str)
    training=dates[training_anchors(config,data[2],data[4])]
    amount=pd.read_parquet(TRAIN/"weekly.parquet",columns=["date","symbol","amount"])
    index=pd.MultiIndex.from_product([dates,symbols],names=["date","symbol"])
    pay=np.zeros(data[4].shape,np.float32)
    eligible=np.zeros_like(data[4],dtype=bool)
    adj=np.zeros(len(dates),np.float32)
    used=np.zeros(len(dates),bool)
    base_returns=[]
    for phase,run in (("selector",B0_EARLY),("bce",B0_MIDDLE)):
        _,frame,schedule=training_frame(phase)
        run_hash = read(OOF/f"{phase}_B0_scores.json")
        path_in = OOF/f"{phase}_B0_scores.npz"
        assert run_hash["model"]==identity(run) and run_hash["output_sha256"]==sha256(path_in)
        with np.load(path_in) as batch:
            assert list(batch["symbols"])==list(symbols)
            days=pd.DatetimeIndex(schedule.date)
            assert days.strftime("%Y-%m-%d").tolist()==run_hash["dates"]
            source=pd.DataFrame(batch["scores"],index=days,columns=symbols)
        keep=days.intersection(training,sort=False)
        source=source.loc[keep]
        source.index.name,source.columns.name="date","symbol"
        scored=source.stack().rename("score_long").reset_index()
        f=frame.loc[frame.date.isin(keep)].merge(amount,on=["date","symbol"],validate="one_to_one")
        f=f.merge(scored,on=["date","symbol"],how="left",validate="one_to_one")
        f["score_short"]=f.score_long
        chosen=targets(f)
        base_returns.append(pd.DataFrame(nominal(f,chosen),index=keep,columns=["long","short"]))
        rows=f.set_index(["date","symbol"]).reindex(index)
        r=rows.long_r.to_numpy().reshape(pay.shape)
        t=dates.get_indexer(keep)
        a=rows.amount.to_numpy().reshape(pay.shape)[t]
        cash_turnover=pd.DataFrame(a).where(data[4][t] & (a>0)).rank(axis=1,pct=True).to_numpy()
        eligible[t]=cash_turnover>.6
        pay[t]=np.nan_to_num(r[t])
        adj[t]=f.groupby("date").borrow_days.first().reindex(keep)*.0835/365
        used[t]=True
    base=pd.concat(base_returns).sort_index()
    assert base.index.equals(dates[used])
    thresholds=base.quantile(.2)
    raw=(base.lt(thresholds,axis=1)&base.lt(0)).to_numpy()
    weak=np.zeros((len(dates),2),np.float32)
    weak[used]=(raw/raw.mean(axis=0)).astype(np.float32)
    assert np.isfinite(weak).all()
    temp=path.with_suffix(".partial.npz")
    np.savez(temp,dates=dates.to_numpy(dtype="datetime64[ns]"),symbols=symbols.to_numpy(dtype=str),
             active=used,eligible=eligible,returns=pay,borrow=adj,weak=weak)
    temp.replace(path)
    meta=dict(sha256=sha256(path), dates=base.index.strftime("%Y-%m-%d").tolist(),
              baseline_train_weeks=len(training),weak_counts=raw.sum(axis=0).tolist(),
              thresholds=thresholds.to_list(), train_borrow="positive amount top 40 percent; availability proxy")
    write(note,meta)
    return path,meta


def train_score(cfg, training):
    specs={}
    for arm,mode in ARMS.items():
        run=OUT/"runs"/f"research_{arm}_F0_s42_a1"
        config=dict(cfg)
        if mode:
            config.update(portfolio_auxiliary=mode,portfolio_input=str(training),
                          portfolio_input_sha256=sha256(training))
        cfg_file=OUT/f"{arm}.yaml"
        frozen_file(cfg_file,yaml.safe_dump(config).encode("utf8"))
        state("training",arm=arm)
        if (run/"training_state.pt").is_file():
            saved=torch.load(run/"training_state.pt",map_location="cpu",weights_only=True)
            finished=saved["completed_epochs"]==8 and (run/"epoch_8.pt").is_file() and (run/"resources.json").is_file()
            del saved
        else:
            finished=False
        if not finished:
            args=["train","--root",OUT,"--dev-data",TRAIN,"--cfg",cfg_file,"--run",run,"--device","cuda"]
            if (run/"training_state.pt").is_file():
                args+=["--resume"]
            command("run_weekly_architecture.py",*args)
        assert cfg_for(run)==config
        checkpoint=torch.load(run/"training_state.pt",map_location="cpu",weights_only=True)
        assert checkpoint["completed_epochs"]==8
        del checkpoint
        score_dir=OUT/"scores"/arm
        val_path=score_dir/"validation.parquet"
        selection=OUT/"selection"/arm
        lock_path=selection/"lock.json"
        state("locking_validation",arm=arm)
        if not val_path.exists():
            command("score_dataset_standard.py","validation","--run",run,"--snapshot",VAL,
                    "--out",val_path,"--device","cuda")
        if not lock_path.exists():
            command("evaluate_dataset_three_year.py","select","--run",run,"--scores",val_path,
                    "--snapshot",VAL,"--out",selection,"--tape",TAPE,
                    "--eligibility",TAPE.with_name("eligibility.parquet"))
        lock=read(lock_path)
        assert lock["validation_weeks"]==153 and lock["validation_scores_sha256"]==sha256(val_path)
        scoring=dict(lock)
        scoring["epochs"]=sorted(set(lock["epochs"]+[8]))
        scoring["checkpoint_sha256"]=dict(lock["checkpoint_sha256"],**{"8":sha256(run/"epoch_8.pt")})
        frozen_file(selection/"scoring_lock.json",json.dumps(scoring,indent=2).encode("utf8"))
        specs[arm]=(run,val_path,lock,score_dir/"test.parquet",selection/"scoring_lock.json")
    scales={a:read(specs[a][0]/"portfolio_gradient_scale.json") for a in ARMS if ARMS[a]}
    assert scales["MEAN"]["weeks"]==scales["JOINT"]["weeks"]
    np.testing.assert_allclose(scales["MEAN"]["scale"],scales["JOINT"]["scale"],rtol=.001)
    write(OUT/"validation_lock.json",dict(locks={a:sha256(x[4].with_name("lock.json")) for a,x in specs.items()},
                                         calibration=scales))
    for arm,(run,_,_,hist,lock_file) in specs.items():
        state("scoring_history",arm=arm)
        if not hist.exists():
            command("score_dataset_standard.py","test","--run",run,"--snapshot",HIST,
                    "--lock",lock_file,"--out",hist,"--device","cuda")
        meta=read(hist.with_suffix(".json"))
        assert meta["scores_sha256"]==sha256(hist) and meta["lock_sha256"]==sha256(lock_file)
    return specs


def report(specs, training):
    metrics, annual, weeks, positions, conditional, compared, changes = [],[],[],[],[],[],[]
    for phase in ("validation","test"):
        _,frame,schedule=evaluation_frame(phase)
        masks={}
        by_arm={}
        fill=frame.set_index(["date","symbol"])
        if phase=="test":
            old=pd.read_csv(OLD,parse_dates=["date"]).set_index("date").reindex(schedule.date)
            assert old.fixed_5.notna().all()
        for kind in ("locked","epoch8"):
            for arm,(_,val,lock,hist,_) in specs.items():
                state("replaying",phase=phase,edition=kind,arm=arm)
                raw=pd.read_parquet(val if phase=="validation" else hist)
                raw.date=pd.to_datetime(raw.date)
                raw=raw.loc[raw.date.isin(schedule.date)]
                windows=[lock["long_epochs"],lock["short_epochs"]] if kind=="locked" else [[8],[8]]
                src=score_pair(frame,*[fuse_epochs(raw,win) for win in windows],schedule)
                book=targets(src)
                if arm=="B0":
                    baseline=nominal(frame,book)
                    masks[kind]=[(baseline[:,j]<training["thresholds"][j]) & (baseline[:,j]<0) for j in (0,1)]
                    assert all(x.any() for x in masks[kind])
                    control=book
                for d,p in book.items():
                    for k,(side,names) in enumerate(zip(("long","short"),p)):
                        valids=fill.loc[d][f"{side}_entry"]
                        current={s for s in names if valids.at[s]}
                        previous={s for s in control[d][k] if valids.at[s]}
                        changes.append(dict(phase=phase,edition=kind,arm=arm,date=d,side=side,
                                            intended_changed=set(names)!=set(control[d][k]),
                                            filled_changed=current!=previous, filled_new=len(current-previous)))
                        positions.extend(dict(phase=phase,edition=kind,arm=arm,date=d,side=side,
                                              symbol=s,filled=s in current) for s in names)
                shares={"fixed50":dict.fromkeys(schedule.date,.5)}
                if phase=="test" and kind=="locked":
                    shares["frozen_bce"]=dict(zip(schedule.date,old.fixed_5.gt(0).astype(float)))
                for signal,share in shares.items():
                    for fee,borrow in FEES:
                        info=dict(phase=phase,edition=kind,arm=arm,signal=signal,fee=fee,borrow=borrow)
                        w=ledger(frame,schedule,book,share,fee,borrow)
                        np.testing.assert_array_equal(w.date,schedule.date)
                        np.testing.assert_array_equal(w.exit_at.iloc[:-1],w.entry_at.iloc[1:])
                        metrics.append(dict(**info,**summary(w)))
                        annual.extend(dict(**info,year=int(y),**summary(g)) for y,g in w.groupby(w.date.dt.year))
                        if signal=="fixed50":
                            stats=condition(2*w.long_net.to_numpy(),2*w.short_net.to_numpy(),*masks[kind])
                            conditional.append(dict(**info,**stats))
                        weeks.append(w.assign(**info))
                        by_arm[kind,arm,signal,fee]=w
            for signal in (("fixed50","frozen_bce") if phase=="test" and kind=="locked" else ("fixed50",)):
                for fee,_ in FEES:
                    for arm,ref in (("RANK","B0"),("MEAN","B0"),("JOINT","B0"),("JOINT","MEAN")):
                        a,b=[by_arm[kind,x,signal,fee] for x in (arm,ref)]
                        measures=[("net","net",None)]
                        if signal=="fixed50":
                            measures += [("short_on_weak_long","short_net",masks[kind][0]),
                                         ("long_on_weak_short","long_net",masks[kind][1])]
                        for measure,col,mask in measures:
                            delta=(a[col]-b[col]).to_numpy()*(2 if mask is not None else 1)
                            compared.append(dict(phase=phase,edition=kind,signal=signal,fee=fee,
                                                 arm=arm,control=ref,measure=measure,**paired(delta,mask)))
    weekly=pd.concat(weeks,ignore_index=True)
    assert len(weekly)==16*153+24*295
    assert not weekly.duplicated(["phase","edition","arm","signal","fee","date"]).any()
    frames={k:pd.DataFrame(v) for k,v in [("performance",metrics),("yearly",annual),("complementarity",conditional),
                                         ("paired",compared),("membership_changes",changes)]}
    frames["membership_summary"]=frames["membership_changes"].groupby(
        ["phase","edition","arm","side"],as_index=False)[["intended_changed","filled_changed","filled_new"]].sum()
    for name,df in frames.items():
        df.to_csv(OUT/f"{name}.csv",index=False)
    weekly.to_parquet(OUT/"weekly.parquet",index=False)
    pd.DataFrame(positions).to_parquet(OUT/"positions.parquet",index=False)
    return frames


def markdown(frame):
    def row(values):
        return "| " + " | ".join(map(str,values)) + " |"
    return "\n".join([row(frame.columns),row(["---"]*len(frame.columns)),*(row(v) for v in frame.to_numpy())])


def publish(frames, preparation):
    co=frames["complementarity"].query("phase=='test' and edition=='locked' and fee==10").set_index("arm")
    m=frames["performance"].query("phase=='test' and edition=='locked' and fee==10")
    changes=frames["membership_summary"].query("phase=='test' and edition=='locked'")
    table=[]
    for arm in ARMS:
        c=co.loc[arm]
        v=m.loc[m.arm.eq(arm)].set_index("signal")
        d=changes.loc[changes.arm.eq(arm)].set_index("side")
        table.append([arm,int(d.loc["long","filled_changed"]),int(d.loc["short","filled_changed"]),
                      c.short_common_tail_bp,c.long_common_tail_bp,int(c.double_loss),
                      v.loc["fixed50","cagr_pct"],v.loc["fixed50","max_drawdown"]*100,
                      v.loc["frozen_bce","cagr_pct"],v.loc["frozen_bce","max_drawdown"]*100])
    columns=["组","实际多换股周","实际空换股周","同一多弱周空赚 bp","同一空弱周多赚 bp",
             "双亏周","50/50 年化 %","50/50 回撤 %","冻结 BCE 年化 %","冻结 BCE 回撤 %"]
    annual=frames["yearly"].query("phase=='test' and edition=='locked' and fee==10").copy()
    annual["净收益／最大回撤"]=[f"{p:.2f} / {d*100:.2f}" for p,d in zip(annual.net_pct,annual.max_drawdown)]
    years=annual.pivot(index=["arm","signal"],columns="year",values="净收益／最大回撤").reset_index()
    primary=frames["paired"].query("phase=='validation' and edition=='locked' and fee==10 and arm=='JOINT' and control=='MEAN'")
    text=f"""# B0 端到端多空互补四组结果

2026-11-19 批次，Asia/Shanghai。状态 complete。[协议](research_20261119_backbone_complementarity_protocol.md)

固定 seed42、八轮、相同 Q1 数据和 20/10 硬选股。{len(preparation['dates'])} 个共同辅助训练周，父多弱／空弱共 {preparation['weak_counts']} 周。按原规则锁定 153 周验证轮窗后才推理历史。295 周历史截至 2026-10-09 决策周，属于已读历史复检。

## 10 bp 历史结果

实际换股周相对同轮窗规则 B0，按开盘成交代理过滤后的持股集合比较。互补和双亏从固定 50/50 的两腿净贡献计算，两腿各除以自身预算。冻结 BCE 沿用同一旧方向序列。

{markdown(pd.DataFrame(table,columns=columns).round(2))}

## 10 bp 逐年净收益／最大回撤（%）

{markdown(years)}

## 主比较的验证配对

JOINT 减 MEAN，周收益差及 8 周块 95% 区间单位为 bp。

{markdown(primary[['measure','delta_bp','low_bp','high_bp']].round(2))}

[两费档绩效与固定第八轮](../outputs/backbone_complementarity_v1/performance.csv) · [逐年](../outputs/backbone_complementarity_v1/yearly.csv) · [双腿互补](../outputs/backbone_complementarity_v1/complementarity.csv) · [名单差异](../outputs/backbone_complementarity_v1/membership_summary.csv) · [配对](../outputs/backbone_complementarity_v1/paired.csv) · [验证锁](../outputs/backbone_complementarity_v1/validation_lock.json)
"""
    tmp=RESULT.with_suffix(".tmp")
    tmp.write_text(text,encoding="utf8")
    tmp.replace(RESULT)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    self_check()
    if args.self_check:
        return
    with threadpool_limits(limits=4):
        OUT.mkdir(parents=True,exist_ok=True)
        if (OUT/"complete.json").is_file():
            assert all(sha256(Path(p))==v for p,v in read(OUT/"complete.json")["files"].items())
            return
        state("preparing")
        cfg=freeze()
        labels,meta=build_labels(cfg)
        with gpu():
            specs=train_score(cfg,labels)
        frames=report(specs,meta)
        publish(frames,meta)
        outputs=[OUT/f"{k}.csv" for k in frames]+[OUT/"weekly.parquet",OUT/"positions.parquet",
                                                 OUT/"validation_lock.json",RESULT]
        write(OUT/"complete.json",dict(status="complete",files={str(f):sha256(f) for f in outputs}))
        state("complete",report=str(RESULT))


if __name__=="__main__":
    try:
        main()
    except BaseException as exc:
        if OUT.exists() and "--self-check" not in sys.argv:
            state("failed",error=repr(exc))
        raise
