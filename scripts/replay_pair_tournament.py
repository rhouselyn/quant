"""One antisymmetric judge, full graph, Swiss rounds and elimination schedules."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from threadpoolctl import threadpool_limits
import yaml
from replay_tail_rerank import (BOOKS, SIDES, candidates, inputs, attach_features, training_rows,
    scale_rows, model_for, reranked, yearly_stats, run_book, ROOT, STANDARD, TAPE, CATALOG,
    snapshot, phase_proxy, score_members, score_pair, sha256, paired, zscore)


def judge_for(dim):
    net=nn.Sequential(nn.Linear(dim*2,32),nn.GELU(),nn.Linear(32,16),nn.GELU(),nn.Linear(16,1))
    nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
    return net


def pair_delta(net,x,i,j):
    return .5*torch.tanh((net(torch.cat([x[i],x[j]],1))-net(torch.cat([x[j],x[i]],1))).squeeze(-1)/2)


def judge_loss(net,r):
    delta=pair_delta(net,r['x'],r['i'],r['j'])
    q=r['b'][r['i']]-r['b'][r['j']]+delta
    return (r['weight']*F.softplus(-r['y']*q)).mean()+.01*delta.square().mean()


def aggregate(b,edges):
    n=len(b)
    if not edges:return b.copy()
    lap=np.zeros((n,n)); rhs=np.zeros(n)
    for (i,j),delta in edges.items():
        lap[i,i]+=1;lap[j,j]+=1;lap[i,j]-=1;lap[j,i]-=1
        rhs[i]+=delta;rhs[j]-=delta
    w=n/(2*len(edges))
    return b+np.linalg.solve(np.eye(n)+w*lap,w*rhs)


@torch.no_grad()
def schedule_order(pool,side,features,fitted,mode):
    if pool.empty:return pool,dict(unique_pairs=0,repeat_requests=0,rounds=0)
    x,b,_=inputs(pool,side,features)
    # Canonical symbol order makes random brackets independent of dataframe layout.
    perm=np.argsort(pool.symbol.to_numpy());pool=pool.iloc[perm];x=x[perm];b=b[perm]
    n=len(b); names=pool.symbol.to_numpy();edges={}; repeats=0
    if fitted is not None:
        net,center,scale=fitted
        xt=torch.tensor((x-center)/scale,dtype=torch.float32)
    def compare(pairs):
        nonlocal repeats
        unique=[];pending=set()
        for i,j in pairs:
            key=tuple(sorted((int(i),int(j))))
            if key in edges:repeats+=1
            elif key not in pending:
                unique.append(key);pending.add(key)
        if unique:
            i,j=np.array(unique).T
            delta=np.zeros(len(unique)) if fitted is None else pair_delta(net,xt,i,j).numpy()
            assert np.isfinite(delta).all() and np.max(abs(delta))<=.500001
            edges.update(zip(unique,map(float,delta)))
    def ranked(ids,u):return sorted(ids,key=lambda i:(-u[i],names[i]))
    rng=np.random.default_rng(42);u=b.copy();rounds=0;level=np.zeros(n)
    if mode=='full':
        compare(zip(*np.triu_indices(n,1)));u=aggregate(b,edges);rounds=1
    elif mode=='swiss6':
        byes=np.zeros(n,int)
        for r in range(6):
            ids=list(rng.permutation(n)) if r==0 else ranked(range(n),u)
            if len(ids)%2:
                bye=min(ids,key=lambda i:(byes[i],-ids.index(i)))
                ids.remove(bye);byes[bye]+=1
            pairs=[]
            while ids:
                i=ids.pop(0)
                pos=next((k for k,j in enumerate(ids) if tuple(sorted((i,j))) not in edges),0)
                pairs.append((i,ids.pop(pos)))
            compare(pairs);u=aggregate(b,edges);rounds+=1
    elif mode=='elimination':
        alive=list(range(n));k=min(SIDES[side][1],n)
        for size,fraction in ((5,.4),(4,.5)):
            if len(alive)<=k:break
            ids=list(rng.permutation(alive));survivors=[]
            for start in range(0,len(ids),size):
                group=ids[start:start+size]
                compare((group[i],group[j]) for i in range(len(group)) for j in range(i+1,len(group)))
                # Group scores use only this group's current matches and baseline.
                local={}
                for ai,i in enumerate(group):
                    for aj,j in enumerate(group):
                        if ai<aj:local[ai,aj]=edges[tuple(sorted((i,j)))]*(1 if i<j else -1)
                gu=b.copy();gu[group]=aggregate(b[group],local)
                survivors+=ranked(group,gu)[:int(np.ceil(fraction*len(group)))]
            u=aggregate(b,edges)
            if len(survivors)<k:
                survivors+=ranked(set(alive)-set(survivors),u)[:k-len(survivors)]
            rounds+=1;level[survivors]=rounds;alive=survivors
        u=aggregate(b,edges)
    else:raise ValueError(mode)
    order=sorted(range(n),key=lambda i:(-level[i],-u[i],names[i]))
    return pool.iloc[order],dict(unique_pairs=len(edges),repeat_requests=repeats,rounds=rounds)


def tournament_frame(source,features,fitted,book,mode,counts=None,phase=None):
    frames=[]
    for day,frame in source.groupby('date',sort=True):
        frame=frame.copy()
        long,lc=schedule_order(candidates(frame,'long'),'long',features,fitted.get('long'),mode)
        short,sc=schedule_order(candidates(frame,'short',long.symbol.head(BOOKS[book][0])),
                                'short',features,fitted.get('short'),mode)
        if counts is not None:
            for side,c in [('long',lc),('short',sc)]:
                counts.append(dict(phase=phase,date=day,book=book,mode=mode,zero=not bool(fitted),side=side,**c))
        valid=np.isfinite(frame.score_long)&np.isfinite(frame.score_short)
        for side,pool in [('long',long),('short',short)]:
            col='score_'+side
            outsiders=frame.loc[valid&~frame.symbol.isin(pool.symbol)].sort_values([col,'symbol'],ascending=[side=='short',True])
            names=list(pool.symbol)+list(outsiders.symbol)
            ranks=pd.Series(np.arange(len(names),dtype=float),index=names)
            frame.loc[valid,col]=frame.loc[valid,'symbol'].map(ranks)*(1 if side=='short' else -1)
        frames.append(frame)
    return pd.concat(frames,ignore_index=True)


def self_check():
    torch.manual_seed(42);x=torch.randn(9,4);net=judge_for(4);i=torch.tensor([0,1,2]);j=torch.tensor([3,4,5])
    r=dict(x=x,b=torch.arange(9)/9,i=i,j=j,y=torch.ones(3),weight=torch.ones(3))
    judge_loss(net,r).backward();assert net[-1].weight.grad.abs().sum()>0
    with torch.no_grad():net[-1].weight.normal_()
    assert torch.allclose(pair_delta(net,x,i,j),-pair_delta(net,x,j,i))
    b=np.arange(8)/8;u=aggregate(b,{(i,j):.1*(i-j) for i in range(8) for j in range(i+1,8)})
    assert np.isfinite(u).all() and abs((u-b).sum())<1e-10
    for n in [0,1,3,9,20,50,100]:
        pool=pd.DataFrame(dict(symbol=[f's{i:03}' for i in range(n)],score_long=np.arange(n)/max(n,1),
                                score_short=np.arange(n)/max(n,1),f=np.arange(n)))
        pool=pool.sort_values('score_long',ascending=False)
        for mode in ['full','swiss6','elimination']:
            ordered,c=schedule_order(pool,'long',['f'],None,mode)
            assert len(ordered)==n and ordered.symbol.is_unique
            shuffled,_=schedule_order(pool.sample(frac=1,random_state=2),'long',['f'],None,mode)
            assert list(ordered.symbol)==list(shuffled.symbol)
            if mode!='elimination':assert list(ordered.symbol)==list(pool.symbol)
            if mode=='full':assert c['unique_pairs']==n*(n-1)//2
    print('self-check passed: antisymmetry, gradient, graph, zero full/Swiss, order invariance, small/odd pools',flush=True)


def main(args):
    self_check()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=args.resume_replay)
    if args.resume_replay:
        old_lock=json.loads((out/"validation_lock.json").read_text())
        assert sha256(out/"heads.pt")==old_lock["heads_sha256"]
        for path,digest in old_lock["input_hashes"].items():
            assert sha256(Path(path))==digest, path
    inputs_hash = {str(p): sha256(p) for p in (args.train_source, args.train_weekly, Path(__file__))}
    (out/"input_manifest.json").write_text(json.dumps(inputs_hash, indent=2), encoding="utf-8")
    record = next(r for r in json.loads(CATALOG.read_text(encoding="utf-8"))["members"] if r["arm"] == "B0")
    paths = [Path(record[k]) for k in ("run", "validation_scores", "lock", "test_scores")]
    cfg = yaml.safe_load((paths[0]/"config.yaml").read_text(encoding="utf-8"))
    features = cfg["feature_names"]
    train = attach_features(pd.read_parquet(args.train_source), args.train_weekly, features)
    for column in ("score_long", "score_short"):
        train[column] = train.groupby("date")[column].transform(zscore)
    dirs = [STANDARD/"snapshots"/p for p in ("validation", "history")]
    manifests = [snapshot(d) for d in dirs]
    proxies = [phase_proxy(d, m, TAPE, TAPE.with_name("eligibility.parquet"), phase=p)
               for d, m, p in zip(dirs, manifests, ("validation", "test"))]
    members, hashes = score_members([(*paths, record)], *manifests, TAPE, proxies[0][2])
    _, scores = next(iter(members.values()))
    sources = {}
    frame, schedule, _ = proxies[0]
    sources["validation"] = attach_features(score_pair(frame, scores["validation"]["long"], scores["validation"]["short"], schedule),
                                             dirs[0]/"weekly.parquet", features)
    vschedule = proxies[0][1]
    for book, spec in BOOKS.items():
        base, _ = run_book(sources["validation"], vschedule, spec, 10, .0835)
        for mode in ("full", "swiss6"):
            zero, _ = run_book(tournament_frame(sources["validation"], features, {}, book, mode), vschedule, spec, 10, .0835)
            np.testing.assert_allclose(base.net, zero.net, rtol=0, atol=1e-12)
    if args.resume_replay:
        saved_heads=torch.load(out/"heads.pt",weights_only=True)
        selected={"judge":{}}
        for side,data in saved_heads["judge"].items():
            model=judge_for(len(data["center"]))
            model.load_state_dict(data["state"])
            selected["judge"][side]=(model.eval(),data["center"].numpy(),data["scale"].numpy())
    else:
        selected, selections, traces = {}, [], []
        for kind in ("judge",):
            selected[kind] = {}
            for side in SIDES:
                raw_rows = training_rows(train, features, side)
                center, scale, rows = scale_rows(raw_rows)
                torch.manual_seed(42)
                model = judge_for(len(center))
                opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
                best, state = -np.inf, None
                book = "L20" if side == "long" else "S10"
                for epoch in range(1, 13):
                    model.train()
                    losses = []
                    for ix in torch.randperm(len(rows)).tolist():
                        loss = judge_loss(model, rows[ix])
                        assert torch.isfinite(loss)
                        opt.zero_grad(); loss.backward(); opt.step()
                        losses.append(float(loss.detach()))
                    model.eval()
                    torch.save(dict(state=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch, center=torch.tensor(center), scale=torch.tensor(scale), rng=torch.get_rng_state()), out/f"{side}_epoch_{epoch}.pt")
                    frame = tournament_frame(sources["validation"], features, {side: (model, center, scale)}, book, "full")
                    ledger, _ = run_book(frame, vschedule, BOOKS[book], 10, .0835)
                    stat = yearly_stats(ledger)
                    traces.append(dict(kind=kind, side=side, epoch=epoch, train_loss=np.mean(losses),
                                       train_weeks=len(rows), validation_sharpe=stat["sharpe"]))
                    if stat["sharpe"] > best:
                        best, state, best_epoch = stat["sharpe"], copy.deepcopy(model.state_dict()), epoch
                    print(f"{kind}/{side} epoch={epoch} loss={np.mean(losses):.6g} val_sharpe={stat['sharpe']:.4f}", flush=True)
                torch.save(dict(state=state, center=torch.tensor(center), scale=torch.tensor(scale), epoch=best_epoch), out/f"selected_{side}.pt")
                model.load_state_dict(state)
                selected[kind][side] = (model, center, scale)
                selections.append(dict(kind=kind, side=side, epoch=best_epoch, validation_sharpe=best,
                                       train_weeks=len(rows), first_train=str(raw_rows[0]["date"]), last_train=str(raw_rows[-1]["date"])))
        checkpoint = {kind: {side: dict(state=model.state_dict(), center=torch.tensor(center), scale=torch.tensor(scale))
                            for side, (model, center, scale) in heads.items()} for kind, heads in selected.items()}
        torch.save(checkpoint, out/"heads.pt")
        inputs_hash[str(paths[2])] = sha256(paths[2])
        (out/"validation_lock.json").write_text(json.dumps(dict(selections=selections, input_hashes=inputs_hash,
            baseline_hashes=hashes, heads_sha256=sha256(out/"heads.pt"), pair_rho=.5, graph_lambda=1., graph_weight="n/(2*edges)", epochs=12, seed=42), indent=2), encoding="utf-8")
        pd.DataFrame(traces).to_csv(out/"training.csv", index=False)
    frame, schedule, _ = proxies[1]
    sources["test"] = attach_features(score_pair(frame, scores["test"]["long"], scores["test"]["short"], schedule),
                                       dirs[1]/"weekly.parquet", features)
    stats, years, weeks, pairs = [], [], [], []
    archive = pd.read_parquet(ROOT/"outputs/tail_rerank_v1/report/weekly.parquet")
    saved = torch.load(ROOT/"outputs/tail_rerank_v1/report/heads.pt", weights_only=True)
    linear = {}
    for side, data in saved["linear"].items():
        model = model_for("linear", len(data["center"]))
        model.load_state_dict(data["state"])
        linear[side] = (model.eval(), data["center"].numpy(), data["scale"].numpy())
    counts = []
    for phase, (_, schedule, _) in zip(("validation", "test"), proxies):
        source = sources[phase]
        for book, spec in BOOKS.items():
            frames = {"b0": source, "linear": reranked(source, features, linear, book)}
            for mode in ("full", "swiss6", "elimination"):
                frames[mode] = tournament_frame(source, features, selected["judge"], book, mode, counts, phase)
            frames["elimination_zero"] = tournament_frame(source, features, {}, book, "elimination", counts, phase)
            for fee, borrow in ((10, .0835), (30, .12)):
                ledgers = {}
                for arm, frame in frames.items():
                    ledger, _ = run_book(frame, schedule, spec, fee, borrow)
                    if arm in ("b0", "linear"):
                        ref = archive.query("phase==@phase and book==@book and arm==@arm and trade_bps==@fee")
                        np.testing.assert_array_equal(ledger.date, ref.date)
                        np.testing.assert_allclose(ledger.net, ref.net, rtol=0, atol=1e-12)
                    case = dict(phase=phase, book=book, arm=arm, trade_bps=fee, borrow_annual=borrow)
                    ledgers[arm] = ledger
                    stats.append(dict(**case, **yearly_stats(ledger)))
                    weeks.append(ledger.assign(**case))
                    for year, group in ledger.groupby(ledger.date.dt.year):
                        years.append(dict(**case, year=int(year), partial_year=int(year)==2026, **yearly_stats(group)))
                for arm in ("full", "swiss6", "elimination", "elimination_zero"):
                    for control in ("b0", "linear", "full"):
                        if arm != control:
                            pairs.append(dict(phase=phase, book=book, arm=arm, control=control, trade_bps=fee,
                                **paired(ledgers[arm].net.to_numpy(), ledgers[control].net.to_numpy())))
        print(f"{phase}: replay complete", flush=True)
    for name, rows in (("metrics", stats), ("yearly", years), ("paired", pairs)):
        pd.DataFrame(rows).to_csv(out/f"{name}.csv", index=False)
    pd.DataFrame(counts).to_csv(out/"comparisons.csv", index=False)
    pd.concat(weeks, ignore_index=True).to_parquet(out/"weekly.parquet", index=False)
    (out/"complete.json").write_text(json.dumps(dict(status="complete", rows=len(pd.concat(weeks)),
        lock_sha256=sha256(out/"validation_lock.json")), indent=2), encoding="utf-8")


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train-source',type=Path,default=ROOT/'outputs/tail_rerank_v1/oof_source.parquet')
    p.add_argument('--train-weekly',type=Path,default=ROOT/'outputs/dataset_v2/snapshots/BQ_F0_r2/weekly.parquet')
    p.add_argument('--out',type=Path,default=ROOT/'outputs/pair_tournament_v1/report')
    p.add_argument('--self-check',action='store_true')
    p.add_argument('--resume-replay',action='store_true')
    args=p.parse_args();torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        self_check() if args.self_check else main(args)
