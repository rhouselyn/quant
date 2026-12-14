"""Assemble the pre-trade input, replay independently, then check all six strategies."""
from pathlib import Path
import csv
from dataclasses import asdict
import json
import sys

import numpy as np
import pandas as pd

import brier_decision as head
import independent_study as study
import root_strategy as policy
from hybrid_persistent import O,OUT,ROOT,publish,read,save,sha

fixed,book,prior = study.fixed,study.book,study.trained
PROTOCOL = ROOT/'docs/research_20261214_root_kit_protocol.md'
ARCH = ROOT/'docs/evidence'
MATCH = ARCH/'20261214_matched_loss'
PORT = ARCH/'20261214_matched_portfolio'
TERMS = ARCH/'20261214_bce_transfer'
SEEDS = head.MEMBERS
PHASES = dict(validation=153,test=295)


def inputs():
    resources = prior.inputs()
    for loc,items in [(study.CONTROL,[f'{p}_observations.jsonl' for p in ('validation','continuous')]),
                      (TERMS,['baskets.csv']),
                      (MATCH,[f'fit_{s}.json' for s in SEEDS]),
                      (PORT,[])]:
        h = read(loc/'archive.json')
        resources.append(loc/'archive.json')
        for name in ['summary.json','manifest.json','receipts.json',*items]:
            assert sha(loc/name)==h[name]
            resources.append(loc/name)
        if loc in (MATCH,PORT):
            src = O/(loc.name[9:]+'_v1')/read(loc/'manifest.json')['attempt']
            assert sha(src/'summary.json')==h['summary.json']
            files = [src/f'{p}_{name}.parquet' for p in PHASES for name in ('scenarios','intents','allocation')]
            resources += book.locked(src/'summary.json',*files)
    assert read(MATCH/'summary.json')['primary']==read(PORT/'summary.json')['head']=='ROOT'
    resources.extend([ROOT/'docs/research_20261214_matched_loss_results.md',
                      ROOT/'docs/research_20261214_matched_portfolio_corrected_results.md'])
    return resources


def prepare():
    inputs()
    directory = OUT/'weights'
    directory.mkdir(exist_ok=True)
    digests = {}
    for s in SEEDS:
        raw = read(MATCH/f'fit_{s}.json')['ROOT']
        obj = {k:raw[k] for k in ['seed','chosen','objective','arm','center','scale','params']}
        p = directory/f's{s}.json'
        save(p,obj)
        digests[p.name] = sha(p)
    save(directory/'index.json',digests)
    assert set(policy.load_models(directory))==set(SEEDS)
    save(OUT/'ready.json',dict(head='ROOT',arms=list(policy.ARMS),weights=digests))


def snapshot(phase):
    source = 'validation' if phase=='validation' else 'continuous'
    raw = head.locked(study.CONTROL,f'{source}_observations.jsonl').splitlines()[:PHASES[phase]]
    obs = [study.policy.Market.pretrade(json.loads(line)) for line in raw]
    assert len(obs)==PHASES[phase] and all((obs[j].date<obs[j+1].date) for j in range(len(obs)-1))
    for row,line in zip(obs,raw,strict=True):
        item = json.loads(line)
        item['old_long'] = not item.pop('old_long')
        assert study.policy.Market.pretrade(item)==row
    baskets = {r['date']:r['longs'].split('|')+r['shorts'].split('|')
               for r in csv.DictReader(head.locked(TERMS,'baskets.csv').splitlines())}
    prices = study.stress.close_panel(pd.Timestamp(obs[0].date),pd.Timestamp(obs[-1].date))
    shocks = study.losses(obs,prices)
    calendar = [str(x.date()) for x in prices.index]
    days = pd.DatetimeIndex([a.date for a in obs if a.active])
    assert len(days)==(140 if phase=='validation' else 295)
    arrays = {f'x{s}':prior.current(phase,s,days).numpy() for s in SEEDS}
    schedule = []
    for a in obs:
        if not a.active:
            schedule.append(dict(market=dict(active=False,date=a.date),features=None,shock=None))
            continue
        end = calendar.index(shocks[a.date]['through'])+1
        sessions = calendar[end-272:end]
        assert len(sessions)==272 and sessions[-1]<=a.date
        schedule.append(dict(market=asdict(a),features=dict(symbols=baskets[a.date]),
                             shock=dict(**shocks[a.date],sessions=sessions)))
    assert all('old_long' not in x['market'] for x in schedule)
    path = OUT/f'{phase}.npz'
    tmp = path.with_suffix('.temp.npz')
    encoded = json.dumps(schedule,separators=(',',':'),allow_nan=False).encode()
    np.savez_compressed(tmp,observations=np.frombuffer(encoded,dtype=np.uint8),**arrays)
    tmp.replace(path)
    save(OUT/f'{phase}_inputs.json',dict(sha=sha(path),days=len(obs),active=len(days)))
    print(phase,len(obs),'pretrade inputs',flush=True)


def cases(phase):
    loc = OUT/f'{phase}.npz'
    assert sha(loc)==read(OUT/f'{phase}_inputs.json')['sha']
    with np.load(loc,allow_pickle=False) as arr:
        schedule = json.loads(arr['observations'].tobytes())
        x = {s:arr[f'x{s}'] for s in SEEDS}
    i = 0
    for row in schedule:
        if row['market']['active']:
            row['features'].update({f'x{s}':x[s][i].tolist() for s in SEEDS})
            i += 1
        yield dict(version=policy.VERSION,**row)
    assert all(len(v)==i for v in x.values())


def replay(phase):
    models = policy.load_models(OUT/'weights')
    status = None
    examples = {}
    previous = ''
    lines = []
    count = 0
    resumed = set()
    for j,obj in enumerate(cases(phase)):
        item = dict(**obj,previous=status)
        data = policy.step(item,models)
        day = data['date']
        assert day>previous and data['active']==item['market']['active']
        previous = day
        if j in (0,56,PHASES[phase]-1):
            assert data==policy.step(json.loads(json.dumps(item)),policy.load_models(OUT/'weights'))
            resumed.add(j)
        status = data['next_state']
        if data['active']:
            count += 1
            examples.setdefault('first_'+phase,item)
            if phase=='test' and data['facts']['protect']['XVOTE']>data['facts']['floor']+1.e-12:
                examples.setdefault('extra_vote',item)
        lines.append(json.dumps(data,allow_nan=False,separators=(',',':')))
        if j%50==0:
            print(phase,j,len(data['targets']),flush=True)
    assert resumed=={0,56,PHASES[phase]-1}
    assert len(lines)==PHASES[phase] and count==(140 if phase=='validation' else 295)
    assert len(examples)==(1 if phase=='validation' else 2)
    files = {}
    for name,obj in examples.items():
        p = OUT/f'{name}.json'
        save(p,obj)
        files[p.name] = sha(p)
    path = OUT/f'{phase}_replay.jsonl'
    tmp = path.with_suffix('.writing')
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    tmp.replace(path)
    files[path.name] = sha(path)
    save(OUT/f'{phase}_sealed.json',dict(files=files,active=count))

def compare(phase):
    for name,h in read(OUT/f'{phase}_sealed.json')['files'].items():
        assert sha(OUT/name)==h
    replayed = [json.loads(s) for s in (OUT/f'{phase}_replay.jsonl').read_text(encoding='utf8').splitlines()]
    originals = {}
    control = {}
    for loc in (MATCH,PORT):
        src = O/(loc.name[9:]+'_v1')/read(loc/'manifest.json')['attempt']
        intent = pd.read_parquet(src/f'{phase}_intents.parquet')
        names = ['ROOT'] if loc==MATCH else list(policy.ARMS[1:])
        assert set(names)<=set(intent.arm)
        d = intent[intent.arm.isin(names)&intent.target.gt(0.)]
        for (day,k),g in d.groupby(['date','arm']):
            q = {(int(a.side),str(a.symbol)):a.target for a in g.itertuples()}
            assert len(q)==len(g)
            originals[str(day.date()),k] = q
        if loc==MATCH:
            scores = pd.read_parquet(src/f'{phase}_scenarios.parquet')
            for s in scores[scores.arm=='ROOT'].itertuples():
                control[str(s.date.date())] = [getattr(s,f'score_{seed}') for seed in SEEDS]
    rows = []
    total = 0
    refstate = {}
    for req,r in zip(cases(phase),replayed,strict=True):
        day = r['date']
        assert day==req['market']['date']
        z = r['decision']
        score,err,reference = 0.,0.,None
        if r['active']:
            snapshot = study.policy.Market.pretrade(req['market'])
            exact = control.pop(day)
            reference,refstate = study.policy.targets(snapshot,exact,req['shock'],refstate)
            assert (sum(exact)>0)==z['choose_long']
            score = max(abs(actual['score']-observed) for actual,observed in zip(z['heads'],exact,strict=True))
            err = abs(sum(t['contribution'] for t in z['tokens'])+z['reference']-z['score'])
            assert score<4.e-6 and err<3.e-9
        else:
            assert z is None and all(not v for v in r['targets'].values())
            refstate = {}
        for arm in policy.ARMS:
            expected = originals.pop((day,arm),{})
            got = policy.positions(r['targets'][arm])
            assert got.keys()==expected.keys(), (day,arm)
            maximum = max((abs(w-expected[k]) for k,w in got.items()),default=0.)
            assert maximum<=(2.e-6 if arm=='XVOTE' else 1.e-12),(day,arm,maximum)
            extra = 0.
            if reference is not None and arm!='ROOT':
                ref = reference[arm][0]
                assert ref.keys()==got.keys()
                extra = max(abs(w-expected[k]) for k,w in ref.items())
                assert extra<1.e-12
            total += len(got)
            rows.append(dict(date=day,arm=arm,active=r['active'],orders=len(got),score_error=score,
                         reconstruction=err,weight_error=maximum,control_error=extra,
                         long=sum(v for (s,_),v in got.items() if s==1),
                         short=sum(v for (s,_),v in got.items() if s==-1)))
    assert not originals and not control and len(rows)==6*PHASES[phase]
    save(OUT/f'{phase}_review.parquet',pd.DataFrame(rows))
    print('aligned',phase,total,'positions',flush=True)


def report():
    report = {}
    files = {}
    for phase in PHASES:
        q = pd.read_parquet(OUT/f'{phase}_review.parquet')
        g = q[q.active]
        assert len(g)==6*read(OUT/f'{phase}_sealed.json')['active']
        report[phase] = dict(total=len(q),active=len(g),orders=int(g.orders.sum()),
                        score=float(g.score_error.max()),terms=float(g.reconstruction.max()),
                        weights=g.groupby('arm').weight_error.max().to_dict(),ref=float(g.control_error.max()))
    for p in [*OUT.iterdir(),*(OUT/'weights').glob('*.json')]:
        if p.is_file() and p.suffix in ('.npz','.json','.jsonl','.parquet') and p.stem not in ('jobs','manifest','summary'):
            files[str(p.relative_to(OUT))] = sha(p)
    save(OUT/'summary.json',dict(reports=report,files=files))
    print('all registered decisions reconciled',flush=True)


if __name__=='__main__':
    step = sys.argv[1]
    if step=='publish':
        steps = dict(preflight=['ready.json','weights/index.json',*[f'weights/s{s}.json' for s in SEEDS]])
        for phase in PHASES:
            steps[f'inputs_{phase}'] = [f'{phase}.npz',f'{phase}_inputs.json']
        for phase in PHASES:
            steps[f'replay_{phase}'] = [f'{phase}_sealed.json',f'{phase}_replay.jsonl',f'first_{phase}.json']
        steps['replay_test'].append('extra_vote.json')
        for phase in PHASES:
            steps[f'check_{phase}'] = [f'{phase}_review.parquet']
        steps['report'] = ['summary.json']
        modules = (*study.MODULES,study,head,policy)
        needs = [*fixed.NEEDS,'matched_loss_a001_report','matched_portfolio_a001_report',
                 'bce_transfer_a001_report','policy_rebuild_a001_report']
        publish(Path(__file__),sys.argv[2],inputs,steps,needs,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(m.__file__) for m in modules])
    elif '_' in step:
        action,which = step.split('_')
        dict(inputs=snapshot,replay=replay,check=compare)[action](which)
    else:
        dict(preflight=prepare,report=report)[step]()
