"""Delay a direction switch only if deleting one input name can reverse the basket signal."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import direction_trial as trial
import root_fragility as fragile
from hybrid_persistent import OUT, ROOT, publish, read, save, sha

control, book, fixed, c = trial.control, trial.book, trial.fixed, trial.c
STEPS, SEEDS = control.PATHS, control.SEEDS
PARENTS = dict(DELAY='SPLIT',HALFSTEP='SPLIT',FDELAY='FLAT',FHALFSTEP='FLAT')
PROTOCOL = ROOT/'docs/research_20261214_sign_delay_protocol.md'


def inputs():
    src = control.inputs()
    for k,f in [('root_steps','members'),('plain_kit','panel')]:
        src += trial.audit.signed(k,[f'{p}_{f}.parquet' for p in fixed.PHASES])
    return src+[ROOT/'tests/test_sign_delay.py',ROOT/'docs/research_20261214_fragile_root_results.md',
                ROOT/'docs/research_20261214_path_average_results.md']


def memory(active,side,sensitive):
    """Use a prior stable vote only during a live, contiguous block of decisions."""
    previous = -1
    out = []
    for live,up,weak in zip(active,side,sensitive,strict=True):
        if not live:
            previous = -1
        out.append((previous,bool(live and weak and previous>=0 and previous!=int(up))))
        if live and not weak:
            previous = int(up)
    return out


def exposure(active,side,weak,up,down,half):
    pairs = memory(active,side,weak)
    shift = np.array([move for _,move in pairs])
    raw = np.where(side,up,down)
    delayed = (up+down)*.5 if half else np.where(side,down,up)
    target = np.where(active,np.where(shift,delayed,raw),0.)
    return np.array([prior for prior,_ in pairs]),shift,target


def projected(net,x):
    """Evaluate all 51 scenarios from the original per-name projections."""
    v = net.proj(x)
    a,b = v[:,:40],v[:,40:]
    base = net.pooled(v)
    group = base[:,None,:,:].expand(-1,51,-1,-1).clone()
    group[:,1:41,0] = (a.sum(1,keepdim=True)-a)/39.
    group[:,41:,1] = (b.sum(1,keepdim=True)-b)/9.
    # Keep the exact same numerical path as the 300 archived complete predictions.
    z = net.readout(group.reshape(-1,2,32)).reshape(len(x),51)
    z[:,0] = net.readout(base)
    return z


@torch.inference_mode()
def flat_flags(phase,panel,features):
    dates = panel.index[panel.active]
    old = pd.read_parquet(STEPS/f'{phase}_members.parquet',columns=['date','active','scores'])
    prior = pd.read_parquet(STEPS/f'{phase}_scenarios.parquet',filters=[('arm','=','FLAT')])
    assert pd.DatetimeIndex(old.date[old.active]).equals(dates) and pd.DatetimeIndex(prior.date).equals(dates)
    snapshots = np.stack(old.scores[old.active].map(json.loads))
    assert snapshots.shape==(len(dates),300)
    scores = np.zeros((len(dates),51))
    alternate = np.zeros_like(scores)
    distance = 0.
    net = control.trainer.LegPool().eval()
    alt = control.trainer.LegPool().double().eval()
    for j,s in enumerate(SEEDS):
        spec = read(STEPS/f'fit_{s}.json')
        x = (torch.as_tensor(features[s])-torch.tensor(spec['center']))/torch.tensor(spec['scale'])
        for i,r in enumerate(spec['trace']):
            p = STEPS/'steps'/f'{s}_{i+1:03d}.pt'
            assert sha(p)==r['sha']
            q = torch.load(p,map_location='cpu',weights_only=True)
            assert q['key'][:3]==[s,'ROOT',473] and q['step']==i+1
            net.load_state_dict(q['model'])
            alt.load_state_dict(q['model'])
            z = projected(net,x).numpy()
            dz = projected(alt,x.double()).numpy()
            np.testing.assert_array_equal(z[:,0],snapshots[:,j*100+i])
            scores += z
            alternate += dz
            distance = max(distance,float(np.max(np.abs(z-dz))))
    scores /= 300.
    alternate /= 300.
    assert np.isfinite(scores).all() and np.isfinite(alternate).all()
    np.testing.assert_array_equal(scores>0.,alternate>0.)
    np.testing.assert_allclose(scores[:,0],prior.score,atol=1.e-12,rtol=0.)
    np.testing.assert_array_equal(scores[:,0]>0.,prior.main_long)
    flags = (scores[:,1:]>0.)!=(scores[:,:1]>0.)
    print('omit',len(dates)*50,'float64 max individual gap',distance,flush=True)
    return pd.DataFrame(dict(score=scores[:,0],main_long=scores[:,0]>0.,flips=flags.sum(1),
                         omit_low=scores[:,1:].min(1),omit_high=scores[:,1:].max(1),
                         min_abs=np.abs(scores).min(1),fp_error=np.max(np.abs(scores-alternate),axis=1)),index=dates)


def design(phase,arms):
    panel,roster,x = c.decode(phase)
    active = panel.active.to_numpy()
    up,down = panel.up.to_numpy(),panel.down.to_numpy()
    frames,plans,flags = [],[],{}
    if 'SPLIT' in {PARENTS[k] for k in arms}:
        flags['SPLIT'] = fragile.flags(phase,panel)[['score','main_long','flips']]
    if 'FLAT' in {PARENTS[k] for k in arms}:
        flags['FLAT'] = flat_flags(phase,panel,x)
    for k in arms:
        f = flags[PARENTS[k]].copy()
        side = f.main_long.reindex(panel.index,fill_value=False).to_numpy()
        weak = f.flips.gt(0).reindex(panel.index,fill_value=False).to_numpy()
        half = k.endswith('HALFSTEP')
        prior,shift,target = exposure(active,side,weak,up,down,half)
        for stop in range(1,len(active)+1):
            args = [a[:stop] for a in (active,side,weak,up,down)]
            for v,expect in zip(exposure(*args,half),(prior,shift,target),strict=True):
                np.testing.assert_array_equal(v,expect[:stop])
        assert (target>=0.).all() and (target<=1.).all()
        raw = np.where(side,up,down)
        assert np.array_equal(np.abs(target-raw)>1.e-12,shift)
        f['prior_stable'] = prior[active]
        f['intervention'] = shift[active]
        f['long_target'] = target[active]
        f['unmodified'] = raw[active]
        f['arm'] = k
        f['parent'] = PARENTS[k]
        frames.append(f.rename_axis('date').reset_index())
        plans.append(book.decision(k,panel.active,target,'tail'))
    return trial.assemble(phase,panel,roster,plans,frames)


def preflight():
    paths = inputs()
    torch.manual_seed(7793)
    with torch.inference_mode():
        net = control.trainer.LegPool().double().eval()
        x = torch.randn((3,50,129),dtype=torch.float64)
        z = projected(net,x)
        direct = [net(x)]
        for i in range(50):
            v = torch.cat((x[:,:i],x[:,i+1:]),dim=1)
            t = 39 if i<40 else 40
            direct.append(net.readout(net.proj(torch.stack((v[:,:t].mean(1),v[:,t:].mean(1)),1))))
        torch.testing.assert_close(z,torch.stack(direct,1),rtol=0,atol=1.e-12)
    for name in PARENTS:
        a,b,w = [np.array(x,dtype=bool) for x in ([1,1,0,1,1],[0,1,0,0,1],[0,1,0,1,1])]
        _,shift,t = exposure(a,b,w,np.full(5,.8),np.full(5,.2),name.endswith('HALFSTEP'))
        np.testing.assert_array_equal(shift,[0,1,0,0,0])
        np.testing.assert_allclose(t,[.2,.5 if name.endswith('HALFSTEP') else .2,0.,.2,.8])
    save(OUT/'ready.json',dict(parents=PARENTS,inputs=len(paths),omissions=50,reset=True))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        stages = dict(preflight=['ready.json'],**trial.stages())
        needs = fixed.NEEDS+[read(trial.audit.run(k)/'jobs.json')[-1]['id'] for k in
                             ('root_steps','root_kit','plain_guard','plain_kit','path_average','fragile_root')]
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,protocol=PROTOCOL,
                deps=trial.deps()+[Path(fragile.__file__)])
    elif cmd=='preflight':
        preflight()
    else:
        trial.Trial(PARENTS,design).run(cmd)
