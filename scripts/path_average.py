"""Full-path compression with no validation score, target, or ensemble seed mixing."""
import numpy as np
import torch


def average(states):
    if len(states)!=100 or not states[0]:
        raise ValueError('a complete 100-step trajectory is required')
    out = {}
    worst = 0.
    for key in states[0]:
        terms = []
        for state in states:
            if state.keys()!=states[0].keys():
                raise ValueError('parameter names disagree')
            w = state[key]
            if not torch.is_floating_point(w) or w.shape!=states[0][key].shape or not torch.isfinite(w).all():
                raise ValueError('incompatible model parameters')
            terms.append(w.detach().to(device='cpu',dtype=torch.float64))
        f = torch.stack(terms).mean(0).numpy()
        # Independent accumulation order in arrays of ten, in reverse step order.
        other = np.add.reduce([np.add.reduce([u.numpy() for u in terms[i:i+10][::-1]])
                               for i in range(90,-1,-10)])/100.
        gap = float(np.max(np.abs(f-other)))
        if not np.isfinite(f).all() or not np.isfinite(other).all() or gap>=1.e-12:
            raise ArithmeticError(key)
        out[key] = f.tolist()
        worst = max(worst,gap)
    return out,worst


def difference(x,y):
    return dict(annual_pp=100.*(x['cagr']-y['cagr']),bp=x['bp']-y['bp'],sharpe=x['sharpe']-y['sharpe'],
                week_saved_pp=100.*(y['dd']-x['dd']),mark_saved_pp=100.*(y['mark']-x['mark']))


def inside(d):
    return all(d[k]>=-limit-1.e-10 for k,limit in
               dict(annual_pp=1.,bp=1.,sharpe=.03,week_saved_pp=1.,mark_saved_pp=1.).items())


def judge(a,b,match,segments):
    d = difference(a,b)
    beat = match is None or a['bp']>match['bp']+1.e-10
    aligned = beat and inside(d)
    full = beat and min([*d.values(),*segments])>1.e-10
    risk = (beat and d['annual_pp']>=-2.-1.e-10 and d['sharpe']>1.e-10
            and d['week_saved_pp']>1.e-10 and d['mark_saved_pp']>=2.-1.e-10)
    return dict(compatible=bool(aligned),full=bool(full),risk=bool(risk),base=d,matched=beat,segments=segments)
