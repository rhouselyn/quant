"""Current-basket lower partial moments and finite protection budgets. No settlement inputs."""
import numpy as np


def downside(x):
    return np.sqrt(np.mean(np.maximum(x,0.)**2,axis=-1))


def protect(main,other,floor):
    """Input is 252 reference + 20 recent one-day losses on each unit sleeve."""
    a,b = np.asarray(main,float),np.asarray(other,float)
    if a.shape!=(272,) or b.shape!=a.shape or not np.isfinite([a,b]).all():
        raise ValueError('expected two finite 272-session loss vectors')
    n = int(round(floor*100))
    if n<0 or n>25 or abs(floor-n/100.)>1.e-12:
        raise ValueError('legacy position outside the 0..25% grid')
    grid = np.arange(n,26)/100.
    base = (1.-grid[0])*a[:252]+grid[0]*b[:252]
    history = downside(np.lib.stride_tricks.sliding_window_view(base,20))
    assert len(history)==233
    limit = float(np.quantile(history,.90,method='linear'))
    recent = (1.-grid[:,None])*a[None,252:]+grid[:,None]*b[None,252:]
    loss = downside(recent)
    # The first admissible point keeps the protection bill low. If infeasible,
    # use the first minimum, even when the opposite sleeve fails to offset loss.
    feasible = np.flatnonzero(loss<=limit+1.e-14)
    j = int(feasible[0] if len(feasible) else np.flatnonzero(loss<=loss.min()+1.e-14)[0])
    return dict(floor=float(grid[0]),hedge=float(grid[j]),limit=limit,
                before=float(loss[0]),after=float(loss[j]),breach=bool(loss[0]>limit+1.e-14),
                feasible=bool(len(feasible)))


def allocate(rule,adverse,arm):
    if arm not in ('DOWNSIDE','TREND','CASH'):
        raise ValueError(arm)
    h0,h = rule['floor'],rule['hedge']
    if arm=='TREND' and not adverse:
        h = h0
    main,other = 1.-h,h
    if arm=='CASH':
        main,other = 1.-2*h+h0,h0
    assert 0.<=other<=main and main+other<=1.+1.e-12
    assert abs(main-other-(1.-2*h))<1.e-12
    return dict(main=main,other=other,cash=1.-main-other,extra=h-h0)
