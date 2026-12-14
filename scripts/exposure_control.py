"""Map a fixed amount of net exposure onto a historical downside target."""
from math import isfinite
import numpy as np
import downside_budget as risk


def scale(h0,observed,target,adverse):
    if not all(map(isfinite,(h0,observed,target))) or not 0.<=h0<=.25 or min(observed,target)<0:
        raise ValueError('invalid net-risk inputs')
    if not adverse or observed<=target+1.e-14:
        return h0
    return max(h0,min(.25,(1.-(1.-2.*h0)*target/observed)/2.))


def proposal(main,other,slow_signed,mode,inherited=None):
    if mode in ('NET','CLEAN'):
        h0 = 0.
    elif mode in ('SCALED','TREND') and inherited is not None:
        h0 = inherited
    else:
        raise ValueError('unknown rule or missing inherited target')
    if not isfinite(slow_signed):
        raise ValueError('invalid trend')
    a = np.asarray(main,float)
    b = np.asarray(other,float)
    if a.shape!=(272,) or b.shape!=(272,) or not np.isfinite([a,b]).all():
        raise ValueError('current baskets must have 272 valid losses')
    before = (1.-h0)*a+h0*b if h0 else a
    profile = risk.downside(np.lib.stride_tricks.sliding_window_view(before[:252],20))
    target = float(np.quantile(profile,.9,method='linear'))
    observed = float(risk.downside(before[252:]))
    if mode in ('NET','SCALED'):
        hedge = scale(h0,observed,target,slow_signed<0.)
    else:
        result = risk.protect(a,b,h0)
        assert abs(observed-result['before'])<1e-13 and abs(target-result['limit'])<1e-13
        hedge = result['hedge'] if slow_signed<0. else h0
    after = float(risk.downside((1.-hedge)*a[252:]+hedge*b[252:]))
    return dict(floor=h0,hedge=hedge,before=observed,limit=target,actual=after,
                trigger=observed>target+1.e-14 and slow_signed<0.,
                proxy=observed*(1.-2.*hedge)/(1.-2.*h0))
