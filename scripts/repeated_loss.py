"""Minimum trailing downside after removing one observation, with a fixed historical benchmark."""
from math import fsum,isfinite,sqrt

from risk_window_rule import lower_rms


def stability(series):
    if len(series)!=20 or not all(map(isfinite,series)):
        raise ValueError('need exactly 20 finite losses')
    loss = [max(0.,x)**2 for x in series]
    j = loss.index(max(loss))
    other = fsum(loss[:j]+loss[j+1:])
    observed = sqrt((loss[j]+other)/20.)
    robust = sqrt(other/19.)
    assert robust<=observed+1.e-14
    return observed,robust,j,loss[j]/(loss[j]+other) if observed>0 else 0.


def evaluate(main,other,h0,slow):
    if (len(main)!=272 or len(other)!=272 or not 0.<=h0<=.25 or not isfinite(slow)
         or not all(isfinite(x) for v in (main,other) for x in v)):
        raise ValueError('invalid inputs')
    joint = [(1-h0)*a+h0*b for a,b in zip(main,other)]
    ref = sorted(lower_rms(joint[j:j+20]) for j in range(233))
    limit = .2*ref[208]+.8*ref[209]
    observed,dropped,j,fraction = stability(joint[-20:])
    # The benchmark stays fixed. Only the signal used to request additional protection changes.
    def amount(q):
        if slow>=0. or q<=limit+1.e-14:
            return h0
        return max(h0,min(.25,(1.-(1.-2*h0)*limit/q)/2.))
    h,full = amount(dropped),amount(observed)
    assert 0.<=h0<=h<=full+1.e-14
    held = [(1.-h)*a+h*b for a,b in zip(main[-20:],other[-20:])]
    return dict(floor=h0,hedge=h,standard=full,before=observed,minimum=dropped,limit=limit,
                worst_day=j+1,worst_fraction=fraction,after=lower_rms(held))
