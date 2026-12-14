"""Risk from the last peak of the current basket to the decision day."""
import numpy as np

EPS = 1.e-14


def drawdown(loss):
    """One mark per closing price, reset notional daily for this pre-trade stress."""
    loss = np.asarray(loss,float)
    if loss.ndim not in (1,2) or loss.shape[-1]<1 or not np.isfinite(loss).all() or np.max(loss)>=1.:
        raise ValueError('invalid daily return scenario')
    log = np.cumsum(np.log1p(-loss),axis=-1)
    return -np.expm1(log[...,-1]-np.maximum(0.,log.max(axis=-1)))


def schedule(primary,secondary,floor,signed_slow,width):
    a,b = np.asarray(primary,float),np.asarray(secondary,float)
    if (a.shape!=(272,) or b.shape!=a.shape or width not in (5,20)
            or not 0.<=floor<=.25 or abs(round(floor*100)-floor*100)>1.e-10
            or not np.isfinite(signed_slow)):
        raise ValueError('expected two complete loss histories and a valid protection floor')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('invalid losses')
    base = a*(1.-floor)+b*floor
    history = np.lib.stride_tricks.sliding_window_view(base[:252],width)
    ceiling = float(np.quantile(drawdown(history),.90))
    grid = (np.arange(round(100*floor),26)/100.)[:,None]
    values = drawdown((1.-grid)*a[-width:]+grid*b[-width:])
    idx = 0
    reason = 'normal'
    if values[0]>ceiling+EPS:
        if signed_slow>=0.:
            reason = 'trend_agrees'
        else:
            limit = max(ceiling,float(values.min()))
            idx = int(np.flatnonzero(values<=limit+EPS)[0])
            reason = 'attained' if values.min()<=ceiling+EPS else 'smallest_loss'
    return dict(observed=float(values[0]),limit=ceiling,after=float(values[idx]),
                hedge=float(grid[idx,0]),reason=reason)
