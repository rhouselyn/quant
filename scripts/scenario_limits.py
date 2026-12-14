"""Stress loss and a lexicographic, cash-allowed two-sleeve allocation."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Allocation:
    main: float
    opposite: float
    cash: float
    adverse: float
    binding: int


def tail_average(loss, alpha=.05):
    """Mean of the top alpha probability mass, with equal mass per observation."""
    x = np.asarray(loss,dtype=float)
    if x.ndim!=1 or len(x)==0 or not np.isfinite(x).all() or not 0.<alpha<=1.:
        raise ValueError('invalid tail or losses')
    x = np.sort(x)[::-1]
    size = alpha*len(x)
    whole = int(size)
    total = x[:whole].sum()
    if whole<len(x):
        total += (size-whole)*x[whole]
    return float(total/size)


def allocate(primary,other,budget,floor=0.,upper=.5):
    """Maximize gross, then main exposure. Loss is measured in equity fractions.

    Each loss is a_i+b_i*h per unit gross with h the opposing side's share.
    A candidate limit t permits an interval of h values. All lower bounds
    must be below every upper bound, including the two preset endpoints.
    Their intersections give the minimum possible t without a search grid.
    """
    a = np.asarray(primary,dtype=float)
    opp = np.asarray(other,dtype=float)
    if (a.ndim!=1 or a.shape!=opp.shape or a.size==0 or not np.isfinite(a).all()
            or not np.isfinite(opp).all() or not np.isfinite(budget) or budget<0.
            or not 0<=floor<=upper<=.5):
        raise ValueError('invalid shock matrix, budget, or allocation bounds')
    b = opp-a
    decreasing,increasing = b<0,b>0
    min_loss = max(0.,float((a+b*np.where(decreasing,upper,floor)).max()))
    slope_down = -b[decreasing]
    slope_up = b[increasing]
    if decreasing.any() and increasing.any() and min_loss<=float((a+b*floor).max()):
        # At the crossing of a falling and a rising line their maximum
        # is minimal. Even if the crossing is outside [floor, upper], the
        # individual endpoint bounds above dominate the crossing value.
        pair = (a[decreasing,None]*slope_up[None,:]+slope_down[:,None]*a[None,increasing])
        pair /= slope_down[:,None]+slope_up[None,:]
        min_loss = max(min_loss,float(pair.max()))
    limit = max(budget,min_loss)
    h = floor
    if decreasing.any():
        h = min(upper,max(floor,float(np.max((a[decreasing]-limit)/slope_down))))
    gross = 1. if min_loss<=budget else budget/min_loss
    u,v = gross*(1-h),gross*h
    values = a*u+opp*v
    index = int(np.argmax(values))
    amount = max(0.,float(values[index]))
    if not -1e-12<=v<=u+1e-12 or u+v>1+1e-12 or amount>budget+1e-11:
        raise ArithmeticError((amount,budget,min_loss,h))
    return Allocation(float(u),float(v),float(1-gross),amount,index)


def reference_lp(primary,other,budget,floor=0.,upper=.5):
    """Independent solver with dollar exposures as variables."""
    from scipy.optimize import linprog
    n = len(primary)
    A = np.vstack([np.column_stack([primary,other]),[1.,1.],[floor,floor-1.],[-upper,1.-upper]])
    b = np.r_[np.full(n,budget),1.,0.,0.]
    options = dict(primal_feasibility_tolerance=1e-10,dual_feasibility_tolerance=1e-10)
    first = linprog([-1.,-1.],A,b,bounds=(0.,1.),method='highs-ds',options=options)
    if not first.success:
        raise ArithmeticError(first.message)
    second = linprog([-1.,0.],A,b,A_eq=[[1.,1.]],b_eq=[-first.fun],
                     bounds=(0.,1.),method='highs-ds',options=options)
    if not second.success:
        raise ArithmeticError(second.message)
    return second.x

