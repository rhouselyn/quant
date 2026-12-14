"""Two-horizon protection for a one-week decision. No entry or exit prices are inputs."""
from math import isfinite,prod,sqrt,fsum


def lower_rms(a):
    return sqrt(fsum(x*x for x in a if x>0.)/len(a))


def size(a,slow_signed,m):
    samples = sorted(lower_rms(a[j:j+m]) for j in range(253-m))
    where = (len(samples)-1)*.9
    i,r = int(where),where-int(where)
    reference = (1.-r)*samples[i]+r*samples[i+1]
    current = lower_rms(a[-m:])
    amount = min(.25,(1.-reference/current)/2.) if slow_signed<0. and current>reference+1.e-14 else 0.
    return amount,current,reference


def assess(a,b,slow_signed,side):
    if side not in (-1,1) or not isfinite(slow_signed):
        raise ValueError('invalid side or slow trend')
    if len(a)!=272 or len(b)!=272 or not all(isfinite(v) for z in (a,b) for v in z):
        raise ValueError('need 272 price scenarios per sleeve')
    h5,d5,q5 = size(a,slow_signed,5)
    h20,d20,q20 = size(a,slow_signed,20)
    main = prod(1.-x for x in a[-5:])-1.-(.12*7/365 if side<0 else 0.)
    other = prod(1.-x for x in b[-5:])-1.-(.12*7/365 if side>0 else 0.)
    return dict(WEEK=h5,BOTH=min(h5,h20),RELATIVE=h20 if main<other else 0.,
                h20=h20,d5=d5,d20=d20,q5=q5,q20=q20,main_return=main,other_return=other)
