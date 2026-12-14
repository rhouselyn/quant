"""Strictly convex, rotation-equivariant readouts for a long and a short stock basket."""
import numpy as np

ARMS = ('CVROOT','CVLINE')
TOL = 1.e-8


def means(raw):
    """No trainable features, seeds, row order information or validation decisions."""
    z = np.asarray(raw)
    if z.ndim!=3 or z.shape[1:]!=(50,129) or not np.isfinite(z).all():
        raise ValueError('expected finite representations of 40 and 10 stocks')
    if not np.all(z[:,:40,128]==1.) or not np.all(z[:,40:,128]==-1.):
        raise ValueError('incorrect side labels')
    return np.stack([z[:,:40,:128].mean(1,dtype=float),z[:,40:,:128].mean(1,dtype=float)],axis=1)


def gradient(A,y,w,beta):
    m = A@beta
    scale = np.hypot(1.,m)
    grad = A.T@(w*(m/scale-y))
    grad[1:] += beta[1:]
    curvature = w/scale**3
    H = A.T@(curvature[:,None]*A)
    H[1:,1:] += np.eye(A.shape[1]-1)
    return grad,H


def objective(A,y,w,beta):
    z = A@beta
    return w@(np.hypot(1.,z)-y*z)+.5*np.sum(beta[1:]**2)


def newton(A,y,w,start):
    """Solve to a fixed first-order condition. No selection by validation loss."""
    beta = start.copy()
    for i in range(80):
        g,h = gradient(A,y,w,beta)
        eps = np.max(np.abs(g))
        if eps<1.e-10:
            return beta,i,float(eps)
        d = np.linalg.solve(h,g)
        term = float(g@d)
        if not term>0.:
            raise ArithmeticError('invalid curvature')
        prev = objective(A,y,w,beta)
        alpha = 1.
        for _ in range(36):
            after = beta-alpha*d
            # At machine precision accept a full step only if the derivative contracts.
            if (objective(A,y,w,after)<=prev-1.e-4*alpha*term
                or (eps<1.e-5 and np.max(np.abs(gradient(A,y,w,after)[0]))<eps*.5)):
                beta = after
                break
            alpha *= .5
        else:
            raise ArithmeticError('line search failed')
    raise ArithmeticError('nonconvergence')


def fit(legs,y,w):
    z,y,w = [np.asarray(x,dtype=np.float64) for x in (legs,y,w)]
    if (y.ndim!=1 or z.shape!=(y.size,2,128) or w.shape!=y.shape
            or set(np.unique(y))!={-1.,1.} or not np.isfinite(z).all()
            or not np.isfinite(w).all() or np.min(w)<=0.):
        raise ValueError('invalid training population, weights or signs')
    mu = np.average(z,axis=0,weights=w)
    sd = np.sqrt(2.*np.average(np.square(z-mu).sum(2),axis=0,weights=w))
    if min(sd)<=0. or not np.isfinite(sd).all():
        raise ValueError('constant basket or scaling overflow')
    a = ((z-mu)/sd[None,:,None]).reshape(len(y),-1)
    np.testing.assert_allclose(np.average(np.square(a).sum(1),weights=w),1.,atol=1.e-12,rtol=0.)
    A = np.column_stack([np.ones(len(a)),a])
    P = np.eye(A.shape[1])[1:]
    line = np.linalg.solve(A.T@(w[:,None]*A)+P.T@P,A.T@(w*y))
    augmented = np.vstack([np.sqrt(w[:,None])*A,P])
    target = np.r_[np.sqrt(w)*y,np.zeros(P.shape[0])]
    independent = np.linalg.lstsq(augmented,target,rcond=None)[0]
    line_error = float(np.max(np.abs(line-independent)))
    root,i,g = newton(A,y,w,np.zeros_like(line))
    alt,j,h = newton(A,y,w,line)
    root_error = float(np.max(np.abs(root-alt)))
    if max(root_error,line_error)>TOL or max(g,h)>1.e-7:
        raise ArithmeticError('convex cross-check failed')
    def compact(v):
        return dict(bias=float(v[0]),slope=(v[1:].reshape(2,128)/sd[:,None]).tolist())
    return dict(center=mu.tolist(),rms=sd.tolist(),CVROOT=compact(root),CVLINE=compact(line),
                checks=dict(root_error=root_error,line_error=line_error,steps=[i,j],gradient=max(g,h)))


def predict(fit,arm,legs):
    b = fit[arm]
    return b['bias']+np.sum((legs-np.array(fit['center']))*np.array(b['slope']),axis=(1,2))


def explain(fit,arm,raw):
    y = predict(fit,arm,means(raw))
    mu = np.array(fit['center'])
    slope = np.array(fit[arm]['slope'])
    detail = np.column_stack([((raw[:,lo:hi,:128]-mu[j])@slope[j])/(hi-lo)
                              for j,(lo,hi) in enumerate([(0,40),(40,50)])])
    if not np.isfinite(detail).all():
        raise ValueError('invalid individual contribution')
    np.testing.assert_allclose(y,detail.sum(1)+fit[arm]['bias'],atol=TOL,rtol=0.)
    return y,detail


def rotation_check(legs,y,w,base):
    # Arbitrary, reproducible orthogonal coordinate changes for verification only.
    rng = np.random.default_rng(161803)
    Q = np.stack([np.linalg.qr(rng.normal(size=(128,128)))[0] for _ in range(2)])
    alt = np.einsum('nki,kij->nkj',legs,Q)
    new = fit(alt,y,w)
    diag = {}
    for arm in ARMS:
        old = predict(base,arm,legs)
        now = predict(new,arm,alt)
        slopes = np.einsum('ki,kji->kj',np.array(new[arm]['slope']),Q)
        err = float(max(np.max(np.abs(now-old)),np.max(np.abs(slopes-base[arm]['slope'])),
                        abs(base[arm]['bias']-new[arm]['bias'])))
        assert err<TOL
        diag[arm] = err
    return diag
