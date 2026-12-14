"""Standalone R32 research readout for the three legacy encoder views."""
import numpy as np
from scipy.special import ndtr


def predict(weights, baskets):
    """Return logits for (weeks, seeds 42/43/44, long/short, 128 raw mean coordinates)."""
    baskets = np.asarray(baskets, dtype=np.float64)
    if baskets.ndim != 4 or baskets.shape[1:] != (3,2,128) or not np.isfinite(baskets).all():
        raise ValueError("expected finite (weeks, 3, 2, 128) basket means")
    side = np.broadcast_to(np.array([1.,-1.])[None,None,:,None], baskets.shape[:-1] + (1,))
    inputs = np.concatenate((baskets,side),axis=-1)
    def norm(values, weight, bias):
        c = values-values.mean(axis=-1,keepdims=True)
        return c / np.sqrt((c*c).mean(axis=-1,keepdims=True)+1e-5)*weight + bias
    members = []
    for i,seed in enumerate((42,43,44)):
        def w(key):
            return weights[f"s{seed}_{key}"]
        h = norm(inputs[:,i]@w("projection").T+w("intercept"),w("first_weight"),w("first_bias"))
        z = h@w("hidden").T+w("bias")
        design = np.concatenate((h,np.ones_like(h[:,:,:1]),z*ndtr(z)),axis=-1)
        u = norm(design@w("coef"),w("last_weight"),w("last_bias"))
        members.append((u*w("readout")).sum(axis=-1).sum(axis=-1)+w("output_bias"))
    return np.mean(members,axis=0)
