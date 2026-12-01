"""Null-uninorm and null-unineuron, Souza & Lughofer (2022), Eqs. 8, 16, 17."""
import numpy as np


def null_uninorm(x, y, e=0.0, u=1.0):
    """Paper's interior example and the three crisp cases in Table 2."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    if (e, u) == (0, 1):
        return np.minimum(x, y)
    if (e, u) in ((0, 0), (1, 1)):
        return np.maximum(x, y)
    if not 0 < u < e < 1:
        raise ValueError('Use Table 2 cases or 0 < u < e < 1')
    inside_x, inside_y = (x >= u) & (x <= e), (y >= u) & (y <= e)
    cross = ((x < u) & inside_y) | (inside_x & (y < u))
    low = (x > 0) & (x < u) & (y > 0) & (y < u)
    return np.where((x > e) & (y > e), 1., np.where(inside_x & inside_y, np.minimum(x, y), np.where(cross | low, u, np.maximum(x, y))))


def transform(a, relevance, beta):
    """Eq.17 with complemented weight: p(0,a,beta)=a, p(1,a,beta)=beta.
    API relevance=1 means the feature is important, not neutralized.
    """
    w = 1 - np.asarray(relevance, float)
    a = np.asarray(a, float)
    return np.minimum(np.minimum(np.maximum(w, a), np.maximum(1-w, beta)), np.maximum(a, beta))


def null_unineuron(a, relevance, e=0., u=1., beta=None):
    if beta is None:
        beta = 1. if (e,u)==(0,1) else (0. if (e,u) in ((0,0),(1,1)) else u)
    b = transform(a, relevance, beta)
    if (e,u)==(0,1): return np.min(b, axis=-1)
    if (e,u) in ((0,0),(1,1)): return np.max(b, axis=-1)
    z = b[...,0]
    for i in range(1,b.shape[-1]): z = null_uninorm(z,b[...,i],e,u)
    return z
