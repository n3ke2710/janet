"""Symmetric univariate JANET* and JANET. English et al. (2025), Eqs. 5–8."""
from fractions import Fraction
import numpy as np


def rank(n, alpha):
    """1-based conformal rank, avoiding floating-point rounding near integers."""
    alpha = Fraction(str(alpha))
    if n < 1 or not 0 < alpha < 1:
        raise ValueError("Need n >= 1 and 0 < alpha < 1")
    x = (n+1)*(1-alpha)
    return (x.numerator+x.denominator-1)//x.denominator


def quantile(scores, alpha):
    """Along axis 0. If the requested order statistic is absent, use +infinity."""
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    j = rank(len(scores), alpha)
    if j > len(scores):
        return np.full(scores.shape[1:], np.inf)
    return np.partition(scores, j-1, axis=0)[j-1]


def standardize(y, pred, scale):
    y, pred, scale = map(np.asarray, (y, pred, scale))
    if y.ndim != 2 or y.shape != pred.shape or np.any(scale <= 0):
        raise ValueError("Use (samples, horizon) and positive scales")
    z = np.abs(y-pred) / scale
    if not np.isfinite(z).all() or z.shape != y.shape:
        raise ValueError("Invalid residuals/scale")
    return z


def kth(z, k):
    """K-th largest residual of each trajectory, Eq. 5 or 6."""
    if not 1 <= k <= z.shape[1]:
        raise ValueError("K must be between 1 and H")
    return np.partition(z, -k, axis=1)[:, -k]


def calibrate(y, pred, scale, k=1, alpha=.1):
    return quantile(kth(standardize(y, pred, scale), k), alpha)


def intervals(pred, scale, q):
    if np.any(np.asarray(scale) <= 0) or np.any(np.asarray(q) < 0):
        raise ValueError("Invalid scale or threshold")
    return pred-q*scale, pred+q*scale


def fit_scales(x, errors, history):
    """Training data only. Fixed horizon SD and predicted absolute residual.
    Linear least squares on last six values with intercept, Appendix D.1.
    A small positive numerical floor is needed for nonpositive fitted values.
    """
    s = errors.std(axis=0, ddof=1)
    if np.any(s <= 0):
        raise ValueError("Constant training residuals")
    design = lambda a: np.column_stack((np.ones(len(a)), a[:, -6:]))
    w = np.linalg.lstsq(design(x), abs(errors), rcond=None)[0]
    raw = design(history) @ w
    return {'JANET*': np.broadcast_to(s, raw.shape),
            'JANET': np.maximum(raw, 1.e-6*s)}
