"""Effective tail level / weight of Lambda-ES and finite-difference checks (paper Section 3.2, Propositions 4-5)."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq

from src.risk import LambdaFn, lambda_es_fixed_point

ZFn = Callable[[float], float]


def es_normal(alpha: float) -> float:
    """ES_alpha of N(0,1): phi(Phi^{-1}(alpha)) / (1 - alpha)."""
    if alpha >= 1.0:
        return float("inf")  # ES_1 is the essential supremum, infinite for the normal law
    return float(stats.norm.pdf(stats.norm.ppf(alpha)) / (1.0 - alpha))


def es_transformed(alpha: float, z: ZFn, eps: float, jump_at: float | None = None, jump: float = 0.0) -> float:
    """ES_alpha(X + eps Z(X) + jump 1{X > jump_at}) for X ~ N(0,1), via quantile integration.

    The transform is non-decreasing in X on the upper tail, so the alpha-quantile of the transformed variable is the
    transform of the alpha-quantile of X: ES_alpha = (1/(1-alpha)) int_{z_alpha}^inf (x + eps Z(x)) phi(x) dx + jump part.
    """
    z_a = stats.norm.ppf(alpha)
    upper = 40.0  # the normal tail beyond 40 is numerically zero
    pts = [t for t in (0.0,) if t > z_a]
    base = quad(lambda x: (x + eps * z(x)) * stats.norm.pdf(x), z_a, upper, points=pts or None, epsabs=1e-15, epsrel=1e-14, limit=200)[0]
    if jump_at is not None:
        base += jump * stats.norm.sf(max(z_a, jump_at))
    return float(base / (1.0 - alpha))


def lambda_es_normal(lam: LambdaFn, es_alpha: Callable[[float], float] = es_normal, lo: float = -2.0, hi: float = 12.0) -> float:
    """Lambda-ES of N(0,1) (or a transform) as the crossing of x -> ES_{Lambda(x)} with the identity (Eq. 12)."""
    return lambda_es_fixed_point(es_alpha, lam, lo, hi)


@dataclass
class TailQuantities:
    x_tilde: float  # ES_Lambda(X)
    lam_tilde: float  # Lambda(x_tilde), endogenous level
    v_tilde: float  # VaR_{lam_tilde}(X)
    t: float  # effective tail level
    s: float  # effective tail weight


def tail_quantities(lam: LambdaFn, dlam: LambdaFn) -> TailQuantities:
    """x~, Lambda~, v~, t_Lambda = Lambda~ + Lambda'(x~)(x~ - v~), s_Lambda = 1/(1 - t_Lambda) for X ~ N(0,1)."""
    x = lambda_es_normal(lam)
    lt = lam(x)
    v = float(stats.norm.ppf(lt))
    t = lt + dlam(x) * (x - v)
    return TailQuantities(x, lt, v, t, 1.0 / (1.0 - t))


def logistic_location(x_tilde: float, beta: float) -> float:
    """Location c0 of Lambda(x) = 1/(1+exp(beta(x - c0))) such that ES_Lambda(N(0,1)) = x_tilde.

    The crossing level alpha0 solves ES_alpha0 = x_tilde; Lambda(x_tilde) = alpha0 then gives
    c0 = x_tilde - ln((1 - alpha0)/alpha0)/beta (beta > 0; for beta = 0 the level is constant and c0 is irrelevant).
    """
    alpha0 = brentq(lambda a: es_normal(a) - x_tilde, 1e-6, 1.0 - 1e-12)
    return float(x_tilde - np.log((1.0 - alpha0) / alpha0) / beta)
