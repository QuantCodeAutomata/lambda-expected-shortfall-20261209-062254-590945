"""Empirical VaR, ES, Lambda-VaR and Lambda-ES (paper Sections 2.2, 3.1, 3.3)."""

from typing import Callable

import numpy as np
from scipy.optimize import brentq

LambdaFn = Callable[[float], float]


def logistic_lambda(c: float, beta: float, floor: float = 0.0, amplitude: float = 1.0) -> LambdaFn:
    """Decreasing logistic Lambda(x) = floor + amplitude / (1 + exp(beta (x - c))) (Eqs. 25, 35)."""
    if beta <= 0 or amplitude < 0:
        raise ValueError("beta must be positive and amplitude non-negative")

    def lam(x: float) -> float:
        z = beta * (x - c)
        # numerically stable logistic
        s = np.exp(-z) / (1.0 + np.exp(-z)) if z > 0 else 1.0 / (1.0 + np.exp(z))
        return float(floor + amplitude * s)

    return lam


def logistic_lambda_derivative(c: float, beta: float, floor: float = 0.0, amplitude: float = 1.0) -> LambdaFn:
    """Derivative of ``logistic_lambda``: -beta * (Lambda - floor) * (1 - (Lambda - floor) / amplitude)."""
    lam = logistic_lambda(c, beta, floor, amplitude)

    def dlam(x: float) -> float:
        s = (lam(x) - floor) / amplitude
        return float(-beta * amplitude * s * (1.0 - s))

    return dlam


class EmpiricalLoss:
    """Empirical distribution of a loss sample with O(log n) VaR / ES evaluations.

    VaR_alpha = x_(ceil(alpha n)); ES_alpha = VaR_alpha + E[(X - VaR_alpha)_+] / (1 - alpha)
    (Rockafellar-Uryasev form, paper Section 2.2), with E[.] the sample mean.
    """

    def __init__(self, losses: np.ndarray) -> None:
        x = np.sort(np.asarray(losses, dtype=float))
        if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
            raise ValueError("losses must be a non-empty finite 1-D array")
        self.x = x
        self.n = x.size
        # suffix sums: tail_sum[k] = sum of x[k:]
        self.tail_sum = np.concatenate([np.cumsum(x[::-1])[::-1], [0.0]])

    def var(self, alpha: float) -> float:
        """VaR_alpha, the lower alpha-quantile x_(ceil(alpha n))."""
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must lie in (0, 1]")
        k = max(int(np.ceil(alpha * self.n - 1e-12)), 1)
        return float(self.x[k - 1])

    def es(self, alpha: float) -> float:
        """ES_alpha; ES_1 is the maximum, ES_0 is the mean."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must lie in [0, 1]")
        if alpha >= 1.0:
            return float(self.x[-1])
        v = self.x[max(int(np.ceil(alpha * self.n - 1e-12)), 1) - 1] if alpha > 0 else self.x[0]
        j = int(np.searchsorted(self.x, v, side="right"))  # elements <= v do not contribute
        excess = self.tail_sum[j] - (self.n - j) * v
        return float(v + excess / (self.n * (1.0 - alpha)))

    def cdf(self, x: float) -> float:
        """Right-continuous empirical CDF P(X <= x)."""
        return float(np.searchsorted(self.x, x, side="right")) / self.n

    def lambda_var(self, lam: LambdaFn, tol: float = 1e-12) -> float:
        """Lambda-VaR = inf{x : F_n(x) >= Lambda(x)} by bisection (F_n - Lambda is non-decreasing)."""
        lo, hi = float(self.x[0]), float(self.x[-1])
        if self.cdf(lo) >= lam(lo):
            return lo
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if self.cdf(mid) >= lam(mid):
                hi = mid
            else:
                lo = mid
        return hi

    def lambda_es(self, lam: LambdaFn, tol: float = 1e-12) -> tuple[float, float]:
        """Lambda-ES = crossing of the decreasing x -> ES_{Lambda(x)} with the identity (Eq. 12).

        Returns (ES_Lambda, endogenous level Lambda(ES_Lambda)).
        """
        lo, hi = float(self.x[0]), float(self.x[-1])
        # h(x) = ES_{Lambda(x)} - x is non-increasing with h(min) >= 0 >= h(max)
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if self.es(lam(mid)) - mid >= 0.0:
                lo = mid
            else:
                hi = mid
        x = 0.5 * (lo + hi)
        return x, lam(x)


def rolling_risk(
    losses: np.ndarray,
    window: int,
    lam: LambdaFn,
    alpha_low: float,
    alpha_high: float,
    shift: int = 1,
    tol: float = 1e-12,
) -> np.ndarray:
    """Rolling Lambda-VaR, Lambda-ES, endogenous level, ES_low, ES_high (columns, in this order).

    Window w covers losses[w*shift : w*shift + window]. ``lam`` must accept the unit
    of ``losses`` (wrap it when losses are in percent and Lambda is defined in decimals).
    """
    if window < 2 or window > len(losses):
        raise ValueError("window must lie in [2, len(losses)]")
    starts = range(0, len(losses) - window + 1, shift)
    out = np.empty((len(starts), 5))
    for row, s in enumerate(starts):
        emp = EmpiricalLoss(losses[s:s + window])
        es_lam, level = emp.lambda_es(lam, tol)
        out[row] = (emp.lambda_var(lam, tol), es_lam, level, emp.es(alpha_low), emp.es(alpha_high))
    return out


def lambda_es_fixed_point(
    es_of_alpha: Callable[[float], float], lam: LambdaFn, lo: float, hi: float, xtol: float = 1e-15
) -> float:
    """Lambda-ES as the root of h(x) = ES_{Lambda(x)} - x on [lo, hi] (Eq. 12; h(lo) >= 0 >= h(hi)).

    ``es_of_alpha`` returns the ordinary ES at a level; used for distributions with
    closed-form or quadrature ES, where the sorted-sample bisection of ``EmpiricalLoss`` does not apply.
    """
    h = lambda x: es_of_alpha(lam(x)) - x
    if h(lo) < 0.0 or h(hi) > 0.0:
        raise ValueError("bracket does not contain the Lambda-ES crossing")
    return float(brentq(h, lo, hi, xtol=xtol, rtol=4 * np.finfo(float).eps, maxiter=500))
