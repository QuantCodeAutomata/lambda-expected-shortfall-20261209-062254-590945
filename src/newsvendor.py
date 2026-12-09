"""Lambda-ES newsvendor with an additive fixed loss (paper Section 5.4)."""

from typing import Callable

import numpy as np
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from src.risk import EmpiricalLoss, LambdaFn


def psi(ell: float, alpha: float, dist: stats.rv_continuous, price: float, cost: float) -> float:
    """psi_ell(alpha) = min_q ES_alpha(ell + c q - p (D ^ q)) = ell - p/(1-alpha) * int_0^{(1-c/p)(1-alpha)} F^{-1}(u) du."""
    if not (0.0 < cost < price) or not 0.0 <= alpha < 1.0:
        raise ValueError("need 0 < c < p and alpha in [0, 1)")
    upper = (1.0 - cost / price) * (1.0 - alpha)
    integral = quad(dist.ppf, 0.0, upper, epsabs=1e-13, epsrel=1e-13)[0] if upper > 0 else 0.0
    return ell - price / (1.0 - alpha) * integral


def order_es(alpha: float, dist: stats.rv_continuous, price: float, cost: float) -> float:
    """Optimal order of the ES_alpha newsvendor, q_alpha = F^{-1}((1 - c/p)(1 - alpha)); independent of ell."""
    return float(dist.ppf((1.0 - cost / price) * (1.0 - alpha)))


def lambda_es_optimum(
    ell: float, lam: LambdaFn, dist: stats.rv_continuous, price: float, cost: float
) -> tuple[float, float, float]:
    """(v*, alpha*, q*) of the Lambda-ES newsvendor.

    v* solves psi_ell(Lambda(x)) = x (Proposition 8); alpha* = Lambda(v*), q* = F^{-1}((1 - c/p)(1 - alpha*)).
    g(x) = psi_ell(Lambda(x)) - x is strictly decreasing, so brentq on a bracket of psi values is exact.
    """
    lo = psi(ell, 0.0, dist, price, cost)  # psi is increasing in alpha, so psi(0) <= v* <= psi(1-)
    hi = ell
    g = lambda x: psi(ell, lam(x), dist, price, cost) - x
    v = float(brentq(g, lo - 1e-9, hi + 1e-9, xtol=1e-14, rtol=4 * np.finfo(float).eps, maxiter=500))
    alpha = lam(v)
    return v, alpha, order_es(alpha, dist, price, cost)


def loss_sample(q: float, ell: float, dist: stats.rv_continuous, price: float, cost: float, n: int) -> np.ndarray:
    """n equally weighted quantile points of Y(q) = ell + c q - p (D ^ q), ascending (Y is decreasing in D)."""
    d = dist.ppf((np.arange(n) + 0.5) / n)
    return np.sort(ell + cost * q - price * np.minimum(d, q))


def es_newsvendor_numeric(q: float, ell: float, alpha: float, dist: stats.rv_continuous, price: float, cost: float) -> float:
    """ES_alpha(Y(q)) = min_a {a + E[(Y - a)_+]/(1 - alpha)} with the expectation over D by quadrature (Rockafellar-Uryasev)."""
    y = lambda d: ell + cost * q - price * min(d, q)
    lo, hi = dist.ppf(0.0), dist.ppf(1.0)

    def ru(a: float) -> float:
        f = lambda d: max(y(d) - a, 0.0) * dist.pdf(d)
        pts = [q] if lo < q < hi else None  # kink of D ^ q
        return a + quad(f, lo, hi, points=pts, limit=200, epsabs=1e-12)[0] / (1.0 - alpha)

    ys = [y(lo), y(hi)]
    res = minimize_scalar(ru, bounds=(min(ys), max(ys)), method="bounded", options={"xatol": 1e-10})
    return float(res.fun)


def brute_force_optimum(
    ell: float, lam: LambdaFn, dist: stats.rv_continuous, price: float, cost: float, q_grid: np.ndarray, n: int,
) -> tuple[float, float]:
    """(min_q ES_Lambda(Y(q)), argmin q) on a grid of orders; ES_Lambda by bisection on the sampled loss (Eq. 12)."""
    vals = np.array([EmpiricalLoss(loss_sample(q, ell, dist, price, cost, n)).lambda_es(lam, 1e-10)[0] for q in q_grid])
    k = int(np.argmin(vals))
    return float(vals[k]), float(q_grid[k])


def brute_force_es_optimum(
    ell: float, alpha: float, dist: stats.rv_continuous, price: float, cost: float, q_grid: np.ndarray, n: int,
) -> tuple[float, float]:
    """(min_q ES_alpha(Y(q)), argmin q) on a grid of orders using the sampled loss."""
    vals = np.array([EmpiricalLoss(loss_sample(q, ell, dist, price, cost, n)).es(alpha) for q in q_grid])
    k = int(np.argmin(vals))
    return float(vals[k]), float(q_grid[k])
