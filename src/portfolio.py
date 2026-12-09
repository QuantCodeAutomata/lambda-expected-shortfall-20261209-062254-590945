"""ES and Lambda-ES portfolio optimisation by linear programming (paper Sections 5.2 and 5.3).

Losses L are a (T, n) matrix of scenario losses (negated weekly returns); portfolios theta lie in
Theta = {theta >= 0, 1' theta = 1}. ES_alpha is linearised with the Rockafellar-Uryasev formula
ES_alpha(Y) = min_a {a + E[(Y - a)_+] / (1 - alpha)}.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity, vstack

from src.risk import LambdaFn


@dataclass
class EsSolution:
    """Solution of an ES linear program."""

    value: float  # optimal objective: min ES (psi) or max expected return
    theta: np.ndarray  # optimal weights
    a: float  # optimal RU threshold, lies in [VaR_alpha, VaR_alpha^+] of theta'L


def _ru_blocks(losses: np.ndarray) -> tuple[csr_matrix, int, int]:
    """Constraint rows  L theta - a - z <= 0  over variables (theta, a, z)."""
    t, n = losses.shape
    block = hstack([csr_matrix(losses), csr_matrix(-np.ones((t, 1))), -identity(t, format="csr")], format="csr")
    return block, t, n


def _simplex_row(n: int, t: int) -> csr_matrix:
    return csr_matrix(np.concatenate([np.ones(n), np.zeros(1 + t)])[None, :])


def min_es(losses: np.ndarray, alpha: float) -> EsSolution:
    """psi(alpha) = min_{theta in Theta} ES_alpha(theta'L) for alpha in [0, 1] (Section 5.3, step 1)."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    block, t, n = _ru_blocks(losses)
    bounds = [(0, None)] * n + [(None, None)] + [(0, None)] * t
    if alpha < 1.0:
        c = np.concatenate([np.zeros(n), [1.0], np.full(t, 1.0 / ((1.0 - alpha) * t))])
        res = linprog(c, A_ub=block, b_ub=np.zeros(t), A_eq=_simplex_row(n, t), b_eq=[1.0],
                      bounds=bounds, method="highs")
    else:  # psi(1): minimise the worst-scenario loss m, with z fixed at zero and a = m
        c = np.concatenate([np.zeros(n), [1.0], np.zeros(t)])
        bounds = [(0, None)] * n + [(None, None)] + [(0, 0)] * t
        res = linprog(c, A_ub=block, b_ub=np.zeros(t), A_eq=_simplex_row(n, t), b_eq=[1.0],
                      bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    return EsSolution(float(res.fun), res.x[:n], float(res.x[n]))


def max_return_given_es(losses: np.ndarray, mu: np.ndarray, alpha: float, budget: float) -> EsSolution | None:
    """max mu'theta subject to ES_alpha(theta'L) <= budget over Theta (Section 5.2, steps 2-3).

    Returns None when the budget is infeasible.
    """
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must lie in [0, 1)")
    block, t, n = _ru_blocks(losses)
    budget_row = csr_matrix(np.concatenate([np.zeros(n), [1.0], np.full(t, 1.0 / ((1.0 - alpha) * t))])[None, :])
    c = np.concatenate([-mu, [0.0], np.zeros(t)])
    a_ub, b_ub = vstack([block, budget_row], format="csr"), np.concatenate([np.zeros(t), [budget]])
    bounds = [(0, None)] * n + [(None, None)] + [(0, None)] * t
    if budget < min_es(losses, alpha).value - 1e-9:  # infeasible; the HiGHS presolve can fail on such models
        return None
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=_simplex_row(n, t), b_eq=[1.0], bounds=bounds, method="highs")
    if res.status == 2:
        return None
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    return EsSolution(float(-res.fun), res.x[:n], float(res.x[n]))


def portfolio_var(portfolio_losses: np.ndarray, alpha: float) -> tuple[float, float, bool]:
    """(VaR_alpha, VaR_alpha^+, has_atom) of an equally weighted loss sample, VaR = x_(ceil(alpha T))."""
    x = np.sort(portfolio_losses)
    t = x.size
    k = int(np.ceil(alpha * t - 1e-9))
    k = min(max(k, 1), t)
    lower = x[k - 1]
    upper = x[min(int(np.floor(alpha * t + 1e-9)), t - 1)]
    return float(lower), float(upper), bool(upper > lower + 1e-12)


@dataclass
class LambdaEsResult:
    """Outcome of a Lambda-ES minimisation."""

    value: float  # v* = min_theta ES_Lambda(theta'L)
    alpha_star: float  # endogenous level Lambda(v*)
    theta: np.ndarray  # a minimiser of ES_{alpha*}
    n_lps: int  # number of ES minimisations (LPs) in the iteration
    trajectory: list[float]  # evaluation points x_k
    newton_steps: list[bool]  # True where x_k was a Newton step


def minimise_lambda_es(
    losses: np.ndarray, lam: LambdaFn, dlam: LambdaFn, method: str = "newton", tol: float = 1e-6,
    max_iter: int = 200,
) -> LambdaEsResult:
    """Solve psi(Lambda(x)) = x (Proposition 8) by bisection or Newton-bisection (Section 5.3).

    The bracket [psi(0), psi(1)] is computed first and is not counted in ``n_lps``. Newton-bisection
    replaces psi'(alpha) by (psi(alpha) - VaR_alpha(theta*'L)) / (1 - alpha) (Remark 4) and falls back to the
    midpoint when the Newton step leaves the open bracket or VaR_alpha has an atom.
    """
    if method not in ("bisection", "newton"):
        raise ValueError("method must be 'bisection' or 'newton'")
    lo, hi = min_es(losses, 0.0).value, min_es(losses, 1.0).value
    x, n_lps, traj, newton = 0.5 * (lo + hi), 0, [], []
    used_newton = False
    for _ in range(max_iter):
        alpha = lam(x)
        sol = min_es(losses, alpha)
        n_lps += 1
        traj.append(x)
        newton.append(used_newton)
        g = sol.value - x
        if abs(g) <= tol:
            return LambdaEsResult(x, alpha, sol.theta, n_lps, traj, newton)
        lo, hi = (x, hi) if g > 0 else (lo, x)
        mid, used_newton = 0.5 * (lo + hi), False
        x_next = mid
        if method == "newton":
            var_lo, _, atom = portfolio_var(losses @ sol.theta, alpha)
            if not atom:
                slope = (sol.value - var_lo) / (1.0 - alpha) * dlam(x) - 1.0
                cand = x - g / slope
                if lo - 1e-12 <= cand <= hi + 1e-12:  # closed bracket up to rounding: v* can equal psi(1) when psi is flat near Lambda(v*)
                    x_next, used_newton = cand, True
        x = x_next
    raise RuntimeError("Lambda-ES iteration did not converge")
