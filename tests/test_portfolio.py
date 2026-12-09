import numpy as np
import pytest

from src import config as C
from src.portfolio import max_return_given_es, min_es, minimise_lambda_es, portfolio_var
from src.risk import EmpiricalLoss, logistic_lambda, logistic_lambda_derivative


@pytest.fixture(scope="module")
def losses():
    rng = np.random.default_rng(0)
    return -(rng.normal(0.003, 0.02, size=(120, 15)) + rng.standard_t(4, size=(120, 15)) * 0.01)


def test_min_es_matches_empirical_es_of_optimal_portfolio(losses):
    sol = min_es(losses, 0.9)
    assert sol.theta.sum() == pytest.approx(1.0) and np.all(sol.theta >= -1e-9)
    assert EmpiricalLoss(losses @ sol.theta).es(0.9) == pytest.approx(sol.value, abs=1e-8)
    var, var_plus, _ = portfolio_var(losses @ sol.theta, 0.9)
    assert var - 1e-8 <= sol.a <= var_plus + 1e-8


def test_psi_increasing_in_alpha(losses):
    vals = [min_es(losses, a).value for a in (0.0, 0.5, 0.9, 0.99, 1.0)]
    assert np.all(np.diff(vals) >= -1e-10)


def test_max_return_respects_budget_and_is_increasing(losses):
    mu = -losses.mean(0)
    lo = min_es(losses, 0.9).value
    assert max_return_given_es(losses, mu, 0.9, lo - 0.01) is None
    prev = -np.inf
    for b in (lo + 0.001, lo + 0.01, lo + 0.05):
        sol = max_return_given_es(losses, mu, 0.9, b)
        assert EmpiricalLoss(losses @ sol.theta).es(0.9) <= b + 1e-8
        assert sol.value >= prev - 1e-10
        prev = sol.value


def test_proposition_6_lambda_es_equals_es_at_endogenous_level(losses):
    lam = logistic_lambda(C.PORT_LAMBDA_C, C.PORT_LAMBDA_BETA)
    mu = -losses.mean(0)
    budget = min_es(losses, lam(0.05)).value + 0.02
    sol = max_return_given_es(losses, mu, lam(budget), budget)
    emp = EmpiricalLoss(losses @ sol.theta)
    assert emp.lambda_es(lam)[0] <= budget + 1e-7


def test_bisection_and_newton_agree_and_newton_is_cheaper(losses):
    lam = logistic_lambda(C.PORT_LAMBDA_C, C.PORT_LAMBDA_BETA)
    dlam = logistic_lambda_derivative(C.PORT_LAMBDA_C, C.PORT_LAMBDA_BETA)
    b = minimise_lambda_es(losses, lam, dlam, "bisection")
    n = minimise_lambda_es(losses, lam, dlam, "newton")
    assert abs(b.value - n.value) < 5e-6
    assert n.n_lps <= b.n_lps
    assert abs(min_es(losses, lam(b.value)).value - b.value) < 2e-6  # fixed point psi(Lambda(v)) = v
    with pytest.raises(ValueError):
        minimise_lambda_es(losses, lam, dlam, "secant")
