import numpy as np
import pytest
from scipy import stats

from src import config as C
from src.newsvendor import brute_force_es_optimum, lambda_es_optimum, order_es, psi
from src.risk import logistic_lambda, logistic_lambda_derivative
from src.sensitivity import es_normal, es_transformed, lambda_es_normal, logistic_location, tail_quantities

DIST = stats.uniform(0, C.NV_DEMAND_MAX)


def test_newsvendor_order_independent_of_fixed_cost_and_psi_shifts_by_ell():
    assert order_es(0.9, DIST, C.NV_PRICE, C.NV_COST) == pytest.approx(0.4 * 0.1 * 100)
    assert psi(7.0, 0.9, DIST, C.NV_PRICE, C.NV_COST) - psi(0.0, 0.9, DIST, C.NV_PRICE, C.NV_COST) == pytest.approx(7.0)


def test_psi_matches_brute_force_minimum_over_orders():
    q_grid = np.linspace(0.0, C.NV_DEMAND_MAX, 201)
    brute, q = brute_force_es_optimum(3.0, 0.9, DIST, C.NV_PRICE, C.NV_COST, q_grid, 20000)
    assert brute == pytest.approx(psi(3.0, 0.9, DIST, C.NV_PRICE, C.NV_COST), abs=1e-2)
    assert q == pytest.approx(order_es(0.9, DIST, C.NV_PRICE, C.NV_COST), abs=1.0)


def test_lambda_es_order_increases_with_fixed_cost():
    lam = logistic_lambda(C.NV_LAMBDA_C, C.NV_LAMBDA_BETA)
    res = [lambda_es_optimum(e, lam, DIST, C.NV_PRICE, C.NV_COST) for e in (0.0, 5.0, 10.0, 20.0)]
    assert np.all(np.diff([r[0] for r in res]) > 0) and np.all(np.diff([r[2] for r in res]) > 0)
    assert np.all(np.diff([r[1] for r in res]) < 0)
    for e, (v, a, _) in zip((0.0, 5.0, 10.0, 20.0), res):
        assert psi(e, lam(v), DIST, C.NV_PRICE, C.NV_COST) == pytest.approx(v, abs=1e-9)


def test_es_normal_closed_form():
    assert es_normal(0.975) == pytest.approx(2.3378, abs=1e-3)
    assert es_transformed(0.975, lambda x: 0.0, 0.0) == pytest.approx(es_normal(0.975), abs=1e-9)


def test_effective_tail_weight_bounds_and_flat_limit():
    beta = 1.5
    c0 = logistic_location(2.5, beta)
    lam, dlam = logistic_lambda(c0, beta), logistic_lambda_derivative(c0, beta)
    tq = tail_quantities(lam, dlam)
    assert tq.x_tilde == pytest.approx(2.5, abs=1e-8)
    assert tq.t <= tq.lam_tilde and tq.s <= 1.0 / (1.0 - tq.lam_tilde)
    flat = tail_quantities(logistic_lambda(logistic_location(2.5, 1e-3), 1e-3), logistic_lambda_derivative(logistic_location(2.5, 1e-3), 1e-3))
    assert flat.s == pytest.approx(1.0 / (1.0 - flat.lam_tilde), rel=1e-2)


def test_gateaux_derivative_for_constant_shift():
    beta = 1.5
    c0 = logistic_location(2.5, beta)
    lam, dlam = logistic_lambda(c0, beta), logistic_lambda_derivative(c0, beta)
    tq = tail_quantities(lam, dlam)
    eps = 1e-5
    shifted = lambda_es_normal(lam, lambda a: es_transformed(a, lambda x: 1.0, eps))
    # Proposition 4(i) with Z = 1: slope = s * P(X > v) = s * (1 - Lambda~)
    assert (shifted - tq.x_tilde) / eps == pytest.approx(tq.s * (1 - tq.lam_tilde), rel=1e-4)
