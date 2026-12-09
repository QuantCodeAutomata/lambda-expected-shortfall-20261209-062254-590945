import numpy as np
import pytest

from src import config as C
from src.risk import EmpiricalLoss, logistic_lambda, logistic_lambda_derivative, rolling_risk


def paper_lambda():
    return logistic_lambda(C.EXP1_LAMBDA_C, C.EXP1_LAMBDA_BETA, C.EXP1_LAMBDA_FLOOR, C.EXP1_LAMBDA_AMPLITUDE)


def test_lambda_values_of_equation_25():
    lam = paper_lambda()
    assert lam(0.04) == pytest.approx(0.9825)
    assert lam(0.03) == pytest.approx(0.988, abs=5e-4)
    assert lam(0.05) == pytest.approx(0.977, abs=5e-4)
    assert 0.975 < lam(-1.0) <= 0.99 and 0.975 <= lam(1.0) < 0.9751


def test_lambda_derivative_matches_finite_difference():
    lam, dlam = paper_lambda(), logistic_lambda_derivative(C.EXP1_LAMBDA_C, C.EXP1_LAMBDA_BETA, 0.975, 0.015)
    h = 1e-7
    assert dlam(0.035) == pytest.approx((lam(0.035 + h) - lam(0.035 - h)) / (2 * h), rel=1e-5)
    assert dlam(0.035) < 0


def test_var_es_known_values():
    emp = EmpiricalLoss(np.arange(1, 101, dtype=float))
    assert emp.var(0.95) == 95.0
    assert emp.es(0.95) == pytest.approx(np.mean(np.arange(96, 101)))
    assert emp.es(0.0) == pytest.approx(50.5) and emp.es(1.0) == 100.0


def test_es_matches_rockafellar_uryasev_minimum():
    x = np.random.default_rng(0).standard_t(4, 400)
    emp = EmpiricalLoss(x)
    a = 0.9
    ru = min(v + np.mean(np.maximum(x - v, 0)) / (1 - a) for v in x)
    assert emp.es(a) == pytest.approx(ru)


def test_es_is_monotone_in_alpha():
    emp = EmpiricalLoss(np.random.default_rng(1).normal(size=300))
    levels = np.linspace(0.0, 0.999, 60)
    es = [emp.es(a) for a in levels]
    assert np.all(np.diff(es) >= -1e-12)


def test_lambda_es_is_fixed_point_and_sandwiched():
    x = np.random.default_rng(2).standard_t(3, 1250) * 0.01
    lam = paper_lambda()
    emp = EmpiricalLoss(x)
    es_lam, level = emp.lambda_es(lam)
    assert emp.es(lam(es_lam)) == pytest.approx(es_lam, abs=1e-9)
    assert emp.es(0.975) - 1e-12 <= es_lam <= emp.es(0.99) + 1e-12
    assert level == pytest.approx(lam(es_lam))
    assert 0.975 <= level <= 0.99


def test_lambda_var_definition_and_ratio():
    x = np.random.default_rng(3).standard_t(3, 1250) * 0.01
    lam = paper_lambda()
    emp = EmpiricalLoss(x)
    v = emp.lambda_var(lam)
    assert emp.cdf(v) >= lam(v) - 1e-12
    assert emp.cdf(v - 1e-6) < lam(v - 1e-6) + 1e-9
    assert emp.lambda_es(lam)[0] >= v


def test_constant_lambda_reduces_to_ordinary_es():
    emp = EmpiricalLoss(np.random.default_rng(4).normal(size=500))
    es_lam, level = emp.lambda_es(lambda x: 0.95)
    assert es_lam == pytest.approx(emp.es(0.95), abs=1e-9) and level == 0.95


def test_rolling_windows_have_no_lookahead_and_right_count():
    x = np.random.default_rng(5).normal(size=300) * 0.01
    lam = paper_lambda()
    out = rolling_risk(x, 100, lam, 0.975, 0.99)
    assert out.shape == (201, 5)
    changed = x.copy()
    changed[250:] += 1.0
    out2 = rolling_risk(changed, 100, lam, 0.975, 0.99)
    assert np.allclose(out[:100], out2[:100])  # windows ending before the change are unaffected


def test_invalid_inputs():
    with pytest.raises(ValueError):
        EmpiricalLoss(np.array([]))
    with pytest.raises(ValueError):
        EmpiricalLoss(np.arange(5.0)).var(0.0)
    with pytest.raises(ValueError):
        rolling_risk(np.arange(5.0), 10, paper_lambda(), 0.9, 0.99)


@pytest.mark.market_data
def test_index_slice_sandwich_and_ratio(index_losses):
    lam_pct = lambda x: paper_lambda()(x / 100.0)
    out = rolling_risk(index_losses.to_numpy(), 250, lam_pct, 0.975, 0.99)
    assert np.all(out[:, 3] - 1e-9 <= out[:, 1]) and np.all(out[:, 1] <= out[:, 4] + 1e-9)
    assert np.all(out[:, 1] > out[:, 0])
