"""Experiment 5 (Section 3.2): numerical validation of Propositions 4 and 5 (effective tail level and weight)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import quad

from src import config as C
from src.risk import logistic_lambda, logistic_lambda_derivative
from src.sensitivity import es_transformed, lambda_es_normal, logistic_location, tail_quantities

RESULTS = Path(__file__).resolve().parent.parent / "results"
Z_FUNCTIONS = {"1": lambda x: 1.0, "X": lambda x: x, "X^2": lambda x: x * x, "max(X,0)": lambda x: max(x, 0.0)}


def gateaux_rows(lam, tq) -> list[dict]:
    """Proposition 4(i): (ES_Lambda(X + eps Z) - x~)/eps versus s_Lambda E[Z 1{X > v~}]."""
    rows = []
    for name, z in Z_FUNCTIONS.items():
        ez = quad(lambda x: z(x) * stats.norm.pdf(x), tq.v_tilde, np.inf, epsabs=1e-14, epsrel=1e-13)[0]
        theory = tq.s * ez
        for eps in C.SENS_EPS_GRID:
            es_a = lambda a, z=z, eps=eps: es_transformed(a, z, eps)
            fd = (lambda_es_normal(lam, es_a) - tq.x_tilde) / eps
            rows.append({"test": "i_gateaux", "case": f"Z={name}", "eps": eps, "finite_difference": fd, "theory": theory,
                         "abs_error": abs(fd - theory)})
    return rows


def wasserstein_rows(lam, tq) -> list[dict]:
    """Proposition 4(ii): slope of ES_Lambda(X + eps 1{X > v~}/(1 - Lambda~)) against eps, which converges to s_Lambda."""
    rows = []
    zero = lambda x: 0.0
    for eps in C.SENS_EPS_GRID:
        es_a = lambda a, eps=eps: es_transformed(a, zero, 0.0, jump_at=tq.v_tilde, jump=eps / (1.0 - tq.lam_tilde))
        fd = (lambda_es_normal(lam, es_a) - tq.x_tilde) / eps
        w1 = eps * stats.norm.sf(tq.v_tilde) / (1.0 - tq.lam_tilde)
        rows.append({"test": "ii_wasserstein", "case": "Z0=1{X>v}/(1-Lambda~)", "eps": eps, "finite_difference": fd,
                     "theory": tq.s, "abs_error": abs(fd - tq.s), "w1_distance_over_eps": w1 / eps})
    return rows


def lambda_perturbation_rows(lam, dlam, tq) -> list[dict]:
    """Proposition 5: (ES_{Lambda + eps Gamma}(X) - x~)/eps versus s_Lambda Gamma(x~)(x~ - v~)."""
    gammas = {
        "Gamma=Lambda(1-Lambda)": lambda x: lam(x) * (1.0 - lam(x)),
        "Gamma=bump at x~": lambda x: C.SENS_GAMMA_BUMP_AMPLITUDE * np.exp(-(((x - tq.x_tilde) / C.SENS_GAMMA_BUMP_WIDTH) ** 2)),
    }
    grid = np.linspace(-3.0, 8.0, 2201)
    rows = []
    for name, g in gammas.items():
        theory = tq.s * g(tq.x_tilde) * (tq.x_tilde - tq.v_tilde)
        for eps in C.SENS_EPS_GRID:
            lam_eps = lambda x, g=g, eps=eps: lam(x) + eps * g(x)
            vals = np.array([lam_eps(x) for x in grid])
            assert np.all(np.diff(vals) <= 1e-15) and vals.min() >= 0 and vals.max() <= 1, "Lambda + eps Gamma must stay decreasing in [0,1]"
            fd = (lambda_es_normal(lam_eps) - tq.x_tilde) / eps
            rows.append({"test": "iii_lambda_perturbation", "case": name, "eps": eps, "finite_difference": fd, "theory": theory,
                         "abs_error": abs(fd - theory)})
    return rows


def beta_sweep() -> pd.DataFrame:
    """Effective tail weight versus the steepness of Lambda (flat Lambda gives 1/(1 - Lambda~))."""
    out = []
    for beta in C.SENS_BETA_SWEEP:
        c0 = logistic_location(C.SENS_X_TILDE, beta)
        lam, dlam = logistic_lambda(c0, beta), logistic_lambda_derivative(c0, beta)
        tq = tail_quantities(lam, dlam)
        out.append({"beta": beta, "x_tilde": tq.x_tilde, "lambda_tilde": tq.lam_tilde, "gap_x_minus_v": tq.x_tilde - tq.v_tilde,
                    "abs_lambda_prime": abs(dlam(tq.x_tilde)), "t_lambda": tq.t, "s_lambda": tq.s,
                    "one_over_1_minus_lambda_tilde": 1.0 / (1.0 - tq.lam_tilde)})
    return pd.DataFrame(out)


def plot(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for k, (test, title) in enumerate([("i_gateaux", "(i) Gateaux derivative"), ("ii_wasserstein", "(ii) Wasserstein ball"),
                                       ("iii_lambda_perturbation", "(iii) perturbation of Lambda")]):
        for case, g in df[df.test == test].groupby("case"):
            ax[k].loglog(g["eps"], np.maximum(g["abs_error"], 1e-16), "o-", label=case)
        ax[k].set_title(title); ax[k].set_xlabel(r"$\epsilon$"); ax[k].set_ylabel("|finite difference - theory|"); ax[k].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(RESULTS / "exp5_sensitivity_errors.png", dpi=130); plt.close(fig)


def main() -> None:
    c0 = logistic_location(C.SENS_X_TILDE, C.SENS_LAMBDA_BETA)
    lam, dlam = logistic_lambda(c0, C.SENS_LAMBDA_BETA), logistic_lambda_derivative(c0, C.SENS_LAMBDA_BETA)
    tq = tail_quantities(lam, dlam)
    assert tq.t <= tq.lam_tilde and tq.s <= 1.0 / (1.0 - tq.lam_tilde)
    df = pd.DataFrame(gateaux_rows(lam, tq) + wasserstein_rows(lam, tq) + lambda_perturbation_rows(lam, dlam, tq))
    sweep = beta_sweep()
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "exp5_finite_differences.csv", index=False)
    sweep.to_csv(RESULTS / "exp5_beta_sweep.csv", index=False)
    summary = {
        "setting": {"X": "N(0,1)", "Lambda": f"1/(1+exp({C.SENS_LAMBDA_BETA}(x-{c0:.4f})))"},
        "x_tilde": tq.x_tilde, "lambda_tilde": tq.lam_tilde, "v_tilde": tq.v_tilde, "t_lambda": tq.t, "s_lambda": tq.s,
        "s_le_1_over_1_minus_lambda_tilde": bool(tq.s <= 1.0 / (1.0 - tq.lam_tilde)), "t_le_lambda_tilde": bool(tq.t <= tq.lam_tilde),
        "best_abs_error": {f"{t}|{c}": float(g["abs_error"].min()) for (t, c), g in df.groupby(["test", "case"])},
        "abs_error_at_eps_1e-4": {f"{t}|{c}": float(g.loc[np.isclose(g["eps"], 1e-4), "abs_error"].iloc[0]) for (t, c), g in df.groupby(["test", "case"])},
        "sweep_s_decreasing_in_beta": bool(np.all(np.diff(sweep["s_lambda"]) < 0)),
        "sweep_flat_limit_ratio": float(sweep["s_lambda"].iloc[0] * (1.0 - sweep["lambda_tilde"].iloc[0])),
    }
    (RESULTS / "exp5_summary.json").write_text(json.dumps(summary, indent=2))
    plot(df)
    print(json.dumps(summary, indent=2)); print(sweep.round(4).to_string())


if __name__ == "__main__":
    main()
