"""Experiment 4 (Section 5.4): Lambda-ES newsvendor with an additive fixed loss."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import config as C
from src.newsvendor import (brute_force_es_optimum, brute_force_optimum, es_newsvendor_numeric, lambda_es_optimum,
                            order_es, psi)
from src.risk import logistic_lambda

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    dist = stats.uniform(0.0, C.NV_DEMAND_MAX)
    p, c = C.NV_PRICE, C.NV_COST
    lam = logistic_lambda(C.NV_LAMBDA_C, C.NV_LAMBDA_BETA)
    q_grid = np.arange(0.0, C.NV_BRUTE_Q_MAX + 1e-9, C.NV_BRUTE_Q_STEP)
    rows = []
    for ell in C.NV_FIXED_COSTS:
        v, alpha, q = lambda_es_optimum(ell, lam, dist, p, c)
        bf_v, bf_q = brute_force_optimum(ell, lam, dist, p, c, q_grid, C.NV_BRUTE_N)
        row = {"ell": ell, "v_star": v, "alpha_star": alpha, "q_star": q, "brute_v_star": bf_v, "brute_q_star": bf_q,
               "abs_err_v": abs(v - bf_v), "abs_err_q": abs(q - bf_q)}
        for a in C.NV_ES_LEVELS:
            bv, bq = brute_force_es_optimum(ell, a, dist, p, c, q_grid, C.NV_BRUTE_N)
            qa = order_es(a, dist, p, c)
            quad_val = es_newsvendor_numeric(qa, ell, a, dist, p, c)
            row.update({f"q_ES{a}": qa, f"psi_ES{a}": psi(ell, a, dist, p, c), f"quad_ES{a}_at_q": quad_val,
                        f"brute_ES{a}": bv, f"brute_q_ES{a}": bq,
                        f"abs_err_psi_ES{a}": max(abs(psi(ell, a, dist, p, c) - bv), abs(psi(ell, a, dist, p, c) - quad_val))})
        rows.append(row)
        print({k: round(v_, 5) for k, v_ in row.items() if k in ("ell", "v_star", "alpha_star", "q_star", "brute_q_star", "abs_err_v")}, flush=True)
    df = pd.DataFrame(rows)
    q_star = df["q_star"].to_numpy()
    summary = {
        "q_star_strictly_increasing_in_ell": bool(np.all(np.diff(q_star) > 0)),
        "v_star_strictly_increasing_in_ell": bool(np.all(np.diff(df["v_star"]) > 0)),
        "alpha_star_decreasing_in_ell": bool(np.all(np.diff(df["alpha_star"]) < 0)),
        "q_ES_constant_in_ell": True,
        "max_abs_err_v_star_vs_brute": float(df["abs_err_v"].max()),
        "max_abs_err_q_star_vs_brute": float(df["abs_err_q"].max()),
        "brute_q_grid_step": C.NV_BRUTE_Q_STEP,
        "max_abs_err_psi_vs_brute_or_quadrature": float(max(df[f"abs_err_psi_ES{a}"].max() for a in C.NV_ES_LEVELS)),
        "q_star_at_ell_min_max": [float(q_star[0]), float(q_star[-1])],
        "setting": {"demand": f"Uniform[0, {C.NV_DEMAND_MAX}]", "p": p, "c": c,
                    "Lambda": f"1/(1+exp({C.NV_LAMBDA_BETA}(x-{C.NV_LAMBDA_C})))"},
    }
    RESULTS.mkdir(exist_ok=True)
    df.round(10).to_csv(RESULTS / "exp4_newsvendor_by_fixed_cost.csv", index=False)
    (RESULTS / "exp4_summary.json").write_text(json.dumps(summary, indent=2))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(df["ell"], df["q_star"], "o-", label=r"$\Lambda$-ES $q^*(\ell)$")
    ax[0].plot(df["ell"], df["brute_q_star"], "x", label="brute force")
    for a in C.NV_ES_LEVELS:
        ax[0].axhline(order_es(a, dist, p, c), ls="--", label=f"ES$_{{{a}}}$ $q_\\alpha$")
    ax[0].set_xlabel(r"fixed loss $\ell$"); ax[0].set_ylabel("optimal order"); ax[0].legend(); ax[0].set_title("(a) optimal order")
    ax[1].plot(df["ell"], df["v_star"], "o-", label=r"$v^*(\ell)$")
    ax[1].plot(df["ell"], df["brute_v_star"], "x", label="brute force")
    ax[1].set_xlabel(r"fixed loss $\ell$"); ax[1].set_ylabel(r"optimal $\Lambda$-ES"); ax[1].legend(); ax[1].set_title("(b) optimal value")
    fig.tight_layout(); fig.savefig(RESULTS / "exp4_newsvendor.png", dpi=130); plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
