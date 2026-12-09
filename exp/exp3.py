"""Experiment 3 (Section 5.3): bisection versus Newton-bisection for the minimisation of Lambda-ES."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_portfolio_returns
from src import config as C
from src.portfolio import minimise_lambda_es
from src.risk import logistic_lambda, logistic_lambda_derivative

RESULTS = Path(__file__).resolve().parent.parent / "results"


def run_windows(returns: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Both algorithms on each rolling window; returns the LP counts per window and the first-window errors."""
    lam = logistic_lambda(C.PORT_LAMBDA_C, C.PORT_LAMBDA_BETA)
    dlam = logistic_lambda_derivative(C.PORT_LAMBDA_C, C.PORT_LAMBDA_BETA)
    rows, first = [], {}
    for w in range(C.EXP3_N_WINDOWS):
        s = C.EXP3_SHIFT * w
        losses = -returns[s:s + C.PORT_WINDOW]
        assert losses.shape[0] == C.PORT_WINDOW
        bis = minimise_lambda_es(losses, lam, dlam, "bisection", C.EXP3_TOL)
        new = minimise_lambda_es(losses, lam, dlam, "newton", C.EXP3_TOL)
        rows.append({"window": w + 1, "bisection_lps": bis.n_lps, "newton_lps": new.n_lps,
                     "v_bisection": bis.value, "v_newton": new.value, "alpha_star": new.alpha_star,
                     "abs_diff_v": abs(bis.value - new.value)})
        if w == 0:
            ref = minimise_lambda_es(losses, lam, dlam, "newton", C.EXP3_REFERENCE_TOL).value
            first = {"v_star": ref, "bisection": [abs(x - ref) for x in bis.trajectory],
                     "newton": [abs(x - ref) for x in new.trajectory], "newton_steps": new.newton_steps}
        print(rows[-1], flush=True)
    return pd.DataFrame(rows), first


def plot(df: pd.DataFrame, first: dict) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(df["window"], df["bisection_lps"], "o-", label="bisection")
    ax[0].plot(df["window"], df["newton_lps"], "s-", label="Newton-bisection")
    ax[0].set_xlabel("window"); ax[0].set_ylabel("ES minimizations (LPs)"); ax[0].set_title("(a) LPs per window"); ax[0].legend()
    for k, lab in [("bisection", "bisection"), ("newton", "Newton-bisection")]:
        ax[1].semilogy(range(1, len(first[k]) + 1), np.maximum(first[k], 1e-16), "o-", label=lab)
    ax[1].set_xlabel("evaluation k"); ax[1].set_ylabel("|x_k - v*|"); ax[1].set_title("(b) error in the first window"); ax[1].legend()
    fig.tight_layout(); fig.savefig(RESULTS / "exp3_figure4.png", dpi=130); plt.close(fig)


def main() -> None:
    returns, meta = load_portfolio_returns(C.PORT_UNIVERSE_SIZE, C.PORT_N_WEEKS, C.PORT_START, C.PORT_END,
                                           C.PORT_RANK_DATES, C.PORT_CANDIDATES, C.PORT_MAX_WEEKLY_RETURN)
    returns = returns.to_numpy()
    assert returns.shape[0] >= C.PORT_WINDOW + C.EXP3_SHIFT * (C.EXP3_N_WINDOWS - 1)
    df, first = run_windows(returns)
    summary = {}
    for m in ("bisection", "newton"):
        col = df[f"{m}_lps"]
        pmin, pmax, pavg, ptot = C.EXP3_PAPER_LPS[m]
        summary[m] = {"min": int(col.min()), "max": int(col.max()), "average": round(float(col.mean()), 2), "total": int(col.sum()),
                      "paper_min": pmin, "paper_max": pmax, "paper_average": pavg, "paper_total": ptot}
    summary["max_abs_diff_optimal_value"] = float(df["abs_diff_v"].max())
    summary["alpha_star_range"] = [float(df["alpha_star"].min()), float(df["alpha_star"].max())]
    summary["first_window"] = {"v_star": first["v_star"], "newton_step_flags": first["newton_steps"]}
    RESULTS.mkdir(exist_ok=True)
    df.round(10).to_csv(RESULTS / "exp3_lps_per_window.csv", index=False)
    pd.DataFrame({"k": range(1, max(len(first["bisection"]), len(first["newton"])) + 1)}).assign(
        bisection=pd.Series(first["bisection"]), newton=pd.Series(first["newton"])
    ).to_csv(RESULTS / "exp3_first_window_error.csv", index=False)
    (RESULTS / "exp3_summary.json").write_text(json.dumps(summary, indent=2))
    plot(df, first)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
