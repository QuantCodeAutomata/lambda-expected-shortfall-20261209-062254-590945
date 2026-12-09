"""Experiment 2 (Section 5.2): mean-Lambda-ES frontier versus mean-ES frontiers on 442 S&P 500 stocks."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_portfolio_returns
from src import config as C
from src.portfolio import max_return_given_es
from src.risk import EmpiricalLoss, logistic_lambda

RESULTS = Path(__file__).resolve().parent.parent / "results"


def load_window() -> tuple[np.ndarray, dict]:
    """First ``PORT_WINDOW`` weekly return rows (weeks x stocks) of the portfolio universe, and load metadata."""
    returns, meta = load_portfolio_returns(C.PORT_UNIVERSE_SIZE, C.PORT_N_WEEKS, C.PORT_START, C.PORT_END,
                                           C.PORT_RANK_DATES, C.PORT_CANDIDATES, C.PORT_MAX_WEEKLY_RETURN)
    return returns.iloc[:C.PORT_WINDOW].to_numpy(), meta


def frontiers(returns: np.ndarray, budgets: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Maximal expected weekly return and number of held stocks for each budget and each ES level (Lambda-ES included)."""
    lam = logistic_lambda(C.PORT_LAMBDA_C, C.PORT_LAMBDA_BETA)
    losses, mu = -returns, returns.mean(axis=0)
    ret, cnt, check = {}, {}, {}
    for ell in budgets:
        for label, alpha in [("LambdaES", lam(ell))] + [(f"ES_{a:.2f}", a) for a in C.PORT_ES_LEVELS]:
            sol = max_return_given_es(losses, mu, alpha, ell)
            ret[(ell, label)] = np.nan if sol is None else sol.value
            cnt[(ell, label)] = np.nan if sol is None else int((sol.theta > C.PORT_WEIGHT_THRESHOLD).sum())
            if label == "LambdaES" and sol is not None:  # Proposition 6: ES_Lambda(theta'L) <= ell
                check[ell] = EmpiricalLoss(losses @ sol.theta).lambda_es(lam, 1e-14)[0]
    r = pd.Series(ret).unstack()
    n = pd.Series(cnt).unstack()
    r.index.name = n.index.name = "budget"
    r["lambda_es_of_optimum"] = pd.Series(check)
    return r, n


def analytic_crossing(alpha: float) -> float:
    """Budget at which Lambda(ell) = alpha, i.e. where the Lambda-ES frontier equals the ES_alpha frontier (Prop. 6)."""
    return C.PORT_LAMBDA_C + np.log((1 - alpha) / alpha) / C.PORT_LAMBDA_BETA


def plot(r: pd.DataFrame, crossings: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for c in ["ES_0.90", "ES_0.95", "ES_0.99", "LambdaES"]:
        ax.plot(100 * r.index, 100 * r[c], label=c.replace("LambdaES", "Λ-ES").replace("_", " "), lw=2 if c == "LambdaES" else 1.2)
    for a, ell in crossings.items():
        ax.axvline(100 * ell, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("risk budget ℓ (% weekly loss)"); ax.set_ylabel("maximal expected weekly return (%)")
    ax.set_title("Mean-Λ-ES and mean-ES efficient frontiers (442 stocks, 260 weeks)"); ax.legend()
    fig.tight_layout(); fig.savefig(RESULTS / "exp2_frontiers.png", dpi=130); plt.close(fig)


def main() -> None:
    returns, meta = load_window()
    budgets = C.PORT_BUDGET_GRID
    r, n = frontiers(returns, budgets)
    lam = logistic_lambda(C.PORT_LAMBDA_C, C.PORT_LAMBDA_BETA)
    crossings = {a: analytic_crossing(a) for a in (0.95, 0.90)}
    extra = sorted(set(round(float(v), 6) for v in crossings.values()) - set(budgets))
    rx, nx = frontiers(returns, extra)
    full_r, full_n = pd.concat([r, rx]).sort_index(), pd.concat([n, nx]).sort_index()
    xr = {}
    for a, ell in crossings.items():
        row = full_r.loc[round(float(ell), 6)]
        xr[f"{a:.2f}"] = {"budget": float(ell), "LambdaES_return": float(row["LambdaES"]),
                          f"ES_{a:.2f}_return": float(row[f"ES_{a:.2f}"]),
                          "abs_diff": float(abs(row["LambdaES"] - row[f"ES_{a:.2f}"]))}
    tab = []
    for ell in C.PORT_TABLE_BUDGETS:
        for c in ["ES_0.90", "ES_0.95", "ES_0.99", "LambdaES"]:
            p = C.PORT_PAPER_FRONTIER.get(ell, {}).get(c, (np.nan, np.nan))
            tab.append({"budget": ell, "method": c, "return_pct": 100 * full_r.loc[ell, c], "n_stocks": full_n.loc[ell, c],
                        "paper_return_pct": p[0], "paper_n_stocks": p[1]})
    tab = pd.DataFrame(tab).round(4)
    prop6_gap = float((full_r["lambda_es_of_optimum"] - full_r.index.to_series()).max())
    summary = {"n_weeks": int(returns.shape[0]), "n_stocks": int(returns.shape[1]), "crossings": xr,
               "prop6_max_LambdaES_minus_budget": prop6_gap,
               "lambda_between_ES95_and_ES90_for_budgets_with_level_in_0.90_0.95": {
                   f"{ell:.4f}": bool(full_r.loc[ell, "ES_0.95"] - 1e-9 <= full_r.loc[ell, "LambdaES"] <= full_r.loc[ell, "ES_0.90"] + 1e-9)
                   for ell in full_r.index if 0.90 <= lam(ell) <= 0.95},
               "screened_out": meta.get("screened_out"), "n_candidates": meta.get("n_candidates"),
               "n_complete": meta.get("n_complete"), "last_kept_rank": meta.get("last_kept_rank")}
    RESULTS.mkdir(exist_ok=True)
    tab.to_csv(RESULTS / "exp2_table.csv", index=False)
    full_r.drop(columns="lambda_es_of_optimum").round(6).to_csv(RESULTS / "exp2_frontier_by_budget.csv")
    (RESULTS / "exp2_summary.json").write_text(json.dumps(summary, indent=2))
    plot(full_r, crossings)
    print(json.dumps(summary, indent=2)); print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
