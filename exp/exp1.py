"""Experiment 1 (Section 3.3): rolling-window Lambda-VaR, Lambda-ES and fixed-level ES of S&P 500 daily losses."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_index_total_return_proxy
from src import config as C
from src.risk import logistic_lambda, rolling_risk

RESULTS = Path(__file__).resolve().parent.parent / "results"
COLS = ["LambdaVaR", "LambdaES", "level", "ES_0.975", "ES_0.99"]


def compute_series() -> tuple[pd.DataFrame, dict]:
    """Rolling risk table indexed by window-end date, plus load metadata."""
    close, meta = load_index_total_return_proxy(C.EXP1_START, C.EXP1_END, C.EXP1_TICKER)
    losses = -(close.pct_change().dropna()) * 100.0  # percent
    lam_dec = logistic_lambda(C.EXP1_LAMBDA_C, C.EXP1_LAMBDA_BETA, C.EXP1_LAMBDA_FLOOR, C.EXP1_LAMBDA_AMPLITUDE)
    lam_pct = lambda x: lam_dec(x / 100.0)  # losses in percent, Lambda in decimals
    res = rolling_risk(losses.to_numpy(), C.EXP1_WINDOW, lam_pct, C.EXP1_ALPHA_LOW,
                       C.EXP1_ALPHA_HIGH, C.EXP1_SHIFT, C.EXP1_BISECTION_TOL)
    ends = losses.index[C.EXP1_WINDOW - 1::C.EXP1_SHIFT]
    return pd.DataFrame(res, index=ends, columns=COLS), {"n_losses": len(losses), "meta": meta}


def jump(df: pd.DataFrame, before: str, after: str) -> dict:
    """Relative increase of each series between the last window ending <= before and <= after."""
    a, b = df.loc[:before].iloc[-1], df.loc[:after].iloc[-1]
    return {k: float(b[c] / a[c] - 1) for k, c in [("ES_0.975", "ES_0.975"), ("ES_0.99", "ES_0.99"), ("LambdaES", "LambdaES")]}


def summarize(df: pd.DataFrame, info: dict) -> dict:
    """Aggregate statistics compared with the paper."""
    tol = 1e-9
    sandwich = bool(((df["ES_0.975"] - tol <= df["LambdaES"]) & (df["LambdaES"] <= df["ES_0.99"] + tol)).all())
    ratio = df["LambdaES"] / df["LambdaVaR"]
    crisis = df.loc["2008-09-15":"2013-09-14"]  # windows containing the 2008 crisis
    covid = df.loc["2020-03-01":"2025-02-28"]  # windows containing the COVID-19 crash
    calm = df.loc["1993-01-01":"2007-12-31"]
    daily_covid = df.loc["2020-02-15":"2020-04-30"]
    out = {
        "n_windows": len(df), "first_window_end": str(df.index[0].date()), "last_window_end": str(df.index[-1].date()),
        "n_losses": info["n_losses"], "sandwich_holds_all_windows": sandwich,
        "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()), "ratio_median": float(ratio.median()),
        "level_calm_min": float(calm["level"].min()), "level_calm_max": float(calm["level"].max()),
        "level_2008_windows_min": float(crisis["level"].min()), "level_2008_windows_max": float(crisis["level"].max()),
        "level_covid_windows_min": float(covid["level"].min()), "level_covid_windows_max": float(covid["level"].max()),
        "covid_jump_reference_windows": jump(df, C.EXP1_COVID_BEFORE, C.EXP1_COVID_AFTER),
        "covid_jump_max_over_crash_period": {k: float(daily_covid[c].max() / df.loc[:C.EXP1_COVID_BEFORE].iloc[-1][c] - 1)
                                             for k, c in [("ES_0.975", "ES_0.975"), ("ES_0.99", "ES_0.99"), ("LambdaES", "LambdaES")]},
        "crisis2008_jump": jump(df, "2008-09-12", "2008-12-31"),
        "std_daily_change_pct": {c: float(df[c].diff().std()) for c in ["ES_0.975", "ES_0.99", "LambdaES"]},
        "data_source": {t["ticker"]: t.get("data_source") for t in info["meta"]["ticker_details"]},
    }
    return out


def year_table(df: pd.DataFrame) -> pd.DataFrame:
    """Last window of each tabulated year (Figure 2 table), in percent, and the window within +-1 year that is closest to the paper row."""
    rows = []
    for y in C.EXP1_YEAR_END_TABLE:
        r = df.loc[:f"{y}-12-31"].iloc[-1]
        p = C.EXP1_PAPER_YEAR_TABLE[y]
        cols = ["ES_0.99", "ES_0.975", "LambdaES", "LambdaVaR"]
        near = df.loc[f"{y - 1}-01-01":f"{y + 1}-12-31", cols]
        gap = (near - np.array(p)).abs().max(axis=1)
        rows.append({"year": y, "closest_window_end": str(gap.idxmin().date()), "closest_max_abs_diff": gap.min(), "ES_0.99": r["ES_0.99"], "ES_0.975": r["ES_0.975"], "LambdaES": r["LambdaES"],
                     "LambdaVaR": r["LambdaVaR"], "paper_ES_0.99": p[0], "paper_ES_0.975": p[1],
                     "paper_LambdaES": p[2], "paper_LambdaVaR": p[3]})
    return pd.DataFrame(rows).round(3)


def plot(df: pd.DataFrame) -> None:
    """Figure 2: the four series and the endogenous level."""
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for c, lab in [("ES_0.99", "ES 0.99"), ("LambdaES", "Λ-ES"), ("ES_0.975", "ES 0.975"), ("LambdaVaR", "Λ-VaR")]:
        ax[0].plot(df.index, df[c], label=lab, lw=1)
    ax[0].set_ylabel("loss (%)"); ax[0].set_title("Λ-VaR, Λ-ES and ES in rolling windows of 1250 days"); ax[0].legend()
    ax[1].plot(df.index, df["level"], color="k", lw=1)
    ax[1].set_ylabel("Λ(ES_Λ)"); ax[1].set_xlabel("window end"); ax[1].set_title("Endogenous confidence level")
    fig.tight_layout(); fig.savefig(RESULTS / "exp1_figure2.png", dpi=130); plt.close(fig)


def main() -> None:
    df, info = compute_series()
    summary = summarize(df, info)
    yt = year_table(df)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp1_summary.json").write_text(json.dumps(summary, indent=2))
    yt.to_csv(RESULTS / "exp1_year_table.csv", index=False)
    plot(df)
    print(json.dumps(summary, indent=2)); print(yt.to_string(index=False))


if __name__ == "__main__":
    main()
