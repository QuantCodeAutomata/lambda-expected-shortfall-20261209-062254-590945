# Results: replication of "Lambda Expected Shortfall"

Paper: *Lambda Expected Shortfall*, Bellini, Huang, Wang, Wang (arXiv:2512.23139).
All numbers below come from the files in `results/` written by `python -m exp.exp1 … exp5`.

Verdict thresholds: *reproduced* = inside the paper's range or within 10% of the paper's value with the same sign and the qualitative result holds; *not reproduced* = opposite sign, more than 50% off, or a qualitative result fails; otherwise *partially reproduced*.

## Rolling-window Λ-VaR, Λ-ES and fixed-level ES on S&P 500 daily losses (Section 3.3, Figure 2)

Files: `exp1_summary.json`, `exp1_year_table.csv`, `exp1_figure2.png`.
Setup: losses = negative daily returns (simple, in %), Λ from Eq. (25), 8551 rolling windows of 1250 days shifted by one day (paper: 8550), 9800 losses from 1988-01 to 2026-11. Historical estimators, Λ-ES and Λ-VaR by bisection.

| Metric | Paper | This run | Verdict |
|---|---|---|---|
| ES_0.975 ≤ Λ-ES ≤ ES_0.99 in every window | holds | holds (`sandwich_holds_all_windows`) | reproduced |
| ES_Λ/VaR_Λ minimum | 1.13 | 1.126 | reproduced |
| ES_Λ/VaR_Λ maximum | 1.47 | 1.474 | reproduced |
| ES_Λ/VaR_Λ median | 1.28 | 1.277 | reproduced |
| Jump of ES_0.975 when COVID-19 enters the window | +49% | +49.2% | reproduced |
| Jump of ES_0.99 | +69% | +69.2% | reproduced |
| Jump of Λ-ES | +38% | +38.4% | reproduced |
| Λ-ES jump smaller than both fixed-level ES jumps (2008 crisis: Λ-ES +0.65 pp, ES_0.975 +0.84 pp, ES_0.99 +1.20 pp) | stabilising effect | holds | reproduced |
| Endogenous level in calm periods | 0.987–0.990 | 0.983–0.990 | partially reproduced |
| Endogenous level in windows with 2008 / COVID-19 | 0.976–0.980 | 0.976–0.988 (2008), 0.979–0.987 (COVID-19) | partially reproduced |
| Year table (windows ending in the last trading day of each year) | see below | see below | reproduced for 2010 and 2020 (ES_0.975, Λ-ES); partially reproduced for 2000, 2005, 2015 (differences 3–12%) and 1995, 2025 (−29% to −34%) |

Year table (ES_0.99 / ES_0.975 / Λ-ES / Λ-VaR, %), computed at the last window of each year versus the paper's table:

| Year | This run | Paper |
|---|---|---|
| 1995 | 2.06 / 1.67 / 2.04 / 1.54 | 2.9 / 2.2 / 2.8 / 2.1 |
| 2000 | 4.04 / 3.11 / 3.61 / 2.75 | 3.6 / 2.8 / 3.3 / 2.6 |
| 2005 | 3.60 / 2.97 / 3.40 / 2.85 | 3.9 / 3.2 / 3.5 / 3.0 |
| 2010 | 6.57 / 5.00 / 5.11 / 3.90 | 6.6 / 5.0 / 5.1 / 3.9 |
| 2015 | 3.77 / 2.90 / 3.43 / 2.55 | 3.9 / 3.0 / 3.6 / 2.8 |
| 2020 | 5.71 / 4.10 / 4.42 / 3.34 | 5.5 / 4.1 / 4.4 / 3.2 |
| 2025 | 3.83 / 3.07 / 3.54 / 2.91 | 5.8 / 4.2 / 4.5 / 3.4 |

`exp1_year_table.csv` also lists, for each row, the window ending within ±1 year of the stated year whose four values are closest to the paper's row; the largest absolute difference there is 0.03–0.10 pp (e.g. 2010: window ending 2009-04-20, 0.035 pp). The paper does not state which window each year label refers to, so the year-end reading is an interpretation; the cause of the differences for the other years was not identified.

## Mean-Λ-ES efficient frontier versus mean-ES frontiers on 442 stocks (Section 5.2, Proposition 6, Figure 3)

Files: `exp2_summary.json`, `exp2_table.csv`, `exp2_frontier_by_budget.csv`, `exp2_frontiers.png`.
The Λ-ES constraint is replaced by the ES constraint at level Λ(ℓ) (Proposition 6) and each frontier point is a linear program (Rockafellar–Uryasev), budgets 2%–5% in steps of 0.05%.

| Metric | Paper | This run | Verdict |
|---|---|---|---|
| Proposition 6: Λ-ES of the optimal portfolio equals the budget | equality | max deviation 4.2e-15 | reproduced |
| Crossing of the Λ-ES frontier with ES_0.95 | ℓ ≈ 3.37% | 3.374% | reproduced |
| Crossing with ES_0.90 | ℓ ≈ 4% | 3.997% | reproduced |
| Λ-ES frontier between the ES_0.95 and ES_0.90 frontiers for budgets with Λ(ℓ) in (0.90, 0.95) | holds | holds for all 13 budgets checked | reproduced |
| Optimal return at ℓ = 3% (ES_0.90 / ES_0.95 / ES_0.99 / Λ-ES), % | 0.50 / 0.37 / 0.27 / 0.30 | 0.374 / infeasible / infeasible / infeasible | not reproduced |
| Optimal return at ℓ = 4%, % | 0.72 / 0.55 / 0.42 / 0.72 | 0.535 / 0.383 / 0.231 / 0.535 | partially reproduced (−26% to −45%) |
| Optimal return at ℓ = 5%, % | 0.87 / 0.72 / 0.56 / 1.15 | 0.640 / 0.518 / 0.351 / 0.873 | partially reproduced (−24% to −37%) |
| Number of stocks at ℓ = 3 / 4 / 5% for Λ-ES | 19 / 12 / 6 | – (infeasible) / 11 / 4 | partially reproduced (concentration increases with ℓ, as in the paper) |

The ordering ES_0.99 < ES_0.95 < ES_0.90 of the frontiers holds. At ℓ = 2% every problem is infeasible and at 3% only ES_0.90 is feasible: on this data the minimal attainable ES (Section 5.3 first window, Λ-ES optimum 3.25%) exceeds 3%. The weekly returns are not the benchmark file of the paper (see deviations); the cause of the level difference was not isolated by a run.

## Minimisation of Λ-ES over long-only portfolios: bisection versus Newton-bisection (Section 5.3, Proposition 8, Figure 4)

Files: `exp3_summary.json`, `exp3_lps_per_window.csv`, `exp3_first_window_error.csv`, `exp3_figure4.png`. 26 windows of 260 weeks shifted by 13 weeks, stopping rule |g(x)| ≤ 1e-6.

| Metric (LPs per window) | Paper | This run | Verdict |
|---|---|---|---|
| Bisection range | 11–15 | 12–16 | partially reproduced |
| Bisection average / total | 14.0 / 363 | 14.88 / 387 (+6%) | reproduced |
| Newton-bisection range | 4–6 | 2–5 | partially reproduced |
| Newton-bisection average / total | 5.3 / 139 | 3.54 / 92 (−33%) | partially reproduced |
| Newton-bisection needs fewer LPs than bisection in every window | holds | holds | reproduced |
| Both methods agree on v* | within 1e-6 | max difference 9.9e-7 | reproduced |
| Quadratic convergence of the Newton steps in window 1 | after two bisection steps | after one bisection step: errors 2.0e-2, 3.6e-3, 9.9e-5, 4.4e-7 (bisection: 2.0e-2, 8.0e-3, 2.2e-3, 6.9e-4, …) | partially reproduced |

## Λ-ES newsvendor with additive fixed cost (Section 5.4)

Files: `exp4_summary.json`, `exp4_newsvendor_by_fixed_cost.csv`, `exp4_newsvendor.png`.
The paper gives no numbers; setting: demand U[0, 100], p = 10, c = 6, Λ(x) = 1/(1+exp(0.1(x−20))).

| Property | Result | Verdict |
|---|---|---|
| Optimal ES_α order is constant in ℓ | holds | reproduced |
| q*(ℓ), v*(ℓ) strictly increasing in ℓ, Λ(v*(ℓ)) decreasing | holds (q* from 2.85 to the cap 20.0 on the grid) | reproduced |
| Closed form ψ_ℓ(α) vs brute force / quadrature | max abs. error 8.0e-7 | reproduced |
| v* vs brute-force minimisation over q | max abs. error 1.3e-4 | reproduced |
| q* vs brute-force minimisation | max abs. error 0.025 (q grid step 0.05) | reproduced |

## Numerical validation of the Λ-ES sensitivity analysis (Section 3.2, Propositions 4 and 5)

Files: `exp5_summary.json`, `exp5_finite_differences.csv`, `exp5_beta_sweep.csv`, `exp5_sensitivity_errors.png`.
The paper gives no numbers; setting: X ~ N(0,1), Λ(x) = 1/(1+exp(1.5(x−5.2428))), giving x̃ = 2.5, Λ̃ = 0.9839, ṽ = 2.142, t_Λ = 0.9754, s_Λ = 40.7 ≤ 1/(1−Λ̃) = 62.2.

| Check | Best absolute error over the ε grid | Verdict |
|---|---|---|
| Prop. 4(i), Z ∈ {1, X, X², max(X,0)} | 2.5e-9 – 3.0e-7 | reproduced |
| Prop. 4(ii), Wasserstein direction Z₀ | 2.5e-5 | reproduced |
| Prop. 5, Γ = Λ(1−Λ) and a bump at x̃ | 2.0e-8, 3.2e-8 | reproduced |
| s_Λ ≤ 1/(1−Λ̃), t_Λ ≤ Λ̃ | hold | reproduced |
| s_Λ decreases in β; flat-Λ limit ratio s_Λ(1−Λ̃) | decreasing; 0.996 | reproduced |

## Deviations from the paper

- **Index data (Section 3.3).** The paper uses ^SP500TR closes from Yahoo Finance. This run uses the dividend-adjusted closes of VFINX (Vanguard 500 Index Fund) as total-return proxy, served by the Dataloader with `data_source` = yahoo (`exp1_summary.json`). Daily returns differ slightly from the index. The sample 1988-01-01 to 2026-11-30 gives 9800 losses and 8551 windows (paper: 8550).
- **Stock data (Sections 5.2, 5.3).** The paper uses the published benchmark file of Bruni et al. (2016), the weekly returns of 442 S&P 500 constituents (November 2004 – April 2016). The file could not be retrieved, and historical index membership is not available from the data providers. The universe is instead built from reference data: common stocks listed at 2004-11-01 (including names delisted later), ranked by mean dollar volume on five days in October 2004; the first 800 are loaded and the 442 most liquid ones with a complete 595-week history are kept (rank of the last kept stock: 756). Two stocks with a weekly return above 200% (FRO, EP) are screened out as data defects. Weekly returns are computed from the last daily close of each calendar week of dividend- and split-adjusted prices. This universe is not the S&P 500 constituent set and its sample volatility is higher (mean weekly standard deviation of the first 260 weeks about 5.9%); the level differences of Figure 3 and the LP counts of Figure 4 may stem from it, but this was not tested.
- **Yearly table (Figure 2).** The paper does not say which window each year label denotes; the table above uses the last window of the year.
- **Λ-VaR/Λ-ES tolerances.** The paper gives no bisection tolerance for the daily study; 1e-12 (in percent) was used. The number of stocks is counted with a weight threshold of 1e-6, which the paper does not specify.
- **Budget grid (Figure 3).** The paper does not specify the grid of risk budgets; 2%–5% in steps of 0.05% was used.
- **Illustrative settings (Sections 3.2, 5.4).** The paper gives no parameters for the sensitivity and newsvendor examples; the settings listed above are our choices.
- **Λ-ES LP count (Section 5.3).** Counting differs from the paper by about one LP for bisection and by about two for Newton-bisection (see table); the cause was not identified.

## Not reproduced

- Figure 3 table entries at ℓ = 2% and 3% (every problem infeasible at 2%; only ES_0.90 feasible at 3%) and the exact optimal returns and stock counts at ℓ = 4–5% (partially reproduced, level 24–45% below the paper): the paper's benchmark file is not available.
- The exact LP counts of Figure 4 (Newton-bisection average 5.3 / total 139) and the error trajectory of window 1: only qualitatively reproduced.
- Year-end entries of the Figure 2 table for 1995 and 2025 (29–34% below the paper); the cause was not identified.
