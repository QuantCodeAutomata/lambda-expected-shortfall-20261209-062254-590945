"""All experiment parameters (module-level constants)."""

# ---------------------------------------------------------------- Experiment 1 (Section 3.3)
EXP1_TICKER = "VFINX"  # dividend-adjusted daily closes used as the S&P 500 Total Return series (paper: ^SP500TR from Yahoo Finance)
EXP1_START = "1988-01-01"  # first day of the loss sample (Section 3.3)
EXP1_END = "2026-11-30"  # last day of the loss sample (Section 3.3: November 2026)
EXP1_WINDOW = 1250  # rolling window length in trading days (Section 3.3)
EXP1_SHIFT = 1  # shift between consecutive windows in days (Section 3.3)
EXP1_ALPHA_LOW = 0.975  # lower fixed ES level = lower end of the range of Lambda (Eq. 25)
EXP1_ALPHA_HIGH = 0.99  # upper fixed ES level = upper end of the range of Lambda (Eq. 25)
EXP1_LAMBDA_FLOOR = 0.975  # additive constant of Lambda in Eq. 25
EXP1_LAMBDA_AMPLITUDE = 0.015  # amplitude of the logistic part of Lambda in Eq. 25
EXP1_LAMBDA_C = 0.04  # logistic location c in decimal loss units (4%), Eq. 25
EXP1_LAMBDA_BETA = 194.6  # logistic steepness beta (per unit of decimal loss), Eq. 25
EXP1_YEAR_END_TABLE = [1995, 2000, 2005, 2010, 2015, 2020, 2025]  # years whose last window is tabulated (Figure 2)
EXP1_PAPER_YEAR_TABLE = {  # Figure 2 table: year -> (ES_0.99, ES_0.975, Lambda-ES, Lambda-VaR), in %
    1995: (2.9, 2.2, 2.8, 2.1), 2000: (3.6, 2.8, 3.3, 2.6), 2005: (3.9, 3.2, 3.5, 3.0),
    2010: (6.6, 5.0, 5.1, 3.9), 2015: (3.9, 3.0, 3.6, 2.8), 2020: (5.5, 4.1, 4.4, 3.2),
    2025: (5.8, 4.2, 4.5, 3.4),
}
EXP1_PAPER_COVID_JUMPS = {"ES_0.975": 0.49, "ES_0.99": 0.69, "LambdaES": 0.38}  # Section 3.3
EXP1_PAPER_RATIO_RANGE = (1.13, 1.47)  # range of ES_Lambda / VaR_Lambda (Section 3.3)
EXP1_PAPER_RATIO_MEDIAN = 1.28  # median of ES_Lambda / VaR_Lambda (Section 3.3)
EXP1_COVID_BEFORE = "2020-02-14"  # last window end before the crash (reference window; paper does not specify)
EXP1_COVID_AFTER = "2020-04-30"  # window end after the crash entered (paper does not specify)
EXP1_BISECTION_TOL = 1e-12  # bisection tolerance on x in percent units (paper does not specify)

# ---------------------------------------------------- Experiments 2 and 3 (Sections 5.2, 5.3)
PORT_UNIVERSE_SIZE = 442  # number of stocks (Section 5.2)
PORT_START = "2004-11-01"  # sample start (Section 5.2: November 2004)
PORT_END = "2016-04-30"  # sample end (Section 5.2: April 2016)
PORT_N_WEEKS = 595  # weekly return observations per stock (Section 5.3)
PORT_WINDOW = 260  # weeks in the estimation window (Sections 5.2, 5.3)
PORT_RANK_DATES = ["2004-10-18", "2004-10-19", "2004-10-20", "2004-10-21", "2004-10-22"]  # days used to rank stocks by dollar volume before the sample start
PORT_CANDIDATES = 800  # liquidity-ranked candidates loaded before the full-history filter
PORT_MAX_WEEKLY_RETURN = 2.0  # screen: stocks with a weekly return above 200% are treated as data defects (not specified in the paper)
PORT_LAMBDA_C = 0.0583  # logistic location in decimal weekly loss (Eq. 35)
PORT_LAMBDA_BETA = 119.9  # logistic steepness (Eq. 35)
PORT_WEIGHT_THRESHOLD = 1e-6  # weight above which a stock counts as held (paper does not specify)
PORT_ES_LEVELS = [0.90, 0.95, 0.99]  # fixed ES levels of the benchmark frontiers (Section 5.2)
PORT_BUDGET_GRID = [round(0.02 + 0.0005 * i, 4) for i in range(0, 61)]  # risk budgets ell, 2% to 5% (paper does not specify the grid)
PORT_TABLE_BUDGETS = [0.02, 0.03, 0.04, 0.05]  # budgets tabulated in Figure 3
PORT_PAPER_FRONTIER = {  # Figure 3: ell -> {label: (expected weekly return %, number of stocks)}
    0.03: {"ES_0.90": (0.50, 18), "ES_0.95": (0.37, 17), "ES_0.99": (0.27, 16), "LambdaES": (0.30, 19)},
    0.04: {"ES_0.90": (0.72, 14), "ES_0.95": (0.55, 14), "ES_0.99": (0.42, 12), "LambdaES": (0.72, 12)},
    0.05: {"ES_0.90": (0.87, 14), "ES_0.95": (0.72, 12), "ES_0.99": (0.56, 10), "LambdaES": (1.15, 6)},
}
PORT_PAPER_CROSSINGS = {0.95: 0.0337, 0.90: 0.04}  # Lambda-ES frontier crosses ES_alpha at ell (Section 5.2)
EXP3_SHIFT = 13  # shift between rolling windows in weeks (Section 5.3)
EXP3_N_WINDOWS = 26  # number of rolling windows (Section 5.3)
EXP3_TOL = 1e-6  # stopping rule |g(x)| <= tol (Figure 4 caption)
EXP3_PAPER_LPS = {"bisection": (11, 15, 14.0, 363), "newton": (4, 6, 5.3, 139)}  # (min, max, average, total) LPs, Section 5.3
EXP3_REFERENCE_TOL = 1e-13  # tolerance used to compute the reference value v* for the error trajectory

# ---------------------------------------------------------------- Experiment 4 (Section 5.4)
NV_DEMAND_MAX = 100.0  # upper end d_bar of the demand support (not specified in the paper)
NV_PRICE = 10.0  # selling price p (not specified in the paper)
NV_COST = 6.0  # unit cost c, 0 < c < p (not specified in the paper)
NV_LAMBDA_C = 20.0  # logistic location of Lambda in loss units (not specified in the paper)
NV_LAMBDA_BETA = 0.1  # logistic steepness of Lambda per loss unit (not specified in the paper)
NV_FIXED_COSTS = [float(v) for v in range(0, 61, 5)]  # grid of additive fixed losses ell (not specified in the paper)
NV_ES_LEVELS = [0.90, 0.95, 0.99]  # fixed ES levels used as benchmark (not specified in the paper)
NV_BRUTE_N = 20000  # equally weighted quantile points discretizing the demand in the brute-force check
NV_BRUTE_Q_STEP = 0.05  # grid step of the order q in the brute-force check
NV_BRUTE_Q_MAX = 40.0  # largest order in the brute-force grid (all optimal orders lie below it)

# ---------------------------------------------------------------- Experiment 5 (Section 3.2)
SENS_X_TILDE = 2.5  # target value of ES_Lambda(X) for X ~ N(0,1); fixes the logistic location c0 (not specified in the paper)
SENS_LAMBDA_BETA = 1.5  # logistic steepness beta of Lambda (not specified in the paper)
SENS_EPS_GRID = [10.0 ** (-k) for k in range(1, 9)]  # perturbation sizes (not specified in the paper)
SENS_GAMMA_BUMP_AMPLITUDE = 0.02  # amplitude of the localized bump perturbation Gamma_2 of Lambda (not specified in the paper)
SENS_GAMMA_BUMP_WIDTH = 1.0  # width of the bump Gamma_2 in loss units (not specified in the paper)
SENS_BETA_SWEEP = [0.01, 0.5, 1.5, 3.0, 6.0, 12.0]  # steepness values at fixed x~ and Lambda~ (beta = 0.01 is nearly flat; not specified in the paper)
