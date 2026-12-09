# Guide for contributors and coding agents

Implements *Lambda Expected Shortfall* (Bellini, Huang, Wang, Wang, arXiv:2512.23139): Λ-VaR/Λ-ES, rolling S&P 500 study, mean-Λ-ES portfolio frontier, bisection vs Newton-bisection, newsvendor, sensitivity checks.

## Layout
- `src/config.py` — every experiment parameter (module-level constants, with source notes); `src/risk.py`, `portfolio.py`, `newsvendor.py`, `sensitivity.py` — flat library modules.
- `exp/exp1.py … exp5.py` — experiment scripts, run from the repository root as `python -m exp.expN` (paper configuration; no reduced mode exists).
- `data/data_loader.py` — the only place that loads market data (QuantX Dataloader for OHLCV; Massive REST for reference data). Keys are read from the environment / an uncommitted `.env` (see `.env.example`).
- `tests/` — pytest; tests using real data carry the `market_data` marker and are skipped without keys.
- `results/` — aggregate tables, static plots and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -m "not market_data"`; with keys also `python -m pytest -m market_data`
- All: `./reproduce.sh`

## Conventions
- Parameters only in `src/config.py`; data only through `data/`; caches outside the repository (`/tmp`).
- Never commit market data or date-indexed series derived from it; results hold aggregate metrics and static `.png` figures.
- Rerunning an experiment overwrites its files in `results/`; the numbers and verdicts in `results/RESULTS.md` must then be checked against the new files and updated by hand.
