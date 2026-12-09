# Λ Expected Shortfall — replication

Paper: *Lambda Expected Shortfall*, Bellini, Huang, Wang, Wang (arXiv:2512.23139).

The repository implements the empirical and numerical parts of the paper:

| Experiment | Paper | Script |
|---|---|---|
| Rolling-window Λ-VaR, Λ-ES and fixed-level ES on S&P 500 daily losses | Section 3.3, Figure 2 | `python -m exp.exp1` |
| Mean-Λ-ES frontier versus mean-ES frontiers, 442 S&P 500 stocks | Section 5.2, Proposition 6, Figure 3 | `python -m exp.exp2` |
| Λ-ES minimisation: bisection versus Newton-bisection | Section 5.3, Proposition 8, Figure 4 | `python -m exp.exp3` |
| Λ-ES newsvendor with additive fixed cost | Section 5.4 | `python -m exp.exp4` |
| Sensitivity: effective tail level and weight | Section 3.2, Propositions 4 and 5 | `python -m exp.exp5` |

## Layout
- `src/` — Λ function, empirical VaR/ES/Λ-VaR/Λ-ES (`risk.py`), portfolio LPs and Λ-ES minimisation (`portfolio.py`), newsvendor (`newsvendor.py`), sensitivity (`sensitivity.py`), parameters (`config.py`).
- `exp/` — one script per experiment. `tests/` — pytest suite. `data/data_loader.py` — market-data access. `results/` — aggregate tables, plots and `RESULTS.md`.

## Usage
```
pip install -r requirements.txt
cp .env.example .env   # fill DATALOADER_API_KEY and MASSIVE_API_KEY
python -m pytest -m "not market_data"   # unit tests (no network)
python -m pytest -m market_data         # tests on a small slice of real data
./reproduce.sh                          # tests and all experiments
```
Experiments 1–3 need the API keys; experiments 4–5 use synthetic inputs only. Downloads are cached under `/tmp/lambda_es_cache`. All experiments run in the paper's configuration (no `--full` flag is needed). Findings, deviations and non-reproduced items are in `results/RESULTS.md`.
