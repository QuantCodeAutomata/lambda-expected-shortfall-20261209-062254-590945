#!/usr/bin/env bash
# Runs the tests and all experiments; results are written to results/.
set -e
python -m pytest -m "not market_data"
for e in exp1 exp2 exp3 exp4 exp5; do python -m exp.$e; done
