#!/usr/bin/env bash
# Re-run every experiment with the corrected news alignment (EXP_NEWS_RULE=prior).
set -u
cd "$(dirname "$0")/.."
PY=../venv/Scripts/python.exe
L=results_prior/logs
export EXP_NEWS_RULE=prior PYTHONIOENCODING=utf-8 EXP_THREADS=2 OMP_NUM_THREADS=2
echo "start $(date)"
# single-window AAPL study: 4 processes at a time
$PY -u 03_baselines.py > $L/03.log 2>&1 &
$PY -u 04_xgboost.py   > $L/04.log 2>&1 &
$PY -u 05_lstm.py      > $L/05.log 2>&1 &
$PY -u 06_tft.py 0 1   > $L/06_a.log 2>&1 &
wait
$PY -u 06_tft.py 2 3   > $L/06_b.log 2>&1 &
$PY -u 06_tft.py 4     > $L/06_c.log 2>&1 &
wait
echo "single done $(date)"
$PY -u 07_evaluate.py > $L/07.log 2>&1
$PY -u 08_backtest.py > $L/08.log 2>&1
# multi-stock rolling-origin study
$PY -u run_panel.py --workers 4 --threads 2 AAPL MSFT AMZN NVDA TSLA > $L/panel.log 2>&1
echo "panel done $(date)"
$PY -u 09_panel_evaluate.py > $L/09.log 2>&1
$PY -u 10_panel_tables.py  > $L/10.log 2>&1
echo "all done $(date)"
