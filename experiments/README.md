# Experiments: does news sentiment improve daily stock return forecasts?

Code for the article *Does News Sentiment Improve Daily Stock Return Forecasts?
A Controlled Multi-Stock Comparison of a Temporal Fusion Transformer, LSTM,
XGBoost and ARIMA*.

Task: at the close of day *t*, forecast the next-day log return
`ln(C_{t+1} / C_t)` of a stock. Each learning model (XGBoost, LSTM, TFT) is
trained with and without four FinBERT news-sentiment features, with five
random seeds, and compared with a random walk, a historical drift and an
ARIMA model.

## Data

- Prices: Yahoo Finance through `yfinance` (`data/raw/AAPL.csv`,
  `data/raw/prices/<TICKER>.csv`).
- News: headlines from the FNSPID dataset (Dong et al., 2024), available on
  Hugging Face under a non-commercial licence. The raw headlines are not
  redistributed here; `src/fnspid_range_fetch.py` downloads them.

## News alignment

FNSPID dates each headline to a UTC calendar day without an intraday time.
By default (`EXP_NEWS_RULE=prior`) a headline dated day *d* is used only from
the first trading day after *d*, so every feature is public before the
forecast is made at the close. The results in the article use this rule.
`EXP_NEWS_RULE=sameday` reproduces an earlier version that also used
headlines dated on the forecast day itself.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1 | `01_sentiment.py`, `01b_panel_sentiment.py TICKER ...` | daily FinBERT sentiment |
| 2 | `02_build_dataset.py` | features and target |
| 3 | `03_baselines.py` | naive, drift, ARIMA forecasts |
| 4-6 | `04_xgboost.py`, `05_lstm.py`, `06_tft.py [seed ...]` | learning-model forecasts |
| 7 | `07_evaluate.py` | AAPL metrics and Diebold-Mariano tests |
| 8 | `08_backtest.py` | AAPL trading simulation (not reported in the article) |
| 9-10 | `09_panel_evaluate.py`, `10_panel_tables.py` | five-stock rolling-origin results |
| 11 | `11_article_figures.py` | Figures 3-5 of the article |

Without `EXP_TICKER` the scripts run the single-window AAPL study.
`run_panel.py --workers 4 --threads 2 AAPL MSFT AMZN NVDA TSLA` runs the
five-stock, four-fold rolling-origin study (600 learning models).
`results_prior/run_all.sh` reruns everything in order.

Outputs go to `results_prior/` (AAPL) and `results_prior/panel/` (five
stocks); the summary tables used in the article are committed there.

## Environment

Python 3.11; package versions are pinned in `../requirements.txt`. All
experiments ran on a CPU. LSTM results are bit-for-bit reproducible; XGBoost
and TFT forecasts can differ slightly between runs with a different number of
CPU threads (`EXP_THREADS`), because early stopping can select a different
number of trees or epochs.
