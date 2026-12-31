# Stockwise: PatchTST-GAN vs TCN-GAN for stock return forecasting

Code and results for the Stockwise experiments:
<https://github.com/summaira-muzaffar/stockwise>

**Honest headline result: the proposed PatchTST-GAN does not work.**
In one identical pipeline it is significantly worse than naive
persistence (predicting a zero return) and worse than the TCN-GAN it
was meant to improve, on daily AAPL, across 25 stocks, and on hourly
AAPL at both horizons tested. The TCN-GAN roughly matches persistence
but does not beat it. This repository reports that negative result in
full; no improvement claim is made.

## What is compared

Every model uses the same pipeline: 60-step windows of log returns of
Open/High/Low/Close/Volume, standardised with train-only statistics,
chronological 80/20 split, target = next-step Close log return
(standardised with train-only statistics).

- Persistence (zero return; directional accuracy not defined)
- Linear ridge regression
- XGBoost
- LSTM regressor
- PatchTST-GAN (PatchTST-style generator + adversarial loss)
- TCN-GAN (attentive dilated-TCN generator + same adversarial loss)

Note on the generator: patches mix all 5 channels in one linear
projection, with no positional encoding and no per-series instance
normalisation. It is PatchTST-inspired, not canonical PatchTST
(channel independence + RevIN).

## Daily experiment

- Data: Yahoo Finance daily bars via `yfinance`, 2015-01-01 to
  2025-01-01, auto-adjusted, downloaded into a `data/` cache.
  No API key is needed.
- Horizon: next trading day (close-to-close; overnight/weekend gaps
  are inside the return).
- 25 tickers: AAPL, MSFT, GOOGL, AMZN, META, NVDA, JPM, BAC, V, MA,
  UNH, JNJ, PG, HD, XOM, CVX, WMT, DIS, NFLX, CRM, ADBE, PEP, KO,
  MRK, COST.
- GAN seeds: AAPL 42, 1, 7; the other 24 stocks seed 42.
  Baselines (persistence, ridge, XGBoost, LSTM) run on all 25.
- Significance: paired t-test and Wilcoxon signed-rank on absolute
  return errors, every AAPL model/seed vs persistence; PatchTST-GAN
  vs TCN-GAN per AAPL seed, pooled over AAPL seeds, and pooled over
  the 25 stocks at seed 42 (also each GAN vs persistence pooled).
- Backtest: AAPL PatchTST-GAN seed 42, long/flat on the sign of the
  predicted return, 10 bps cost per position change.

AAPL daily test set (491 days), price MAE: persistence 1.8807,
ridge 2.1473, XGBoost 1.9481, LSTM 2.0193, TCN-GAN 1.8847 ± 0.0221
(3 seeds), PatchTST-GAN 2.9430 ± 0.2502 (3 seeds). PatchTST-GAN is
worse than persistence at every seed (Wilcoxon p < 1e-21); TCN-GAN
is statistically indistinguishable from persistence. The backtest
loses money: -14.7% total vs +87.5% buy-and-hold, Sharpe -0.66 vs
1.52, 258 position changes.

**Data caveat:** the paper's AAPL numbers were computed from a cached
local AAPL series. This script downloads AAPL from Yahoo Finance like
every other ticker, so a fresh download may differ slightly
(adjustments/revisions) and rerun AAPL numbers may differ a little
from the paper and from the committed CSVs.

## Hourly experiment

- Data: Yahoo Finance hourly bars, `period="730d"` (Yahoo's hourly
  limit), AAPL, regular-session bars. No Alpaca account/key is used.
- Features: 60 hourly bars ending at the origin bar. The overnight
  return inside the feature window is past information only.
- Horizons: `next_hour` (next bar in the same session; last-bar
  origins excluded, so no overnight gap in the target) and
  `next_day` (same clock time on the next trading date; exactly one
  overnight gap in the target; missing same-clock bars excluded).
  Excluded origins are counted in the metadata JSON.
- GAN seeds 42, 1, 7; 20 epochs (larger train set than daily).

Hourly result: persistence is again best at both horizons
(next-hour return MAE 0.002845, next-day 0.012467). PatchTST-GAN is
significantly worse than persistence at every seed and horizon;
TCN-GAN is close to persistence next-hour and worse next-day.
Next-day hourly samples overlap across clock times, so those
significance values are optimistic.

## How to run

```bash
pip install -r requirements.txt

# Daily: all 25 stocks (CPU-heavy; downloads data into data/ first)
python run_daily_experiments.py

# Hourly: AAPL next-hour and next-day
python run_hourly_experiments.py
```

Smoke tests (1 epoch, subset) before a full run:

```bash
EPOCHS=1 TICKERS=AAPL python run_daily_experiments.py
EPOCHS=1 HORIZONS=next_hour python run_hourly_experiments.py
```

`stockwise_experiment.ipynb` is a small CPU smoke-test notebook: it
imports the daily script's models, trains each neural model for one
epoch on a tiny synthetic subset, and checks the pipeline shapes. It
does **not** run the full experiments, and its outputs are only that
smoke test, not paper results.

## Outputs

Committed results (from the runs behind the paper):

- `results/results_daily_all.csv` - per ticker/model/seed daily
  metrics: baselines and both GANs (seed 42) on all 25 stocks, plus
  AAPL GANs at seeds 1 and 7. 154 rows.
- `results/results_25stock_gans.csv`,
  `results/results_25stock_gans_summary.json` - both GANs on 25 stocks:
  PatchTST-GAN return MAE 0.0156, DA 48.56%; TCN-GAN 0.0109, DA 50.61%;
  persistence 0.0108. TCN-GAN beats PatchTST-GAN on 25/25 stocks.
- `results/results_daily_summary.csv` - mean/std/count by model.
- `results/significance_backtest.json` - significance tests for all
  AAPL GAN seeds vs persistence, PatchTST-GAN vs TCN-GAN per seed,
  pooled 25-stock tests, backtest, and test-half metrics.
- `results/results_hourly_all.csv` - hourly metrics, both horizons,
  with paired t / Wilcoxon p-values vs persistence.
- `results/results_hourly_next_hour.csv`,
  `results/results_hourly_next_day.csv`, `results/meta_hourly.json`.
- `predictions/predictions_daily_aapl.csv` - AAPL test predictions,
  all models and GAN seeds.
- `predictions/predictions_25stock_gans.csv` - both GANs' test
  predictions on all 25 stocks (12,275 stock-days).
- `predictions/predictions_hourly_next_hour.csv`,
  `predictions/predictions_hourly_next_day.csv` - hourly test
  predictions with origin timestamps.

A full daily rerun also writes
`predictions/predictions_daily_all_tickers.csv`.

## Hyperparameters

Shared: lookback 60, batch size 32, chronological 80/20 split,
train-only standardisation, target = next-step Close log return.

| Component | Setting |
|---|---|
| PatchTST-GAN generator | patch 10, stride 5, d_model 128, 4 heads, 2 encoder layers, feedforward 256, dropout 0.1, mean pooling |
| TCN-GAN generator | dilated causal convs, kernel 3, dilations 1/2/4/8/16, 64 channels, dropout 0.1, attention pooling |
| Discriminator (both GANs) | MLP 1 -> 64 -> 1, LeakyReLU 0.2, sigmoid |
| GAN loss | BCE adversarial + 1.0 * MSE; Adam lr 1e-4 (generator and discriminator) |
| LSTM | hidden 64, Adam lr 1e-3, MSE |
| Ridge | alpha 1.0, flattened 60x5 window |
| XGBoost | 300 trees, max depth 4, lr 0.05, subsample 0.9, colsample 0.5, seed 42 |
| Epochs | daily 30, hourly 20 (`EPOCHS` env var overrides) |
| Seeds | GANs AAPL/hourly 42, 1, 7; other daily stocks 42; LSTM 42 |

## Limitations

- One chronological split, no walk-forward evaluation.
- Daily GANs beyond AAPL use a single seed.
- Yahoo Finance data only; hourly history is capped at 730 days.
- No transaction-cost model beyond the flat 10 bps backtest cost.
