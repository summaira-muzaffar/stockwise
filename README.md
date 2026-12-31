# Stockwise: PatchTST-inspired GAN vs modified TCN-GAN

Code and results for the Stockwise experiments:
<https://github.com/summaira-muzaffar/stockwise>

**Honest headline result: the PatchTST-inspired GAN does not work.**
In one identical pipeline it is significantly worse than naive
persistence (predicting a zero return) and worse than the modified
attentive TCN-GAN control, on daily AAPL (five seeds), across 25
stocks (seed 42, per-date averaged tests), and on hourly AAPL at both
horizons tested. The modified TCN-GAN is also significantly worse
than persistence; it beats ridge on AAPL but is not significantly
different from XGBoost or LSTM there. MSE-only versions of both
generators beat their GAN versions, so the adversarial term hurts in
this setup. No improvement claim is made.

## Pipeline (identical for every model)

60-step windows of log returns of Open/High/Low/Close/Volume,
standardised with train-only statistics, chronological 80/20 split,
target = next-step Close log return (standardised, train only).
Daily: Yahoo Finance via `yfinance`, auto-adjusted, 2015-01-02 to
2024-12-31, 25 tickers, 491 test days each (AAPL test targets
2023-01-19 to 2024-12-31). Hourly: AAPL cached file `data/AAPL_1h.csv` (5,069 bars, 2024-02-01 to 2026-12-29), next-hour
and next-day (same clock time) horizons, overnight-gap handling as
documented in `run_hourly_experiments.py`.

Models: persistence, ridge, XGBoost, LSTM, PatchTST-inspired GAN
(patch 10, stride 5, channels mixed in the patch projection, learned
positional embedding, no RevIN in the main model; not canonical
channel-independent PatchTST), modified attentive TCN-GAN (dilated
causal TCN + attention pooling; discriminator and objective shared
with the PatchTST-inspired model), and MSE-only ablations of both
generators. The discriminator is unconditional (one standardised
return scalar). GAN loss: BCE adversarial + 1.0 * MSE, Adam lr 1e-4,
batch 32, 30 daily / 20 hourly epochs, CPU.

Seeds: AAPL GANs 42/1/7/3/99, AAPL MSE-only and ablations 42/1/7,
other daily stocks seed 42, hourly GANs 42/1/7.

## Key numbers

AAPL daily price MAE (491 days): persistence 1.88, ridge 2.14,
XGBoost 1.97, LSTM 1.95, modified TCN-GAN 1.97 ± 0.11 (5 seeds),
PatchTST-inspired GAN 2.93 ± 0.16 (5 seeds), TCN-MSE 1.88 ± 0.03,
PatchTST-MSE 2.70 ± 0.05. Always-up directional baseline: 56.01%.

25 stocks return MAE (seed 42): persistence 0.0108, ridge 0.0125,
XGBoost 0.0113, LSTM 0.0112, modified TCN-GAN 0.0109,
PatchTST-inspired GAN 0.0156. Modified TCN-GAN beats the
PatchTST-inspired GAN on 25/25 stocks; the PatchTST-inspired GAN
beats persistence on 0/25.

AAPL ablations (3 seeds, price MAE): +input RevIN 3.01, +conditional
discriminator 2.85, lambda=0.1 3.40, validation early stopping 1.96,
faithful channel-independent PatchTST + RevIN 2.24, PatchTST-MSE at
lr 1e-3 2.49. None beats persistence.

Statistics: Diebold-Mariano tests with Newey-West HAC variance and
HLN correction, circular block-bootstrap CIs, Benjamini-Hochberg
q-values; 25-stock errors averaged across stocks within each date
before testing. See `results/significance_backtest.json`.

Backtest (AAPL, PatchTST-inspired GAN seed 42, long/flat): +16.4%
at 10 bps per position change vs +87.2% buy and hold; sanity check
only, not a trading system.

## How to run

```bash
pip install -r requirements.txt
python run_daily_experiments.py     # 25 stocks, CPU-heavy
python run_hourly_experiments.py    # AAPL hourly, both horizons
python run_ablations.py             # AAPL ablations
```

Smoke tests: `EPOCHS=1 TICKERS=AAPL python run_daily_experiments.py`.
`stockwise_experiment.ipynb` is a small CPU smoke-test notebook, not
the full experiments. Data downloads into a `data/` cache (gitignored).

## Outputs

- `results/results_daily_all.csv`, `results_daily_summary.csv`
- `results/results_25stock_gans.csv`, `results_25stock_gans_summary.json`
- `results/results_ablations_aapl.csv`
- `results/results_hourly_all.csv`, `results_hourly_next_hour.csv`,
  `results_hourly_next_day.csv`, `meta_hourly.json`
- `results/significance_backtest.json`
- `predictions/predictions_daily_aapl.csv` (with dates, all models/seeds)
- `predictions/predictions_25stock_gans.csv` (with dates)
- `predictions/predictions_hourly_next_hour.csv`,
  `predictions/predictions_hourly_next_day.csv`

## Limitations

One chronological split, no walk-forward evaluation; non-AAPL daily
GANs use one seed; Yahoo Finance data only; hourly results use the cached 2024-02-01 to 2026-12-29 file; unconditional discriminator in the main model.

## Path B fair-protocol update (31 Dec 2026)
Primary AAPL protocol: sub-train 1,768, validation 196, test 491; early stopping patience 5. Persistence MAE 1.883 USD; XGBoost 1.887±0.010; LSTM 1.891±0.011; modified TCN-GAN 1.911±0.012; faithful PatchTST-GAN 1.910±0.014; inspired GAN 1.996±0.098. Always-up DA 56.01%; faithful DA 52.06%, no directional skill claimed. Earlier 1.88 TCN claim withdrawn. Commit: 1838a0de45e5beaa29a77ab431905f2905fedd8b. Zenodo DOI: <PENDING: Zenodo DOI> (Zenodo archive pending).
Manifest (every table/figure -> result file -> run command):
- Table I (protocol) -> manuscript/main.tex -> n/a (protocol statement)
- Table II (per-seed AAPL) -> results/pathB/pathB_results.csv -> python run_pathB.py
- Table III (fair baselines) -> results/pathB/analysis.json, results/pathB/GAP_REPORT.md -> python run_gap_job.py; python analyze_gap.py
- Per-seed DM table -> results/pathB/analysis.json -> python analyze_gap.py
- DA/binomial table -> results/pathB/analysis.json -> python analyze_gap.py
- Seed-variance table -> results/pathB/analysis.json, results/results_daily_all.csv -> python analyze_gap.py
- MSE-only table -> results/pathB/analysis.json -> python run_gap_job.py; python analyze_gap.py
- Ablations table -> results/results_ablations_aapl.csv -> python run_ablations.py
- Table V (25-stock) -> results/results_25stock_gans.csv, results/significance_backtest.json -> python run_daily_experiments.py
- Hourly table -> results/results_hourly_all.csv, results/meta_hourly.json -> python run_hourly_experiments.py
- Backtest -> results/significance_backtest.json -> python run_daily_experiments.py
- Figure 1 (architecture) -> manuscript/ArchDiagram.png -> n/a (diagram asset)
- Figure 2 (MAE bar chart) -> manuscript/results_barchart_revised.png, results/pathB/pathB_results.csv -> python run_pathB.py
- Figure 3 (hourly) -> manuscript/hourly_results.png, results/results_hourly_all.csv -> python run_hourly_experiments.py
- Epoch logs -> results/pathB/pathB_epoch_logs.csv -> python run_pathB.py
- Predictions -> results/pathB/pathB_predictions.csv, predictions/*.csv -> python run_pathB.py; python run_daily_experiments.py; python run_hourly_experiments.py
Environment: Python 3.12.3, PyTorch 2.14.1, scikit-learn 1.9.1, XGBoost 3.5.0, SciPy 1.18.1, yfinance 1.8.0, NumPy 2.5.4, pandas 2.3.3 (see requirements.txt). Seeds 42/1/7/3/99 primary AAPL; CPU hardware; runtimes in results/pathB/PATHB_REPORT.md and GAP_REPORT.md.
