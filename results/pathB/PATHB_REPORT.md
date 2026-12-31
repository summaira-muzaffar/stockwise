# Path B fair early stopping — report (31 Dec 2026)
No manuscript rewrite, no push, no prior results deleted.

## Protocol (identical all models)
- AAPL, original 80% train portion 1,964 samples; sub-train 1,768
  (targets 2015-04-01..2022-04-06); validation last 196 samples = 10%
  of training portion (targets 2022-04-07..2023-01-18); test original
  20% = 491 (2023-01-19..2024-12-31), untouched.
- Val MSE standardised-return space, patience 5, restore best, max 30,
  lambda 1.0, lr 1e-4, batch 32, unconditional scalar discriminator,
  seeds 42/1/7/3/99. Models: modified TCN-GAN, faithful PatchTST,
  PatchTST-inspired v1 (+PE).
- Scaler: existing split_scale, fit on full 1,964 train portion
  (incl. validation), as in existing early-stop ablation; identical
  for all models. Documented, not changed.
- Per-epoch train/val MSE: pathB_epoch_logs.csv. Per-seed results:
  pathB_results.csv. Predictions: pathB_predictions.csv.
  Summary/DM: pathB_summary.json. Sanity: sanity.json.

## Per-seed (MAE/RMSE price USD, DA %, best/stopped epoch)
TCN-GAN: 42: 1.904/2.555/45.42, 4/9; 1: 1.911/2.562/44.40, 6/11;
7: 1.932/2.581/45.01, 18/23; 3: 1.906/2.557/44.20, 5/10;
99: 1.903/2.553/43.58, 3/8. Mean MAE 1.911±0.012, DA 44.52±0.71.
Faithful: 42: 1.891/2.567/53.56, 4/9; 1: 1.921/2.575/50.51, 7/12;
7: 1.916/2.574/50.51, 5/10; 3: 1.923/2.584/52.95, 4/9;
99: 1.900/2.573/52.75, 1/6. Mean MAE 1.910±0.014, DA 52.06±1.44.
Inspired: 42: 1.935/2.598/46.23, 4/9; 1: 2.150/2.800/45.42, 11/16;
7: 1.978/2.641/47.66, 6/11; 3: 2.020/2.680/44.81, 5/10;
99: 1.896/2.567/53.16, 1/6. Mean MAE 1.996±0.098, DA 47.45±3.36.
Persistence price MAE 1.883. All three early-stopped means remain
worse than persistence; faithful and TCN essentially tied.

## Prediction spread (return space)
TCN near-constant negative: pred SD mean 0.00037, means -0.0008..-0.0016,
frac positive 0-3.9% (DA ~44.5% = mostly predicting down).
Faithful pred SD mean 0.00225, frac positive 56-78%.
Inspired pred SD mean 0.00319. Actual return SD 0.01340.
Full per-seed mean/SD/min/q10/q25/median/q75/q90/max in
pathB_results.csv.

## DM tests (per-date, seed-averaged abs return error, NW HAC lag5,
HLN factor, block-bootstrap CI, BH across these 4 tests)
- TCN vs persistence: diff +0.000148, CI [0.000047,0.000258],
  DM 2.79, p=0.0054, q=0.0109. Significantly worse.
- Faithful vs persistence: diff +0.000146, CI [-0.000048,0.000340],
  DM 1.45, p=0.148, q=0.197. Not significant.
- Faithful vs TCN: diff -0.000002, CI [-0.000253,0.000246],
  DM -0.01, p=0.988, q=0.988. Tied.
- Inspired vs persistence: diff +0.000578, CI [0.000371,0.000816],
  DM 5.13, p=4.2e-7, q=1.7e-6. Significantly worse.
Caveat: seed-averaging per date hides seed variance.

## Sanity check 1.88 -> 1.97
- Old test returns (n=491): mean 0.001280, SD 0.013396, skew 0.160,
  excess kurtosis 2.663, min -0.04937, max 0.07013.
- New test returns (n=491): mean 0.001277, SD 0.013398, skew 0.160,
  excess kurtosis 2.660, min -0.04937, max 0.07013.
- Overlap: old[1:] vs new[:-1] actual/last max diff 6.1e-5 (rounding).
  Dropped 2023-01-18 (ret -0.00538), added 2024-12-31 (ret -0.00708).
  Persistence MAE 1.8807 -> 1.8828 (+0.002). 491-day claim holds.
- Same ticker/columns OHLCV, same preprocessing/scaler rule; TCN code
  unchanged old vs new (diff: only Patch PE, MSE ablations, env paths).
- FLAG: 1-day shift alone does NOT explain +0.09. Distribution is
  virtually identical. Same-seed TCN mean 1.885 -> 2.009 (5-seed 1.967):
  seed 42 improved 1.906->1.852, seeds 1/7 worsened 1.862->2.093,
  1.887->2.082. Cause is retraining stochasticity of the GAN,
  triggered by the +1 training sample / scaler / shifted window,
  amplified by adversarial training. Old 3-seed SD was only 0.022
  (unusually tight); new 5-seed SD 0.11.
- Commits: new local 7541198 (branch critical-fix-2026-12-31).
  Old 1.88 run: no commit hash in backup evidence; not invented.

## Version-history note (concrete)
"An earlier AAPL run reported modified TCN-GAN price MAE 1.88 over
seeds 42/1/7, matching persistence, but used a cached AAPL series
with mislabelled business-day dates and missing the final
2024-12-31 bar (train 1,963, test targets 2023-01-18..2024-12-30);
with the correctly dated series (train 1,964, test
2023-01-19..2024-12-31) the test return distribution is virtually
unchanged and persistence MAE moves only 1.881 to 1.883, yet the
same three TCN-GAN seeds average 2.01 (five seeds 1.97), so the
shift reflects GAN retraining stochasticity after the one-sample
data correction rather than a harder test set, and the
matching-persistence claim is withdrawn."
