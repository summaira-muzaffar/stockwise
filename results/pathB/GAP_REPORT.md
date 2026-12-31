# Gap items 1-7 report (31 Dec 2026)
No manuscript rewrite, no push. Runs only baselines/MSE-only (item 5 optional
faithful-25 stopped, Option A). Protocol Path B identical: subtrain first 90%
of 80% train portion, val last 10% of train portion, test 20% untouched,
val MSE std-return, patience 5, restore best, max 30, lambda 1.0.
Ridge deterministic fit on subtrain; XGBoost existing params + val
early-stopping rounds 20; LSTM existing lr 1e-3 early stopping; MSE-only
lr 1e-4 matched to GAN. Scaler existing split_scale (fit full train portion).

## 1 Always-up + binomial DA
AAPL test 491 days: positive 275, negative 214, zero 2.
Always-up = 56.01%, Wilson 95% CI [51.59, 60.34]%.
Faithful DA mean 52.06% does NOT exceed always-up; downgrade DA claim.
Per seed hits/DA/Wilson95/binom p vs always-up/vs 0.5:
42: 263, 53.56%, [49.14,57.93], p=0.276, p=0.125
1: 248, 50.51%, [46.10,54.91], p=0.016, p=0.857
7: 248, 50.51%, [46.10,54.91], p=0.016, p=0.857
3: 260, 52.95%, [48.53,57.33], p=0.173, p=0.206
99: 259, 52.75%, [48.33,57.13], p=0.146, p=0.241
TCN DA 43.58-45.42% (mostly predicting down). Faithful DA > TCN DA but
below always-up and not significantly above 50% at any seed.

## 2 Per-seed DM (NW lag5, HLN, BH q within each 5-seed family)
TCN vs persistence: DM/p/q 42:2.10/.036/.036; 1:2.74/.006/.011;
7:3.31/.001/.005; 3:2.51/.013/.016; 99:2.78/.006/.011.
=> significantly worse 5/5 seeds (q<.05 all).
Faithful vs persistence: 42:0.37/.712; 1:2.28/.023/q.117; 7:1.65/.099;
3:1.70/.090; 99:0.84/.400. => worse point estimate 5/5, significant
1/5 uncorrected, 0/5 after BH.
Faithful vs TCN: DM -0.47..0.58, p .56-.89 => tied 0/5 significant.
Inspired vs persistence: significant worse 4/5 (seed99 p=.561).
Replace seed-averaged DM with this as primary inference.

## 3 Seed-variance table (price MAE USD, sample SD)
TCN mislabelled fixed30 seeds42/1/7: 1.906/1.862/1.887 mean1.885 SD0.022
TCN corrected fixed30 42/1/7: 1.852/2.093/2.082 mean2.009 SD0.136
TCN corrected fixed30 5seeds: +3:1.900,99:1.907 mean1.967 SD0.112
Faithful corrected fixed30 42/1/7: 2.282/2.238/2.207 mean2.242 SD0.038
TCN corrected earlystop 5seeds: 1.904/1.911/1.932/1.906/1.903 mean1.911 SD0.012
Faithful corrected earlystop 5: 1.891/1.921/1.916/1.923/1.900 mean1.910 SD0.014
Inspired corrected earlystop 5: mean1.996 SD0.098
Paragraph: TCN-GAN seed SD was 0.022 over 3 seeds on the mislabelled
series, 0.112 over 5 seeds fixed-epoch on corrected data, and 0.012
over 5 seeds with fair early stopping; fixed-epoch GAN training is
seed-sensitive and early stopping stabilises it, without beating persistence.

## 4 Baselines fair protocol (AAPL price MAE, DA)
Ridge subtrain: MAE2.160 DA48.27 (fixed-epoch full-train was 2.14)
XGBoost 5seeds: MAE1.887±0.010 DA54.42 best_iter 7/45/41/52/75
LSTM 5seeds: MAE1.891±0.011 DA50.96 best_epoch 6/8/8/6/8
Persistence 1.883. XGBoost/LSTM essentially tie persistence on MAE,
beat both GANs (1.910/1.911) on point estimate.
DM TCN vs ridge: significantly better 5/5 (DM -3.9..-4.5).
DM TCN vs XGBoost: worse point 5/5, significant 0/5 (p .055-.98).
DM TCN vs LSTM: worse point 5/5, significant 0/5 (p .089-.93).
=> "beats ridge only; ties XGBoost/LSTM" now holds under fair protocol too.

## 5 25-stock scope: Option A
Faithful-25 optional run stopped: faithful job runtime 267-428s under
6-way parallel contention; 25 faithful + 25 TCN early-stop jobs not
feasible in reasonable time in this pass. Keep inspired-only 25-stock
seed42 fixed-epoch results; abstract/results must state faithful AAPL-only,
25-stock inspired seed42 only. No faithful-25 numbers claimed.

## 6 MSE-only + early stopping (5 seeds)
TCN-MSE MAE1.905±0.023 DA45.66 vs TCN-GAN 1.911±0.012 DA44.52.
Faithful-MSE MAE1.910±0.012 DA51.77 vs faithful GAN 1.910±0.014 DA52.06.
DM faithful-MSE vs faithful: 0/5 significant => scalar discriminator
inactive for faithful under early stopping.
DM TCN-MSE vs TCN-GAN: significant 5/5 but direction mixed
(MSE worse seeds42/1, better 7/3/99), mean diff tiny => no systematic
adversarial benefit/harm under early stopping; do not claim inactive
uniformly for TCN, claim no systematic effect.
MSE-only vs persistence: TCN-MSE significantly worse 4/5 (BH);
faithful-MSE 0/5 after BH (1/5 uncorrected).

## 7 Claim-to-table mapping
Neither GAN beats persistence AAPL MAE -> PathB results table (1.911/1.910 vs 1.883)
TCN sig worse persistence; faithful not sig -> per-seed DM table item2
Faithful ties TCN MAE -> per-seed DM faithful vs TCN 0/5
Faithful DA > TCN but below always-up 56.01%, not >50% sig -> DA/binomial table item1
Inspired fails; PE/RevIN/condD not sole causes -> ablation table + inspired PathB 1.996, DM 4/5 sig
Fixed-epoch seed-sensitive, early stop stabilises -> seed-variance table item3
25-stock inspired seed42 only; faithful AAPL only -> Table IV + limitation (Option A)
Scalar discriminator inactive/no systematic effect under early stop -> MSE-only table+DM item6
Baselines: TCN beats ridge only, ties XGB/LSTM fair protocol -> item4 table+DM
Do NOT claim: early stopping closes gap / 1.96 vs1.97 / DA skill /
faithful 25-stock / lambda10 / hourly same-conclusion without table.

## Figure/table units + Overleaf compile/pages4-6
Zip main.tex/references.bib md5 identical to overleaf/ compiled source;
existing PDF 6 pages from that source. No local pdflatex in environment,
so zip not recompiled here; Overleaf compile still untested.
Pages4-6 visually inspected: Tables III-VI fit, no overlap/overflow.
Issues: Table II/V/VI MAE/RMSE columns lack USD unit (caption says price
MAE in Fig2 only); Fig2 y-axis "AAPL test price MAE" no USD; Table III
q=0.000 for 25-stock TCN row (must be <10^-4); hourly text broken
"(, its hourly limit"; Fig1 caption correct standardised next-day Close
log return, discriminator unconditional. Stale early-stop 1.96 row/text
still in Table V/discussion/conclusion pending rewrite.

## Version appendix check
Appendix exists condensed but INCOMPLETE: lacks 1.88->1.97 stochasticity
note, 2.94->2.93, faithful 2.24, corrected 1.96 identity/asymmetric
exclusion, pooled p-values replaced by DM/block bootstrap, Path B fair
early-stopping results. Must add in rewrite; not edited here.

Files: analysis.json, run_job.py, analyze.py, jobs/*.json, page4-6.png
