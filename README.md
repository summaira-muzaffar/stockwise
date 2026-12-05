# Stockwise: Stock Price Prediction with PatchTST-GAN

Stockwise is a PatchTST-GAN model for next-day forecasting of Apple (AAPL) stock. It replaces the convolution-based generator of the Attentive TCN-GAN framework with a transformer-based PatchTST generator, keeping the same dataset, preprocessing pipeline, and training strategy, so the comparison with the baseline is a single controlled change.

Author: Summaira Muzaffar

Preprint: [Enhancing Stock Price Prediction Using a Transformer-Based Generative Adversarial Network (PatchTST-GAN), SSRN, 2026](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7779758). Note: the preprint was submitted on 3 December 2026 and is under SSRN staff review, so the link is not live yet.

## The honest result, first

The model does not beat a naive persistence forecast, and its directional accuracy is below random guessing. This is reported openly in the paper and here, because it is the finding.

Seed 42, on a clean chronological test set of 491 days:

- PatchTST-GAN price MAE 2.95, RMSE 3.77, directional accuracy 45.82%
- Persistence (predict yesterday's price) MAE 1.88, RMSE 2.54

Mean over three seeds (42, 1, 7): MAE 2.99 +- 0.15, RMSE 3.77 +- 0.16, directional accuracy 46.37%.

Regime breakdown, seed 42: high-volatility days MAE 4.63, low-volatility days MAE 2.39.

The model does reach lower error than the values reported for the Attentive TCN-GAN baseline (MAE 5.16, RMSE 7.69), but the baseline code was not available to re-run, so that comparison uses reported values and is not a same-run comparison. Directional accuracy is the true forecasting definition: the share of test days on which the sign of the predicted next-day move matches the sign of the actual next-day move. The model should not be used on its own for trading decisions.

## Data

Apple (AAPL) daily data from Yahoo Finance, 1 January 2015 to 31 December 2024 (Open, High, Low, Close, Volume). The model predicts the next-day log return of Close. Inputs are the 60-day window of log returns of all five series, standardised with a z-score fit on the training split only. The target is the next-day log return of Close, also standardised, fit on training returns only. The split is chronological, 80% train and 20% test, giving 1,963 train samples and 491 test samples. No test data is used in training, and scalers are fit on training data only.

## Model

PatchTST generator: patch length 10, stride 5, d_model 128, 4 attention heads, 2 transformer layers, dim_feedforward 256, dropout 0.1. Discriminator: Linear(1, 64), LeakyReLU(0.2), Linear(64, 1), Sigmoid. Generator loss is the adversarial loss plus lambda times MSE, with lambda 1.0. Adam, learning rate 1e-4, batch size 32, 30 epochs. Training runs once per seed, on the training split only, on CPU.

## How to run

Install the dependencies:

```
pip install -r requirements.txt
```

Then run the experiment. It downloads AAPL data with yfinance, trains three seeds (42, 1, 7), prints the per-seed and mean results, and writes `predictions_improved.csv` for seed 42:

```
python run_improved.py
```

The full run trains 3 seeds x 30 epochs and takes a while on CPU. `stockwise_improved_experiment.ipynb` is the same experiment as a notebook.

## Files

- `run_improved.py`: the experiment script, the improved model the paper reports
- `stockwise_improved_experiment.ipynb`: the same experiment as a notebook
- `stockwise_paper.tex`, `references.bib`: the paper source, 12 references
- `stockwise_paper.pdf`: the compiled paper
- `figures/`: the six paper figures (ArchDiagram, results_barchart, predictvsactual, reovertime, redist, highvslow), all from the improved run
- `predictions_improved.csv`: seed 42 test predictions, 491 rows (actual and predicted price, actual and predicted log return)

To compile the paper, put `stockwise_paper.tex`, `references.bib`, and the six figures from `figures/` in one folder, then run:

```
pdflatex stockwise_paper.tex
bibtex stockwise_paper
pdflatex stockwise_paper.tex
pdflatex stockwise_paper.tex
```

## License

MIT. See LICENSE.
