# Stockwise: Stock Price Prediction with PatchTST-GAN

By Summaira Muzaffar.

## What it does

Stockwise predicts the next day price move of Apple stock (AAPL).

- It uses a PatchTST-GAN model.
- PatchTST is a transformer model that reads a time series in patches.
- A GAN is two models that train against each other: one makes predictions, the other judges them.
- It replaces the convolution based generator of the Attentive TCN-GAN method with a transformer based PatchTST generator.
- Everything else stays the same: same data, same cleaning steps, same training plan.
- That makes the comparison a single controlled change.

Preprint: [Enhancing Stock Price Prediction Using a Transformer-Based Generative Adversarial Network (PatchTST-GAN), Zenodo, 2026](https://doi.org/10.5281/zenodo.24922234). DOI: 10.5281/zenodo.24922234 (also on [SSRN](https://ssrn.com/abstract=7779758)).

## How it works

![Architecture](architecture.svg)

- Daily Apple (AAPL) prices come from Yahoo Finance, 2015 to 2024.
- Prices become log returns, the day to day change on a log scale.
- Each input is the past 60 trading days in one window.
- The PatchTST generator reads the window in patches and predicts the next day log return.
- The discriminator judges real against predicted values, and that check helps the generator improve.
- Training in run_improved.py runs three seeds, 42, 1 and 7, and the best result, seed 42, is saved in predictions_improved.csv.
- The predictions are then compared with persistence, which simply repeats yesterday's price.

  ## The honest result, first

The model does not beat a simple persistence forecast.

- Persistence means predicting that tomorrow's price is the same as today's price.
- The model's directional accuracy is below random guessing.
- This is reported openly here, because it is the finding.
- The model should not be used on its own for trading decisions.

## Results

Test set: 491 days, in date order, seed 42.

| Model | Price MAE | Price RMSE | Directional accuracy |
|---|---|---|---|
| PatchTST-GAN, seed 42 | 2.95 | 3.77 | 45.82% |
| Persistence (yesterday's price) | 1.88 | 2.54 | n/a |

Mean over three seeds (42, 1, 7):

- MAE 2.99, plus or minus 0.15.
- RMSE 3.77, plus or minus 0.16.
- Directional accuracy 46.37%.

More detail, seed 42:

- High volatility days: MAE 4.63.
- Low volatility days: MAE 2.39.
- Directional accuracy means the share of test days where the sign of the predicted move matches the sign of the actual move.

One more comparison:

- The model has lower error than the values reported for the Attentive TCN-GAN baseline (MAE 5.16, RMSE 7.69).
- But the baseline code was not available to re-run.
- So that comparison uses reported values, not a same run comparison.

## Data

- Apple (AAPL) daily data from Yahoo Finance, 1 January 2015 to 31 December 2024.
- Fields: Open, High, Low, Close, Volume.
- The model predicts the next day log return of Close.
- A log return is the change in price measured on a log scale.
- Inputs: the 60 day window of log returns of all five series.
- Values are standardised with a z-score fit on the training split only.
- A z-score rescales values so they have mean 0 and spread 1.
- Split is in date order: 80% train, 20% test.
- That gives 1,963 train samples and 491 test samples.
- No test data is used in training.
- The scalers are fit on training data only.

## Model

- PatchTST generator: patch length 10, stride 5, d_model 128, 4 attention heads, 2 transformer layers, dim_feedforward 256, dropout 0.1.
- Discriminator: Linear(1, 64), LeakyReLU(0.2), Linear(64, 1), Sigmoid.
- Generator loss is the adversarial loss plus lambda times MSE, with lambda 1.0.
- MSE is mean squared error, the average squared gap between prediction and truth.
- Adam optimiser, learning rate 1e-4, batch size 32, 30 epochs.
- Training runs once per seed, on the training split only, on CPU.

## How to run it

Install the dependencies:

```bash
pip install -r requirements.txt
```

Then run the experiment:

```bash
python run_improved.py
```

What it does:

- Downloads AAPL data with yfinance.
- Trains three seeds (42, 1, 7).
- Prints the per seed and mean results.
- Writes `predictions_improved.csv` for seed 42.

The full run trains 3 seeds times 30 epochs, and takes a while on CPU.

`stockwise_improved_experiment.ipynb` is the same experiment as a notebook.

## Files

| File | Job |
|---|---|
| `run_improved.py` | The experiment script, the improved model |
| `stockwise_improved_experiment.ipynb` | The same experiment as a notebook |
| `predictions_improved.csv` | Seed 42 test predictions, 491 rows (actual and predicted price, actual and predicted log return) |

## License

MIT. See LICENSE.
