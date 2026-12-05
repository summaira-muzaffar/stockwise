"""Stockwise showcase: PatchTST-GAN next-day AAPL forecasting.

Shows the honest results from the seed 42 test run, recomputed from
predictions_improved.csv in this folder. No live trading, no new
forecasts, no paper files. The model does not beat persistence, and
that is stated openly at the top of the page.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Stockwise", page_icon=None, layout="wide")

st.title("Stockwise")
st.subheader("PatchTST-GAN next-day forecasting of Apple (AAPL) stock")

st.warning(
    "The honest result first: this model does not beat a naive persistence "
    "forecast, and its directional accuracy is below random guessing. "
    "Persistence MAE is 1.88, the model MAE is 2.95. That is the finding, "
    "and it is reported openly. Do not use this model on its own for "
    "trading decisions."
)

df = pd.read_csv(BASE / "predictions_improved.csv")
df["test_day"] = np.arange(1, len(df) + 1)

err = df["actual"] - df["predicted"]
mae = float(np.mean(np.abs(err)))
rmse = float(np.sqrt(np.mean(err ** 2)))
da = float(np.mean(np.sign(df["predicted_ret"]) == np.sign(df["actual_ret"]))) * 100

st.header("Results, seed 42, 491 test days")
st.caption(
    "Metrics below are recomputed in this app from predictions_improved.csv. "
    "Mean over three seeds (42, 1, 7): MAE 2.99, RMSE 3.77, "
    "directional accuracy 46.37%."
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("MAE (price, USD)", f"{mae:.2f}")
col2.metric("RMSE (price, USD)", f"{rmse:.2f}")
col3.metric("Directional accuracy", f"{da:.2f}%")
col4.metric("Persistence MAE (price, USD)", "1.88")

st.header("Actual vs predicted close")
st.caption(
    "Test days are in chronological order, 1 to 491. The CSV has no date "
    "column, so the x-axis is the test day number, not a calendar date."
)

start, end = st.slider(
    "Test day range",
    min_value=1,
    max_value=len(df),
    value=(1, len(df)),
    help="Drag the ends to zoom into part of the test set.",
)
view = df[(df["test_day"] >= start) & (df["test_day"] <= end)]

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(view["test_day"], view["actual"], label="Actual close", linewidth=1.5)
ax.plot(view["test_day"], view["predicted"], label="Predicted close", linewidth=1.5)
ax.set_xlabel("Test day")
ax.set_ylabel("AAPL close (USD)")
ax.set_title(f"Actual vs predicted close, test days {start} to {end}")
ax.legend()
ax.grid(True, alpha=0.3)
st.pyplot(fig)

st.caption(
    f"Showing {len(view)} of 491 test days. "
    f"MAE over the shown range: "
    f"{float(np.mean(np.abs(view['actual'] - view['predicted']))):.2f} USD."
)

barchart = BASE / "figures" / "results_barchart.png"
if barchart.exists():
    st.image(
        str(barchart),
        caption="Model vs reported baseline values (MAE 5.16, RMSE 7.69). "
        "Note: the baseline code was not available to re-run, so that "
        "comparison uses reported values and is not a same-run comparison.",
    )

pva = BASE / "figures" / "predictvsactual.png"
if pva.exists():
    st.image(str(pva), caption="Predicted vs actual close, full test set.")

st.header("Model")
st.markdown(
    """
- **Model:** PatchTST-GAN. A transformer-based PatchTST generator replaces
  the convolution-based generator of the Attentive TCN-GAN framework.
  The discriminator is Linear(1, 64), LeakyReLU(0.2), Linear(64, 1), Sigmoid.
- **Task:** predict the next-day log return of AAPL Close.
- **Lookback:** 60 days. Patch length 10, stride 5.
- **Size:** d_model 128, 4 attention heads, 2 transformer layers,
  dim_feedforward 256, dropout 0.1.
- **Training:** Adam, learning rate 1e-4, batch size 32, 30 epochs.
  Generator loss is the adversarial loss plus lambda times MSE, lambda 1.0.
- **Seeds:** 42, 1, 7. Seed 42 is shown here.
- **Data:** AAPL daily data (Open, High, Low, Close, Volume) from Yahoo
  Finance, 1 January 2015 to 31 December 2024.
- **Split:** chronological, 80% train and 20% test, 1,963 train samples
  and 491 test samples. Scalers are fit on training data only.
  No test data is used in training.
"""
)

arch = BASE / "figures" / "ArchDiagram.png"
if arch.exists():
    st.image(str(arch), caption="Stockwise model architecture.")

st.header("What the numbers mean")
st.markdown(
    """
- **MAE, mean absolute error, 2.95 USD.** On average, the predicted close
  is 2.95 dollars away from the actual close. Smaller is better.
- **RMSE, root mean squared error, 3.77 USD.** Like MAE, but large errors
  count more, because errors are squared before averaging. Smaller is better.
- **Directional accuracy, 45.82%.** The share of test days on which the
  sign of the predicted next-day move matches the sign of the actual
  next-day move. Random guessing would get about 50%, so 45.82% is
  below random guessing.
- **Persistence, MAE 1.88 USD and RMSE 2.54 USD.** Persistence is the
  simplest possible forecast: predict that tomorrow's price is today's
  price. It beats this model, which means the model adds no value
  over doing nothing. That is why the model should not be used on its
  own for trading decisions.
- **Why this matters.** A model can look good against one baseline and
  still lose to the simplest one. Reporting persistence alongside the
  model is the honest check, and here the model fails it.
"""
)

st.header("Project")
st.markdown(
    "Code only, no paper files: "
    "[github.com/summaira-muzaffar/stockwise]"
    "(https://github.com/summaira-muzaffar/stockwise)"
)
st.caption(
    "Author: Summaira Muzaffar. The experiment script is run_improved.py, "
    "and the same experiment is in stockwise_improved_experiment.ipynb."
)
