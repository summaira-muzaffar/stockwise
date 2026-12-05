# Stockwise showcase UI

A Streamlit showcase for Stockwise, a PatchTST-GAN model for next-day
forecasting of Apple (AAPL) stock. It shows the honest results, an
interactive actual vs predicted chart, the model settings, and what
the numbers mean in plain words.

The honest result, stated at the top of the app: the model does not
beat a naive persistence forecast (model MAE 2.95, persistence MAE
1.88), and its directional accuracy, 45.82%, is below random guessing.
Do not use this model on its own for trading decisions.

## How to run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints, usually
http://localhost:8501.

## Files

- `app.py`: the Streamlit app.
- `predictions_improved.csv`: seed 42 test predictions, 491 rows
  (actual and predicted price, actual and predicted log return).
  The app recomputes MAE, RMSE, and directional accuracy from this file.
- `figures/ArchDiagram.png`: model architecture figure.
- `figures/predictvsactual.png`: predicted vs actual figure from the run.
- `figures/results_barchart.png`: model vs reported baseline values.
- `requirements.txt`: streamlit, pandas, numpy, matplotlib.

## Project

Code only, no paper files:
https://github.com/summaira-muzaffar/stockwise

## Numbers shown

Seed 42, 491 test days, recomputed from the CSV in the app:
MAE 2.95, RMSE 3.77, directional accuracy 45.82%.
Mean over three seeds (42, 1, 7): MAE 2.99, RMSE 3.77,
directional accuracy 46.37%. Persistence: MAE 1.88, RMSE 2.54.
