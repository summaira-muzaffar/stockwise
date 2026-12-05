#!/usr/bin/env python3
"""Improved Stockwise model (v2): fully stationary inputs and target.

Changes vs the returns rebuild (run_returns.py), which gave price
MAE 2.17 (worse than persistence 1.88) and a true directional
accuracy of 44.33% (below chance):
  1. INPUTS are now stationary too: the 60-day window holds log
     returns of Open/High/Low/Close and the log change in Volume
     (5 features), each standardised (z-score, fit on TRAIN only).
     Before, the inputs were MinMax-scaled price LEVELS, so the
     model still saw price levels it had never seen in the test
     period.
  2. TARGET is the next-day log return of Close, STANDARDISED
     (z-score, fit on TRAIN returns only) instead of MinMax-scaled.
     MinMax put the zero-return point at about 0.55, so a model
     outputting near 0.5 predicted a slightly NEGATIVE return,
     biasing the direction below chance in a rising market.
     Standardising puts zero return near 0, so the sign is unbiased.
  3. LAMBDA is 1.0 instead of 10. With a standardised target the
     MSE is on the order of 1, so lambda 1 balances it against the
     adversarial loss (~0.69); lambda 10 would make the GAN term
     irrelevant.
Everything else is unchanged from the notebook: PatchTSTGenerator
(patch 10, stride 5, d_model 128, heads 4, layers 2), fully
connected discriminator, Adam lr 1e-4, batch 32, 30 epochs, train
ONCE on the train split only, seeds 42/1/7, mean +- std reported.
Evaluation: price MAE/RMSE (pred_price = last_close *
exp(pred_logret)), return MAE/RMSE, true directional accuracy
(sign of predicted vs actual next-day move), persistence baseline
(predict yesterday's price), regime MAE/RMSE on the test set.
"""
import numpy as np
import pandas as pd
import yfinance as yf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

LOOKBACK = 60
SEEDS = [42, 1, 7]
EPOCHS = 30
LAMBDA = 1.0

# ---------------------------------------------------------------- data
df = yf.download("AAPL", start="2015-01-01", end="2024-12-31",
                 auto_adjust=True, progress=False)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
df.dropna(inplace=True)
n = len(df)
print("rows:", n, "| first:", df.index[0].date(),
      "| last:", df.index[-1].date())

# log returns per column: ret[t] = ln(val[t] / val[t-1]), t = 1..n-1
vals = df.values.astype(float)
logret_all = np.log(vals[1:] / vals[:-1])  # shape (n-1, 5)
# sample s (0-indexed): window = returns of days s+1..s+60
# (logret_all[k] is the return of day k+1), target = Close return
# of day s+61, the day AFTER the window. The target must NOT be
# in the window, and last_close is the Close of the window's last
# day (s+60), actual_price the Close of the target day (s+61).
n_samples = n - LOOKBACK - 1  # 2454
split = int(0.8 * n_samples)  # 1963 train, 491 test
X_raw = np.array([logret_all[s:s + LOOKBACK]
                  for s in range(n_samples)])  # (2454, 60, 5)
y_raw = logret_all[60:60 + n_samples, 3].reshape(-1, 1)  # Close ret
print("X:", X_raw.shape, "y:", y_raw.shape, "| train:", split,
      "| test:", n_samples - split)
scaler_X = StandardScaler()
X = scaler_X.fit_transform(
    X_raw[:split].reshape(-1, 5)).reshape(X_raw[:split].shape)
X = np.concatenate([X, scaler_X.transform(
    X_raw[split:].reshape(-1, 5)).reshape(X_raw[split:].shape)])
scaler_y = StandardScaler()
y = np.concatenate([scaler_y.fit_transform(y_raw[:split]),
                    scaler_y.transform(y_raw[split:])])
last_close = vals[LOOKBACK:LOOKBACK + n_samples, 3]
actual_price = vals[LOOKBACK + 1:LOOKBACK + 1 + n_samples, 3]
actual_ret = y_raw.flatten()
# sanity check: target return must equal ln(actual/last_close).
# This verifies the target, last_close and actual_price are all
# aligned to the same day (the day after the window). The target
# is logret_all[s+60] while the window's last Close return is
# logret_all[s+59], so the target is not inside the window.
assert np.allclose(actual_ret,
                   np.log(actual_price / last_close)), "target misaligned"
print("alignment check passed: target = ln(actual/last_close)")


class StockDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class PatchEmbedding(nn.Module):
    def __init__(self, patch_len, stride, d_model, in_channels):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.proj = nn.Linear(patch_len * in_channels, d_model)

    def forward(self, x):
        patches = x.unfold(dimension=1, size=self.patch_len,
                           step=self.stride)
        patches = patches.contiguous().view(patches.size(0),
                                            patches.size(1), -1)
        return self.proj(patches)


class PatchTSTGenerator(nn.Module):
    def __init__(self, seq_len=60, patch_len=10, stride=5, d_model=128,
                 n_heads=4, n_layers=2, features=5):
        super().__init__()
        self.patch_embed = PatchEmbedding(patch_len, stride, d_model,
                                          features)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=256,
            dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer,
                                                 num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model),
                                  nn.Linear(d_model, 1))

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.head(x)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid())

    def forward(self, x):
        return self.net(x)


def train_gan(generator, discriminator, dataloader, epochs=30):
    g_opt = optim.Adam(generator.parameters(), lr=1e-4)
    d_opt = optim.Adam(discriminator.parameters(), lr=1e-4)
    adv_criterion = nn.BCELoss()
    reg_criterion = nn.MSELoss()
    for epoch in range(epochs):
        for X_batch, y_batch in dataloader:
            batch = X_batch.size(0)
            real = torch.ones(batch, 1)
            fake = torch.zeros(batch, 1)
            with torch.no_grad():
                fake_vals = generator(X_batch)
            d_real = discriminator(y_batch)
            d_fake = discriminator(fake_vals)
            d_loss = (adv_criterion(d_real, real) +
                      adv_criterion(d_fake, fake))
            d_opt.zero_grad()
            d_loss.backward()
            d_opt.step()
            preds = generator(X_batch)
            adv_loss = adv_criterion(discriminator(preds), real)
            reg_loss = reg_criterion(preds, y_batch)
            g_loss = adv_loss + LAMBDA * reg_loss
            g_opt.zero_grad()
            g_loss.backward()
            g_opt.step()
        if epoch in (0, epochs - 1):
            print(f"  epoch {epoch+1} | D {d_loss.item():.4f} | "
                  f"G {g_loss.item():.4f}")


X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
train_loader = DataLoader(StockDataset(X_train, y_train),
                          batch_size=32, shuffle=True)

results = []
for seed in SEEDS:
    torch.manual_seed(seed)
    np.random.seed(seed)
    G = PatchTSTGenerator(seq_len=60, patch_len=10, stride=5,
                          d_model=128, n_heads=4, n_layers=2, features=5)
    D = Discriminator()
    print(f"\n=== seed {seed} ===")
    train_gan(G, D, train_loader, epochs=EPOCHS)
    G.eval()
    with torch.no_grad():
        pred_scaled = G(torch.tensor(X_test,
                                     dtype=torch.float32)).numpy()
    pred_ret = scaler_y.inverse_transform(pred_scaled).flatten()
    test_ret = actual_ret[split:]
    test_price = actual_price[split:]
    test_last = last_close[split:]
    pred_price = test_last * np.exp(pred_ret)
    mae_p = mean_absolute_error(test_price, pred_price)
    rmse_p = float(np.sqrt(mean_squared_error(test_price, pred_price)))
    mae_r = mean_absolute_error(test_ret, pred_ret)
    rmse_r = float(np.sqrt(mean_squared_error(test_ret, pred_ret)))
    da = float(np.mean(np.sign(pred_ret) == np.sign(test_ret)) * 100)
    pers_mae = float(np.mean(np.abs(test_price - test_last)))
    print(f"seed {seed}: price MAE {mae_p:.4f} RMSE {rmse_p:.4f} | "
          f"return MAE {mae_r:.5f} RMSE {rmse_r:.5f} | DA {da:.2f}% | "
          f"persistence price MAE {pers_mae:.4f}")
    results.append((mae_p, rmse_p, mae_r, rmse_r, da))
    if seed == SEEDS[0]:
        pd.DataFrame({"actual": test_price, "predicted": pred_price,
                      "actual_ret": test_ret,
                      "predicted_ret": pred_ret}).to_csv(
            "predictions_improved.csv", index=False)
        pct = np.abs(np.diff(test_price) / test_price[:-1])
        thresh = np.percentile(pct, 75)
        high = np.zeros(len(test_price), dtype=bool)
        high[1:] = pct >= thresh
        resid = test_price - pred_price
        for name, mask in (("HIGH", high), ("LOW", ~high)):
            print(f"  {name}: {mask.sum()} samples, MAE "
                  f"{np.mean(np.abs(resid[mask])):.4f}, RMSE "
                  f"{np.sqrt(np.mean(resid[mask] ** 2)):.4f}")
        print(f"  mean residual: {np.mean(resid):.4f} | "
              f"pred price range {pred_price.min():.2f}-{pred_price.max():.2f} "
              f"vs actual {test_price.min():.2f}-{test_price.max():.2f}")

arr = np.array(results)
print("\n=== MEAN over seeds ===")
for j, name in enumerate(["price MAE", "price RMSE", "return MAE",
                          "return RMSE", "DA"]):
    print(f"{name}: {arr[:, j].mean():.4f} +- {arr[:, j].std():.4f}")
print("saved predictions_improved.csv (seed 42)")
