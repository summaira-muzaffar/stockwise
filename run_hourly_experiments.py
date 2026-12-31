#!/usr/bin/env python3
"""Stockwise hourly experiments (standalone, reproducible).

Source: Yahoo Finance hourly bars, period=730d (Yahoo's hourly limit;
no Alpaca account/key used). AAPL, regular session bars stamped
09:30..15:30 America/New_York (7 bars/full day, fewer on half days).

Features: 60 hourly bars of log returns of Open/High/Low/Close/Volume
ending at the origin bar, standardised with train-only statistics.
The overnight return (previous 15:30 close to next 09:30 close) is
one step inside the feature window; it is past information only.

Horizons (persistence = zero return over the SAME horizon):
- next_hour: origin is not the last bar of its session; target is the
  next bar in the SAME session. No overnight gap in the target.
  Origins at 15:30 are excluded for this horizon and counted.
- next_day: target is the bar at the same clock time on the next
  trading date present in the data; samples whose same-clock bar is
  missing (half days) are excluded and counted. The target return
  therefore contains exactly one overnight gap.

Chronological 80/20 split, scalers fit on train only. GANs share the
daily paper's discriminator, lambda=1.0, Adam lr 1e-4, batch 32.
EPOCHS env var overrides epochs (notebook smoke test uses 1).
"""
import json, os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA = os.path.join(HERE, "data"); os.makedirs(DATA, exist_ok=True)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
PREDICTIONS = os.path.join(HERE, "predictions"); os.makedirs(PREDICTIONS, exist_ok=True)
LOOKBACK = 60
EPOCHS = int(os.environ.get("EPOCHS", "20"))  # 20 hourly epochs > daily gradient steps (larger train set)
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
LAMBDA = 1.0
TICKER = "AAPL"

def load_hourly(ticker=TICKER):
    cache = os.path.join(DATA, f"{ticker}_1h.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    import yfinance as yf
    df = yf.download(ticker, period="730d", interval="1h",
                     auto_adjust=True, progress=False, threads=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    assert len(df) > 4000, f"only {len(df)} hourly bars returned"
    df.to_csv(cache)
    return df

def make_samples(df, horizon):
    """Return X, y, last_close, actual_close, origin_times, stats."""
    vals = df[["Open", "High", "Low", "Close", "Volume"]].values.astype(float)
    vals = np.where(vals <= 0, np.nan, vals)
    logret = np.full_like(vals, np.nan)
    logret[1:] = np.log(vals[1:] / vals[:-1])   # logret[i]: bar i-1 -> i
    times = df.index
    dates = np.array([t.date() for t in times])
    clocks = np.array([t.strftime("%H:%M") for t in times])
    # map (date, clock) -> row, and sorted unique dates
    pos = {(d, c): i for i, (d, c) in enumerate(zip(dates, clocks))}
    uniq_dates = sorted(set(dates))
    next_date = {uniq_dates[i]: uniq_dates[i + 1] for i in range(len(uniq_dates) - 1)}
    X, y, last, actual, origins = [], [], [], [], []
    excluded = 0
    for i in range(LOOKBACK, len(df)):          # origin bar i
        window = logret[i - LOOKBACK + 1:i + 1]  # 60 returns ending at i
        if not np.isfinite(window).all():
            excluded += 1; continue
        if horizon == "next_hour":
            j = i + 1
            if j >= len(df) or dates[j] != dates[i]:
                excluded += 1; continue          # last bar: no same-session target
        elif horizon == "next_day":
            nd = next_date.get(dates[i])
            if nd is None or (nd, clocks[i]) not in pos:
                excluded += 1; continue          # half day / no next date
            j = pos[(nd, clocks[i])]
        else:
            raise ValueError(horizon)
        target = np.log(vals[j, 3] / vals[i, 3])
        X.append(window); y.append(target)
        last.append(vals[i, 3]); actual.append(vals[j, 3]); origins.append(times[i])
    X, y = np.array(X), np.array(y).reshape(-1, 1)
    last, actual = np.array(last), np.array(actual)
    assert np.allclose(y.flatten(), np.log(actual / last)), "misaligned target"
    return X, y, last, actual, origins, excluded

def split_scale(X, y, frac=0.8):
    split = int(frac * len(X))
    sx = StandardScaler().fit(X[:split].reshape(-1, 5))
    Xs = sx.transform(X.reshape(-1, 5)).reshape(X.shape)
    sy = StandardScaler().fit(y[:split])
    ys = sy.transform(y)
    return Xs, ys, sy, split

class DS(Dataset):
    def __init__(s, X, y):
        s.X = torch.tensor(X, dtype=torch.float32); s.y = torch.tensor(y, dtype=torch.float32)
    def __len__(s): return len(s.X)
    def __getitem__(s, i): return s.X[i], s.y[i]

class PatchGen(nn.Module):
    """Same as daily paper: patches mix all 5 channels, learned
    positional embedding on patch tokens, no instance norm
    (PatchTST-inspired, not canonical)."""
    def __init__(s, patch=10, stride=5, d=128, heads=4, layers=2, feats=5):
        super().__init__(); s.patch, s.stride = patch, stride
        s.proj = nn.Linear(patch * feats, d)
        s.pos = nn.Parameter(torch.zeros(1, (60 - patch) // stride + 1, d))
        nn.init.normal_(s.pos, std=0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=256, dropout=0.1,
            batch_first=True), num_layers=layers)
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
    def forward(s, x):
        p = x.unfold(1, s.patch, s.stride).contiguous().view(x.size(0), -1, s.patch * x.size(2))
        return s.head(s.enc(s.proj(p) + s.pos).mean(dim=1))

class TCNGen(nn.Module):
    def __init__(s, feats=5, ch=64):
        super().__init__(); layers = []
        for dil in (1, 2, 4, 8, 16):
            layers += [nn.Conv1d(feats if dil == 1 else ch, ch, 3,
                                 dilation=dil, padding=2 * dil), nn.ReLU(), nn.Dropout(0.1)]
        s.conv = nn.Sequential(*layers); s.attn = nn.Linear(ch, 1)
        s.head = nn.Sequential(nn.LayerNorm(ch), nn.Linear(ch, 1))
    def forward(s, x):
        h = s.conv(x.transpose(1, 2))[:, :, :x.size(1)]
        w = torch.softmax(s.attn(h.transpose(1, 2)), dim=1)
        return s.head((h.transpose(1, 2) * w).sum(dim=1))

class LSTMReg(nn.Module):
    def __init__(s, feats=5, hidden=64):
        super().__init__(); s.lstm = nn.LSTM(feats, hidden, batch_first=True)
        s.head = nn.Linear(hidden, 1)
    def forward(s, x):
        out, _ = s.lstm(x); return s.head(out[:, -1])

class Disc(nn.Module):
    def __init__(s):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(1, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1), nn.Sigmoid())
    def forward(s, x): return s.net(x)

def train_gan(gen, Xtr, ytr, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    disc = Disc()
    go = optim.Adam(gen.parameters(), lr=1e-4); do = optim.Adam(disc.parameters(), lr=1e-4)
    bce, mse = nn.BCELoss(), nn.MSELoss()
    loader = DataLoader(DS(Xtr, ytr), batch_size=32, shuffle=True)
    gen.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            real, fake = torch.ones(len(xb), 1), torch.zeros(len(xb), 1)
            with torch.no_grad(): fp = gen(xb)
            dloss = bce(disc(yb), real) + bce(disc(fp), fake)
            do.zero_grad(); dloss.backward(); do.step()
            preds = gen(xb)
            gloss = bce(disc(preds), real) + LAMBDA * mse(preds, yb)
            go.zero_grad(); gloss.backward(); go.step()
    return gen

def train_reg(model, Xtr, ytr, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = optim.Adam(model.parameters(), lr=1e-3); mse = nn.MSELoss()
    loader = DataLoader(DS(Xtr, ytr), batch_size=32, shuffle=True)
    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            opt.zero_grad(); loss = mse(model(xb), yb); loss.backward(); opt.step()
    return model

def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).numpy().flatten()

def run_horizon(df, horizon, seeds=(42, 1, 7)):
    X, y, last, actual, origins, excluded = make_samples(df, horizon)
    Xs, ys, sy, split = split_scale(X, y)
    Xtr, Xte, ytr = Xs[:split], Xs[split:], ys[:split]
    aret = np.log(actual[split:] / last[split:])
    rows, preds = [], {}
    def add(model, pred_scaled, seed=""):
        pr = (sy.inverse_transform(np.asarray(pred_scaled).reshape(-1, 1)).flatten()
              if pred_scaled is not None else np.zeros(len(Xte)))
        pred_price = last[split:] * np.exp(pr)
        mae_p = float(np.mean(np.abs(actual[split:] - pred_price)))
        rmse_p = float(np.sqrt(np.mean((actual[split:] - pred_price) ** 2)))
        mae_r = float(np.mean(np.abs(aret - pr)))
        da = float(np.mean(np.sign(pr) == np.sign(aret)) * 100)
        err, perr = np.abs(aret - pr), np.abs(aret)
        if model == "Persistence":
            p_t = p_w = float("nan")
        else:
            _, p_t = stats.ttest_rel(err, perr)
            try: _, p_w = stats.wilcoxon(err, perr)
            except Exception: p_w = float("nan")
        rows.append(dict(horizon=horizon, model=model, seed=seed, n_test=len(Xte),
                         mae_price=mae_p, rmse_price=rmse_p, mae_ret=mae_r,
                         da=(float("nan") if model == "Persistence" else da),
                         paired_t_p_vs_persistence=float(p_t),
                         wilcoxon_p_vs_persistence=float(p_w)))
        preds[f"{model}_{seed}"] = pr
        pd.DataFrame(rows).to_csv(os.path.join(RESULTS, f"results_hourly_{horizon}_partial.csv"), index=False)
        print(horizon, model, seed, "MAEprice", round(mae_p, 4),
              "MAEret", round(mae_r, 6), "DA", round(da, 2), flush=True)
    add("Persistence", None)
    ridge = Ridge(alpha=1.0).fit(Xtr.reshape(len(Xtr), -1), ytr.flatten())
    add("LinearRidge", ridge.predict(Xte.reshape(len(Xte), -1)))
    from xgboost import XGBRegressor
    xgb = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                       subsample=0.9, colsample_bytree=0.5, n_jobs=4, random_state=42)
    xgb.fit(Xtr.reshape(len(Xtr), -1), ytr.flatten())
    add("XGBoost", xgb.predict(Xte.reshape(len(Xte), -1)))
    torch.manual_seed(42)
    add("LSTM", predict(train_reg(LSTMReg(), Xtr, ytr, 42), Xte), 42)
    for seed in seeds:
        torch.manual_seed(seed)
        add("PatchTST-GAN", predict(train_gan(PatchGen(), Xtr, ytr, seed), Xte), seed)
        torch.manual_seed(seed)
        add("TCN-GAN", predict(train_gan(TCNGen(), Xtr, ytr, seed), Xte), seed)
    meta = dict(horizon=horizon, n_bars=int(len(df)), n_samples=int(len(X)),
                n_train=int(split), n_test=int(len(Xte)), excluded_origins=int(excluded),
                first_origin=str(origins[0]), last_origin=str(origins[-1]),
                test_first_origin=str(origins[split]),
                persistence_mae_ret=float(np.mean(np.abs(aret))))
    pd.DataFrame({"origin": [str(o) for o in origins[split:]],
                  "last_close": last[split:], "actual_close": actual[split:],
                  "actual_ret": aret, **{k + "_pred_ret": v for k, v in preds.items()}}
                 ).to_csv(os.path.join(PREDICTIONS, f"predictions_hourly_{horizon}.csv"), index=False)
    return rows, meta

if __name__ == "__main__":
    t0 = time.time()
    df = load_hourly()
    print("bars", len(df), df.index.min(), "->", df.index.max(), flush=True)
    all_rows, metas = [], []
    for horizon in os.environ.get("HORIZONS", "next_hour,next_day").split(","):
        rows, meta = run_horizon(df, horizon)
        all_rows += rows; metas.append(meta)
        pd.DataFrame(all_rows).to_csv(os.path.join(RESULTS, f"results_hourly_{horizon}.csv"), index=False)
        json.dump(metas, open(os.path.join(RESULTS, f"meta_hourly_{horizon}.json"), "w"), indent=2)
        print("elapsed", round(time.time() - t0), "s", flush=True)
    res = pd.DataFrame(all_rows)
    res.to_csv(os.path.join(RESULTS, "results_hourly_all.csv"), index=False)
    print(res.groupby(["horizon", "model"])[["mae_price", "mae_ret", "da"]]
          .agg(["mean", "std", "count"]).round(6))
    print(json.dumps(metas, indent=2))
    print("HOURLY_EXPERIMENT_OK")
