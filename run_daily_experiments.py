#!/usr/bin/env python3
"""Stockwise daily experiments (standalone, reproducible).

ONE pipeline for every model: 60-day windows of log returns of
Open/High/Low/Close/Volume, standardised with train-only statistics,
target = next-day Close log return (standardised, train only).
Horizon: next trading day. Daily bars, so overnight/weekend gaps are
inside the close-to-close return; no intraday data is used.
Models: persistence, ridge, XGBoost, LSTM, PatchTST-GAN, TCN-GAN,
plus MSE-only ablations PatchTST-MSE and TCN-MSE (same generators,
same seeds/epochs/lr as the GAN generators, no discriminator and no
adversarial loss) to isolate the effect of adversarial training.
PatchTST generator includes a learned positional embedding.
GAN seeds: AAPL 42/1/7, the other 24 stocks seed 42; baselines on all 25.
Significance: every AAPL model/seed vs persistence; PatchTST-GAN vs
TCN-GAN per AAPL seed, pooled over AAPL seeds, and pooled over the
25 stocks at seed 42. Backtest: AAPL PatchTST-GAN seed 42, long/flat,
10 bps per position change.
Data: downloaded with yfinance (2015-01-01 to 2025-01-01, auto-adjusted)
into a data/ cache, AAPL included. NOTE: the paper's AAPL numbers came
from a cached local AAPL series; a fresh yfinance download may differ
slightly (adjustments/revisions), so rerun numbers may differ a little.
Env: EPOCHS overrides epochs (default 30; EPOCHS=1 for a smoke test),
TICKERS=AAPL,MSFT restricts tickers for a smoke test.
Outputs: results/ and predictions/ CSVs + significance_backtest.json.
No numbers are hard-coded; no API key is needed.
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
RESULTS = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results")); os.makedirs(RESULTS, exist_ok=True)
PREDICTIONS = os.environ.get("PRED_DIR", os.path.join(HERE, "predictions")); os.makedirs(PREDICTIONS, exist_ok=True)
LOOKBACK, LAMBDA = 60, 1.0
EPOCHS = int(os.environ.get("EPOCHS", "30"))
TICKERS = ["AAPL","MSFT","GOOGL","AMZN","META","NVDA","JPM","BAC","V","MA",
           "UNH","JNJ","PG","HD","XOM","CVX","WMT","DIS","NFLX","CRM",
           "ADBE","PEP","KO","MRK","COST"]  # 25, across sectors

def load(ticker):
    cache = os.path.join(DATA, f"{ticker}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    import yfinance as yf
    for attempt in range(4):
        try:
            df = yf.download(ticker, start="2015-01-01", end="2025-01-01",
                             auto_adjust=True, progress=False, threads=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open","High","Low","Close","Volume"]].dropna()
            if len(df) > 2000:
                df.to_csv(cache); return df
        except Exception as e:
            print(ticker, "attempt", attempt, "failed", e)
        time.sleep(5)
    return None

def make_samples(df):
    vals = df[["Open","High","Low","Close","Volume"]].values.astype(float)
    vals = np.where(vals <= 0, np.nan, vals)
    logret = np.log(vals[1:] / vals[:-1])
    ok = np.isfinite(logret).all(axis=1)
    n = len(df); n_samples = n - LOOKBACK - 1
    X = np.array([logret[s:s+LOOKBACK] for s in range(n_samples)])
    y = logret[LOOKBACK:LOOKBACK+n_samples, 3].reshape(-1,1)
    last_close = vals[LOOKBACK:LOOKBACK+n_samples, 3]
    actual = vals[LOOKBACK+1:LOOKBACK+1+n_samples, 3]
    assert np.allclose(y.flatten(), np.log(actual/last_close)), "misaligned"
    return X, y, last_close, actual

def split_scale(X, y, frac=0.8):
    split = int(frac*len(X))
    sx = StandardScaler().fit(X[:split].reshape(-1,5))
    Xs = np.concatenate([sx.transform(X[:split].reshape(-1,5)).reshape(X[:split].shape),
                         sx.transform(X[split:].reshape(-1,5)).reshape(X[split:].shape)])
    sy = StandardScaler().fit(y[:split])
    ys = np.concatenate([sy.transform(y[:split]), sy.transform(y[split:])])
    return Xs, ys, sy, split

class DS(Dataset):
    def __init__(s,X,y): s.X=torch.tensor(X,dtype=torch.float32); s.y=torch.tensor(y,dtype=torch.float32)
    def __len__(s): return len(s.X)
    def __getitem__(s,i): return s.X[i], s.y[i]

class PatchGen(nn.Module):
    """Patches mix all 5 channels in one Linear, with a learned
    positional embedding added to the patch tokens. No per-series
    instance norm (differs from canonical PatchTST
    channel-independence + RevIN)."""
    def __init__(s, patch=10, stride=5, d=128, heads=4, layers=2, feats=5):
        super().__init__(); s.patch, s.stride = patch, stride
        s.proj = nn.Linear(patch*feats, d)
        s.pos = nn.Parameter(torch.zeros(1, (60-patch)//stride+1, d))
        nn.init.normal_(s.pos, std=0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=256, dropout=0.1,
            batch_first=True), num_layers=layers)
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,1))
    def forward(s,x):
        p = x.unfold(1, s.patch, s.stride).contiguous().view(x.size(0),-1,s.patch*x.size(2))
        return s.head(s.enc(s.proj(p) + s.pos).mean(dim=1))

class TCNGen(nn.Module):
    """Attentive TCN generator in the SAME pipeline: dilated causal
    convolutions + attention pooling over time."""
    def __init__(s, feats=5, ch=64):
        super().__init__()
        layers=[]
        for dil in (1,2,4,8,16):
            layers += [nn.Conv1d(feats if dil==1 else ch, ch, 3, dilation=dil, padding=2*dil),
                       nn.ReLU(), nn.Dropout(0.1)]
        s.conv = nn.Sequential(*layers); s.attn = nn.Linear(ch,1)
        s.head = nn.Sequential(nn.LayerNorm(ch), nn.Linear(ch,1))
    def forward(s,x):
        h = s.conv(x.transpose(1,2))[:, :, :x.size(1)]  # causal trim
        w = torch.softmax(s.attn(h.transpose(1,2)), dim=1)
        return s.head((h.transpose(1,2)*w).sum(dim=1))

class LSTMReg(nn.Module):
    def __init__(s, feats=5, hidden=64):
        super().__init__(); s.lstm = nn.LSTM(feats, hidden, batch_first=True)
        s.head = nn.Linear(hidden,1)
    def forward(s,x):
        out,_ = s.lstm(x); return s.head(out[:,-1])

class Disc(nn.Module):
    def __init__(s):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(1,64), nn.LeakyReLU(0.2), nn.Linear(64,1), nn.Sigmoid())
    def forward(s,x): return s.net(x)

def train_gan(gen, Xtr, ytr, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    disc = Disc()
    go = optim.Adam(gen.parameters(), lr=1e-4); do = optim.Adam(disc.parameters(), lr=1e-4)
    bce, mse = nn.BCELoss(), nn.MSELoss()
    loader = DataLoader(DS(Xtr,ytr), batch_size=32, shuffle=True)
    gen.train()
    for _ in range(EPOCHS):
        for xb,yb in loader:
            real, fake = torch.ones(len(xb),1), torch.zeros(len(xb),1)
            with torch.no_grad(): fp = gen(xb)
            dloss = bce(disc(yb),real) + bce(disc(fp),fake)
            do.zero_grad(); dloss.backward(); do.step()
            preds = gen(xb)
            gloss = bce(disc(preds),real) + LAMBDA*mse(preds,yb)
            go.zero_grad(); gloss.backward(); go.step()
    return gen

def train_reg(model, Xtr, ytr, seed, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = optim.Adam(model.parameters(), lr=lr); mse = nn.MSELoss()
    loader = DataLoader(DS(Xtr,ytr), batch_size=32, shuffle=True)
    model.train()
    for _ in range(EPOCHS):
        for xb,yb in loader:
            opt.zero_grad(); loss = mse(model(xb),yb); loss.backward(); opt.step()
    return model

def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X,dtype=torch.float32)).numpy().flatten()

def metrics(actual_price, last_close, pred_ret):
    pred_price = last_close*np.exp(pred_ret); actual_ret = np.log(actual_price/last_close)
    return dict(mae_price=float(np.mean(np.abs(actual_price-pred_price))),
                rmse_price=float(np.sqrt(np.mean((actual_price-pred_price)**2))),
                mae_ret=float(np.mean(np.abs(actual_ret-pred_ret))),
                da=float(np.mean(np.sign(pred_ret)==np.sign(actual_ret))*100),
                pred_price=pred_price, actual_ret=actual_ret)

def run_ticker(ticker, seeds_gan=(42,), do_gan=True):
    df = load(ticker)
    if df is None: print("SKIP", ticker); return None
    X,y,last,actual = make_samples(df)
    Xs,ys,sy,split = split_scale(X,y)
    Xtr,Xte,ytr = Xs[:split],Xs[split:],ys[:split]
    rows, preds = [], {}
    def add(model, pred_ret_scaled, seed=""):
        pr = sy.inverse_transform(pred_ret_scaled.reshape(-1,1)).flatten() \
             if pred_ret_scaled is not None else np.zeros(len(Xte))
        m = metrics(actual[split:], last[split:], pr)
        rows.append(dict(ticker=ticker, model=model, seed=seed, n_test=len(Xte),
                         mae_price=m["mae_price"], rmse_price=m["rmse_price"],
                         mae_ret=m["mae_ret"], da=(float("nan") if model=="Persistence" else m["da"])))
        preds[(model,str(seed))] = pr
        print(ticker, model, seed, "MAE", round(m["mae_price"],4),
              "RMSE", round(m["rmse_price"],4), "DA", round(m["da"],2), flush=True)
    add("Persistence", None)
    ridge = Ridge(alpha=1.0).fit(Xtr.reshape(len(Xtr),-1), ytr.flatten())
    add("LinearRidge", ridge.predict(Xte.reshape(len(Xte),-1)))
    try:
        from xgboost import XGBRegressor
        xgb = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                           subsample=0.9, colsample_bytree=0.5, n_jobs=4, random_state=42)
        xgb.fit(Xtr.reshape(len(Xtr),-1), ytr.flatten())
        add("XGBoost", xgb.predict(Xte.reshape(len(Xte),-1)))
    except Exception as e:
        print("XGBoost failed", ticker, e)
    torch.manual_seed(42); add("LSTM", predict(train_reg(LSTMReg(), Xtr, ytr, 42), Xte), 42)
    if do_gan:
        for seed in seeds_gan:
            torch.manual_seed(seed); add("PatchTST-GAN", predict(train_gan(PatchGen(), Xtr, ytr, seed), Xte), seed)
            torch.manual_seed(seed); add("TCN-GAN", predict(train_gan(TCNGen(), Xtr, ytr, seed), Xte), seed)
            # MSE-only ablation: identical generator/seed/epochs, lr matched
            # to the GAN generator (1e-4), adversarial term removed.
            torch.manual_seed(seed); add("PatchTST-MSE", predict(train_reg(PatchGen(), Xtr, ytr, seed, lr=1e-4), Xte), seed)
            torch.manual_seed(seed); add("TCN-MSE", predict(train_reg(TCNGen(), Xtr, ytr, seed, lr=1e-4), Xte), seed)
    return rows, preds, dict(actual=actual[split:], last=last[split:], split=split)

def _paired(err_a, err_b):
    """Paired t and Wilcoxon p-values for |error| arrays a vs b."""
    _, p_t = stats.ttest_rel(err_a, err_b)
    try:
        _, p_w = stats.wilcoxon(err_a, err_b)
    except Exception:
        p_w = float("nan")
    return float(p_t), float(p_w)

if __name__ == "__main__":
    t0 = time.time(); all_rows = []; store = {}
    tickers = os.environ.get("TICKERS", ",".join(TICKERS)).split(",")
    for t in tickers:
        seeds = (42, 1, 7) if t == "AAPL" else (42,)
        out = run_ticker(t, seeds_gan=seeds, do_gan=True)
        if out:
            rows, preds, meta = out; all_rows += rows; store[t] = (preds, meta)
        pd.DataFrame(all_rows).to_csv(os.path.join(RESULTS, "results_daily_all.csv"), index=False)
        print("elapsed", round(time.time() - t0), "s", flush=True)
    res = pd.DataFrame(all_rows)
    summ = res.groupby("model")[["mae_price", "rmse_price", "mae_ret", "da"]].agg(["mean", "std", "count"])
    summ.to_csv(os.path.join(RESULTS, "results_daily_summary.csv"))
    print(summ)
    # predictions for every ticker (seed-42 GANs + baselines; AAPL all seeds)
    frames = []
    for t, (preds, meta) in store.items():
        frames.append(pd.DataFrame({"ticker": t, "actual_close": meta["actual"],
            "last_close": meta["last"],
            "actual_ret": np.log(meta["actual"] / meta["last"]),
            **{f"{k[0]}_{k[1]}_pred_ret": v for k, v in preds.items()}}))
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(
            os.path.join(PREDICTIONS, "predictions_daily_all_tickers.csv"), index=False)
    out = {}
    if "AAPL" in store:
        preds, meta = store["AAPL"]; actual, last = meta["actual"], meta["last"]
        aret = np.log(actual / last)
        # every model / every seed vs persistence
        for key, pr in preds.items():
            if key[0] == "Persistence":
                continue
            err, perr = np.abs(aret - pr), np.abs(aret)
            p_t, p_w = _paired(err, perr)
            out[f"AAPL {key[0]} seed{key[1]} vs persistence"] = dict(
                mae_ret=float(err.mean()), persistence_mae_ret=float(perr.mean()),
                paired_t_p=p_t, wilcoxon_p=p_w)
        # PatchTST-GAN vs TCN-GAN: per seed, then pooled over AAPL seeds
        pooled_p, pooled_t = [], []
        for seed in (42, 1, 7):
            if ("PatchTST-GAN", str(seed)) in preds and ("TCN-GAN", str(seed)) in preds:
                ep = np.abs(aret - preds[("PatchTST-GAN", str(seed))])
                et = np.abs(aret - preds[("TCN-GAN", str(seed))])
                pooled_p.append(ep); pooled_t.append(et)
                p_t, p_w = _paired(ep, et)
                out[f"AAPL PatchTST-GAN vs TCN-GAN seed{seed}"] = dict(
                    patchtst_mae_ret=float(ep.mean()), tcn_mae_ret=float(et.mean()),
                    paired_t_p=p_t, wilcoxon_p=p_w)
        if pooled_p:
            ep, et = np.concatenate(pooled_p), np.concatenate(pooled_t)
            p_t, p_w = _paired(ep, et)
            out["AAPL PatchTST-GAN vs TCN-GAN pooled over seeds 42,1,7"] = dict(
                n_pairs=int(len(ep)), patchtst_mae_ret=float(ep.mean()),
                tcn_mae_ret=float(et.mean()), paired_t_p=p_t, wilcoxon_p=p_w)
        # backtest AAPL PatchTST seed42, long/flat, 10 bps per position change
        pr = preds[("PatchTST-GAN", "42")]
        pos = (pr > 0).astype(float); turn = np.abs(np.diff(np.concatenate([[0], pos])))
        strat = pos * aret - turn * 0.0010
        out["backtest_AAPL_PatchTST42"] = dict(
            strategy_total_return=float(np.exp(strat.sum()) - 1),
            buy_hold_total_return=float(np.exp(aret.sum()) - 1),
            strategy_sharpe=float(strat.mean() / strat.std() * np.sqrt(252)) if strat.std() > 0 else None,
            buy_hold_sharpe=float(aret.mean() / aret.std() * np.sqrt(252)),
            n_trades=int(turn.sum()), cost_bps_per_change=10, days=int(len(aret)))
        half = len(aret) // 2
        for name, sl in [("test_first_half", slice(0, half)), ("test_second_half", slice(half, None))]:
            out[name] = dict(days=int(len(aret[sl])),
                patchtst42_mae_price=float(np.mean(np.abs(actual[sl] - last[sl] * np.exp(pr[sl])))),
                persistence_mae_price=float(np.mean(np.abs(actual[sl] - last[sl]))))
        pd.DataFrame({"actual": actual, "last_close": last,
                      **{f"{k[0]}_{k[1]}_pred_ret": v for k, v in preds.items()}}
                     ).to_csv(os.path.join(PREDICTIONS, "predictions_daily_aapl.csv"), index=False)
    # pooled over all tickers run (seed 42): GANs vs persistence, PatchTST vs TCN
    pool = {"PatchTST-GAN": [], "TCN-GAN": [], "persistence": []}
    for t, (preds, meta) in store.items():
        aret_t = np.log(meta["actual"] / meta["last"])
        if ("PatchTST-GAN", "42") in preds and ("TCN-GAN", "42") in preds:
            pool["PatchTST-GAN"].append(np.abs(aret_t - preds[("PatchTST-GAN", "42")]))
            pool["TCN-GAN"].append(np.abs(aret_t - preds[("TCN-GAN", "42")]))
            pool["persistence"].append(np.abs(aret_t))
    if pool["PatchTST-GAN"]:
        ep = np.concatenate(pool["PatchTST-GAN"]); et = np.concatenate(pool["TCN-GAN"])
        e0 = np.concatenate(pool["persistence"]); n_tickers = len(pool["PatchTST-GAN"])
        for name, ea, eb, la, lb in [
                ("PatchTST-GAN seed42 vs persistence", ep, e0, "patchtst_mae_ret", "persistence_mae_ret"),
                ("TCN-GAN seed42 vs persistence", et, e0, "tcn_mae_ret", "persistence_mae_ret"),
                ("PatchTST-GAN vs TCN-GAN seed42", ep, et, "patchtst_mae_ret", "tcn_mae_ret")]:
            p_t, p_w = _paired(ea, eb)
            out[f"pooled {n_tickers} tickers {name}"] = dict(
                n_tickers=n_tickers, n_pairs=int(len(ea)),
                **{la: float(ea.mean()), lb: float(eb.mean())},
                paired_t_p=p_t, wilcoxon_p=p_w)
    json.dump(out, open(os.path.join(RESULTS, "significance_backtest.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))
    print("DAILY_EXPERIMENT_OK")
