#!/usr/bin/env python3
"""AAPL ablations for the Stockwise paper (one change at a time).

All variants use the identical daily pipeline, split, seeds (42, 1, 7),
epochs (30) and generator learning rate (1e-4) as
run_daily_experiments.py, unless the variant name says otherwise:

- PatchGAN-noPE:      learned positional embedding removed (frozen at 0)
- PatchGAN-PE-RevIN:  per-window, per-channel instance normalisation of
                      the input window before patching (RevIN-style,
                      input side only; target unchanged)
- PatchGAN-PE-condD:  conditional discriminator: input is the scalar
                      return plus window summary features (last, mean
                      and std of Close log returns, mean Volume log
                      return, all from the standardised window)
- PatchGAN-PE-lambda0.1 / lambda10: generator loss weight sensitivity
                      (main model uses lambda=1.0)
- PatchMSE-lr1e-3:    MSE-only PatchTST-inspired regressor at lr 1e-3
                      (main MSE-only ablation matches the GAN lr 1e-4)
- PatchGAN-PE-earlystop: last 20% of the training split held out as
                      validation; generator checkpoint with the lowest
                      validation MSE (checked each epoch) is restored.
                      Training data is therefore 80% of the main run's.

Outputs: results/results_ablations_aapl.csv and
predictions/predictions_ablations_aapl.csv (RESULTS_DIR/PRED_DIR env
vars override the folders; VARIANTS env var selects a comma-separated
subset for parallel shard runs).
"""
import copy, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
import run_daily_experiments as base

RESULTS = os.environ.get("RESULTS_DIR", base.RESULTS)
PREDICTIONS = os.environ.get("PRED_DIR", base.PREDICTIONS)
os.makedirs(RESULTS, exist_ok=True); os.makedirs(PREDICTIONS, exist_ok=True)
SEEDS = (42, 1, 7)


class PatchGenRevIN(base.PatchGen):
    def forward(s, x):
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True) + 1e-5
        return super().forward((x - mu) / sd)


class CondDisc(nn.Module):
    """Discriminator conditioned on window summary features."""
    def __init__(s, n_cond=4):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(1 + n_cond, 64), nn.LeakyReLU(0.2),
                              nn.Linear(64, 1), nn.Sigmoid())
    def forward(s, y, cond):
        return s.net(torch.cat([y, cond], dim=1))


def cond_features(xb):
    close = xb[:, :, 3]; vol = xb[:, :, 4]
    return torch.stack([close[:, -1], close.mean(1), close.std(1),
                        vol.mean(1)], dim=1)


def train_gan_variant(gen, Xtr, ytr, seed, lam=1.0, cond=False,
                      early_stop=False):
    torch.manual_seed(seed); np.random.seed(seed)
    if early_stop:
        n_val = int(0.2 * len(Xtr))
        Xval, yval = Xtr[-n_val:], ytr[-n_val:]
        Xtr, ytr = Xtr[:-n_val], ytr[:-n_val]
    disc = CondDisc() if cond else base.Disc()
    go = optim.Adam(gen.parameters(), lr=1e-4)
    do = optim.Adam(disc.parameters(), lr=1e-4)
    bce, mse = nn.BCELoss(), nn.MSELoss()
    loader = DataLoader(base.DS(Xtr, ytr), batch_size=32, shuffle=True)
    best_val, best_state = float("inf"), None
    for _ in range(base.EPOCHS):
        gen.train()
        for xb, yb in loader:
            real = torch.ones(len(xb), 1); fake = torch.zeros(len(xb), 1)
            c = cond_features(xb) if cond else None
            with torch.no_grad():
                fp = gen(xb)
            if cond:
                dloss = bce(disc(yb, c), real) + bce(disc(fp, c), fake)
            else:
                dloss = bce(disc(yb), real) + bce(disc(fp), fake)
            do.zero_grad(); dloss.backward(); do.step()
            preds = gen(xb)
            adv = bce(disc(preds, c), real) if cond else bce(disc(preds), real)
            gloss = adv + lam * mse(preds, yb)
            go.zero_grad(); gloss.backward(); go.step()
        if early_stop:
            gen.eval()
            with torch.no_grad():
                val = float(mse(gen(torch.tensor(Xval, dtype=torch.float32)),
                                torch.tensor(yval, dtype=torch.float32)))
            if val < best_val:
                best_val, best_state = val, copy.deepcopy(gen.state_dict())
    if early_stop and best_state is not None:
        gen.load_state_dict(best_state)
        print("earlystop best val MSE", round(best_val, 5), flush=True)
    return gen


def make_variant(name, seed):
    """Return a trained-model factory: f(Xtr, ytr) -> model."""
    torch.manual_seed(seed)
    if name == "PatchGAN-noPE":
        gen = base.PatchGen()
        with torch.no_grad():
            gen.pos.zero_()
        gen.pos.requires_grad_(False)
        return lambda Xtr, ytr: train_gan_variant(gen, Xtr, ytr, seed)
    if name == "PatchGAN-PE-RevIN":
        gen = PatchGenRevIN()
        return lambda Xtr, ytr: train_gan_variant(gen, Xtr, ytr, seed)
    if name == "PatchGAN-PE-condD":
        gen = base.PatchGen()
        return lambda Xtr, ytr: train_gan_variant(gen, Xtr, ytr, seed, cond=True)
    if name == "PatchGAN-PE-lambda0.1":
        gen = base.PatchGen()
        return lambda Xtr, ytr: train_gan_variant(gen, Xtr, ytr, seed, lam=0.1)
    if name == "PatchGAN-PE-lambda10":
        gen = base.PatchGen()
        return lambda Xtr, ytr: train_gan_variant(gen, Xtr, ytr, seed, lam=10.0)
    if name == "PatchGAN-PE-earlystop":
        gen = base.PatchGen()
        return lambda Xtr, ytr: train_gan_variant(gen, Xtr, ytr, seed,
                                                  early_stop=True)
    if name == "PatchGAN-faithful":
        gen = PatchGenFaithful()
        return lambda Xtr, ytr: train_gan_variant(gen, Xtr, ytr, seed)
    if name == "PatchMSE-lr1e-3":
        gen = base.PatchGen()
        return lambda Xtr, ytr: base.train_reg(gen, Xtr, ytr, seed, lr=1e-3)
    raise ValueError(name)


VARIANTS = ["PatchGAN-noPE", "PatchGAN-PE-RevIN", "PatchGAN-PE-condD",
            "PatchGAN-PE-lambda0.1", "PatchGAN-PE-lambda10",
            "PatchGAN-PE-earlystop", "PatchMSE-lr1e-3", "PatchGAN-faithful"]

if __name__ == "__main__":
    df = base.load("AAPL")
    X, y, last, actual = base.make_samples(df)
    Xs, ys, sy, split = base.split_scale(X, y)
    Xtr, Xte, ytr = Xs[:split], Xs[split:], ys[:split]
    wanted = os.environ.get("VARIANTS", ",".join(VARIANTS)).split(",")
    rows, preds = [], {}
    for name in wanted:
        for seed in SEEDS:
            model = make_variant(name, seed)(Xtr, ytr)
            pr = sy.inverse_transform(
                base.predict(model, Xte).reshape(-1, 1)).flatten()
            m = base.metrics(actual[split:], last[split:], pr)
            rows.append(dict(ticker="AAPL", model=name, seed=seed,
                             n_test=len(Xte), mae_price=m["mae_price"],
                             rmse_price=m["rmse_price"],
                             mae_ret=m["mae_ret"], da=m["da"]))
            preds[f"{name}_{seed}_pred_ret"] = pr
            print(name, seed, "MAE", round(m["mae_price"], 4),
                  "DA", round(m["da"], 2), flush=True)
    suffix = os.environ.get("OUT_SUFFIX", "")
    pd.DataFrame(rows).to_csv(
        os.path.join(RESULTS, f"results_ablations_aapl{suffix}.csv"),
        index=False)
    pd.DataFrame({"actual_close": actual[split:], "last_close": last[split:],
                  "actual_ret": np.log(actual[split:] / last[split:]),
                  **preds}).to_csv(
        os.path.join(PREDICTIONS, f"predictions_ablations_aapl{suffix}.csv"),
        index=False)
    print("ABLATIONS_OK")


class PatchGenFaithful(nn.Module):
    """Faithful PatchTST-style generator: channel-independent patching
    (shared weights across the 5 channels), learned positional
    embedding, and RevIN per channel window with denormalisation of
    the forecast using the Close channel window mean/std (in
    standardised-return space)."""
    def __init__(s, patch=10, stride=5, d=128, heads=4, layers=2):
        super().__init__(); s.patch, s.stride = patch, stride
        s.proj = nn.Linear(patch, d)
        s.pos = nn.Parameter(torch.zeros(1, (60 - patch) // stride + 1, d))
        nn.init.normal_(s.pos, std=0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=256, dropout=0.1,
            batch_first=True), num_layers=layers)
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
    def forward(s, x):  # x: (B, 60, 5)
        xc = x.transpose(1, 2)                      # (B, 5, 60)
        mu = xc.mean(dim=2, keepdim=True)
        sd = xc.std(dim=2, keepdim=True) + 1e-5
        xn = (xc - mu) / sd
        p = xn.unfold(2, s.patch, s.stride)         # (B, 5, 11, 10)
        B, C, N, P = p.shape
        h = s.proj(p.reshape(B * C, N, P)) + s.pos
        h = s.enc(h).mean(dim=1).reshape(B, C, -1).mean(dim=1)
        out = s.head(h)                             # (B, 1)
        return out * sd[:, 3, :] + mu[:, 3, :]
