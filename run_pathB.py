#!/usr/bin/env python3
"""Path B fair early stopping. Identical protocol all models.
Original 80% train portion; validation = last 10% of that training
portion (samples); test = original 20%, untouched.
Scaler: existing split_scale (fit on full 80% train portion, as in
existing early-stop ablation code) - documented, identical all models.
Val MSE standardised-return space, patience 5, restore best, max30,
lambda1, lr1e-4, batch32, unconditional scalar Disc (existing)."""
import copy, json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/workspace/proactivity/stockwise-berti-round2-2026-12-31/github_publish"))
import numpy as np, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
torch.set_num_threads(1)
import run_daily_experiments as base
import run_ablations as abl

OUT = os.path.dirname(os.path.abspath(__file__))

def eval_mse(gen, X, y):
    gen.eval()
    with torch.no_grad():
        p = gen(torch.tensor(X, dtype=torch.float32))
        return float(nn.MSELoss()(p, torch.tensor(y, dtype=torch.float32)))

def run(model, seed):
    df = base.load("AAPL")
    X, y, last, actual = base.make_samples(df)
    Xs, ys, sy, split = base.split_scale(X, y)
    Xtrain_all, ytrain_all = Xs[:split], ys[:split]
    n_val = int(0.10 * len(Xtrain_all))
    Xtr, ytr = Xtrain_all[:-n_val], ytrain_all[:-n_val]
    Xval, yval = Xtrain_all[-n_val:], ytrain_all[-n_val:]
    Xte = Xs[split:]
    torch.manual_seed(seed); np.random.seed(seed)
    if model == "TCN-GAN": gen = base.TCNGen()
    elif model == "faithful": gen = abl.PatchGenFaithful()
    elif model == "inspired": gen = base.PatchGen()
    else: raise ValueError(model)
    # match existing train_gan: seed reset before disc/optimisers
    torch.manual_seed(seed); np.random.seed(seed)
    disc = base.Disc()
    go = optim.Adam(gen.parameters(), lr=1e-4); do = optim.Adam(disc.parameters(), lr=1e-4)
    bce, mse = nn.BCELoss(), nn.MSELoss()
    loader = DataLoader(base.DS(Xtr, ytr), batch_size=32, shuffle=True)
    best_val, best_epoch, best_state, bad = float("inf"), None, None, 0
    log = []
    t0 = time.time()
    for epoch in range(1, 31):
        gen.train()
        for xb, yb in loader:
            real, fake = torch.ones(len(xb),1), torch.zeros(len(xb),1)
            with torch.no_grad(): fp = gen(xb)
            dloss = bce(disc(yb), real) + bce(disc(fp), fake)
            do.zero_grad(); dloss.backward(); do.step()
            preds = gen(xb)
            gloss = bce(disc(preds), real) + 1.0*mse(preds, yb)
            go.zero_grad(); gloss.backward(); go.step()
        tr = eval_mse(gen, Xtr, ytr); va = eval_mse(gen, Xval, yval)
        log.append(dict(epoch=epoch, train_mse_std=tr, val_mse_std=va))
        if va < best_val:
            best_val, best_epoch, best_state, bad = va, epoch, copy.deepcopy(gen.state_dict()), 0
        else:
            bad += 1
            if bad >= 5: break
    stopped_epoch = log[-1]["epoch"]
    gen.load_state_dict(best_state)
    pr = sy.inverse_transform(base.predict(gen, Xte).reshape(-1,1)).flatten()
    m = base.metrics(actual[split:], last[split:], pr)
    qs = np.quantile(pr, [0, .1, .25, .5, .75, .9, 1])
    dates = [str(d.date()) for d in df.index]
    # sample i target date = df.index[61+i]
    res = dict(model=model, seed=seed, n_train_all=int(split), n_subtrain=int(len(Xtr)),
               n_val=int(n_val), n_test=int(len(Xte)),
               subtrain_target=[dates[61], dates[61+len(Xtr)-1]],
               val_target=[dates[61+len(Xtr)], dates[61+split-1]],
               test_target=[dates[61+split], dates[61+len(X)-1]],
               best_epoch=best_epoch, stopped_epoch=stopped_epoch,
               best_val_mse_std=best_val, epoch_log=log,
               mae_price=m["mae_price"], rmse_price=m["rmse_price"],
               mae_ret=m["mae_ret"], da=m["da"],
               pred_mean=float(pr.mean()), pred_sd=float(pr.std(ddof=1)),
               pred_quantiles=dict(zip(["min","q10","q25","median","q75","q90","max"], map(float,qs))),
               frac_pos=float((pr>0).mean()), runtime_s=time.time()-t0,
               pred_ret=pr.tolist(), actual_ret=np.log(actual[split:]/last[split:]).tolist(),
               test_dates=dates[61+split:61+len(X)])
    path = os.path.join(OUT, "jobs", f"{model}__{seed}.json")
    json.dump(res, open(path,"w"))
    print(model, seed, "best", best_epoch, "stop", stopped_epoch,
          "MAE", round(m["mae_price"],4), "DA", round(m["da"],2),
          round(res["runtime_s"]), "s", flush=True)

if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
