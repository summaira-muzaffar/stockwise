#!/usr/bin/env python3
"""Items 4-6 runs. Path B protocol identical: subtrain=first90% of 80% train
portion, val=last10% of train portion, test=20% untouched. Scaler existing
split_scale fit full train portion. Early stop val MSE std space patience5
restore best max30. No tuning."""
import copy,json,os,sys,time
sys.path.insert(0,os.path.expanduser("~/workspace/proactivity/stockwise-berti-round2-2026-12-31/github_publish"))
import numpy as np, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
torch.set_num_threads(1)
import run_daily_experiments as base
import run_ablations as abl
OUT=os.path.dirname(os.path.abspath(__file__))

def eval_mse(m,X,y):
    m.eval()
    with torch.no_grad(): return float(nn.MSELoss()(m(torch.tensor(X,dtype=torch.float32)),torch.tensor(y,dtype=torch.float32)))

def run(model,ticker,seed):
    df=base.load(ticker); X,y,last,actual=base.make_samples(df)
    Xs,ys,sy,split=base.split_scale(X,y)
    Xa,ya=Xs[:split],ys[:split]; nval=int(0.10*len(Xa))
    Xtr,ytr=Xa[:-nval],ya[:-nval]; Xval,yval=Xa[-nval:],ya[-nval:]; Xte=Xs[split:]
    dates=[str(d.date()) for d in df.index]; log=[]; best_epoch=None; stopped=None; extra={}
    t0=time.time()
    if model in ("ridge","xgboost"):
        if model=="ridge":
            from sklearn.linear_model import Ridge
            m=Ridge(alpha=1.0).fit(Xtr.reshape(len(Xtr),-1),ytr.flatten())
            pred_scaled=m.predict(Xte.reshape(len(Xte),-1))
        else:
            from xgboost import XGBRegressor
            m=XGBRegressor(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.9,
                colsample_bytree=0.5,n_jobs=1,random_state=seed,early_stopping_rounds=20)
            m.fit(Xtr.reshape(len(Xtr),-1),ytr.flatten(),
                  eval_set=[(Xval.reshape(len(Xval),-1),yval.flatten())],verbose=False)
            pred_scaled=m.predict(Xte.reshape(len(Xte),-1))
            extra=dict(best_iteration=int(m.best_iteration),best_score=float(m.best_score))
    else:
        torch.manual_seed(seed); np.random.seed(seed)
        gen={"TCN-GAN":base.TCNGen,"faithful":abl.PatchGenFaithful,
             "TCN-MSE":base.TCNGen,"faithful-MSE":abl.PatchGenFaithful,
             "LSTM":base.LSTMReg}[model]()
        gan=model in ("TCN-GAN","faithful")
        lr=1e-3 if model=="LSTM" else 1e-4  # existing LSTM lr; GAN/MSE lr matched
        torch.manual_seed(seed); np.random.seed(seed)
        disc=base.Disc() if gan else None
        go=optim.Adam(gen.parameters(),lr=lr)
        do=optim.Adam(disc.parameters(),lr=1e-4) if gan else None
        bce,mse=nn.BCELoss(),nn.MSELoss()
        loader=DataLoader(base.DS(Xtr,ytr),batch_size=32,shuffle=True)
        best,bad=float("inf"),0; state=None
        for epoch in range(1,31):
            gen.train()
            for xb,yb in loader:
                if gan:
                    real,fake=torch.ones(len(xb),1),torch.zeros(len(xb),1)
                    with torch.no_grad(): fp=gen(xb)
                    dloss=bce(disc(yb),real)+bce(disc(fp),fake)
                    do.zero_grad(); dloss.backward(); do.step()
                    preds=gen(xb); gloss=bce(disc(preds),real)+1.0*mse(preds,yb)
                    go.zero_grad(); gloss.backward(); go.step()
                else:
                    go.zero_grad(); loss=mse(gen(xb),yb); loss.backward(); go.step()
            tr,va=eval_mse(gen,Xtr,ytr),eval_mse(gen,Xval,yval)
            log.append(dict(epoch=epoch,train_mse_std=tr,val_mse_std=va))
            if va<best: best,best_epoch,state,bad=va,epoch,copy.deepcopy(gen.state_dict()),0
            else:
                bad+=1
                if bad>=5: break
        stopped=log[-1]["epoch"]; gen.load_state_dict(state)
        pred_scaled=base.predict(gen,Xte); extra=dict(best_val_mse_std=best)
    pr=sy.inverse_transform(np.asarray(pred_scaled).reshape(-1,1)).flatten()
    m=base.metrics(actual[split:],last[split:],pr)
    qs=np.quantile(pr,[0,.1,.25,.5,.75,.9,1])
    res=dict(model=model,ticker=ticker,seed=seed,n_train_all=int(split),n_subtrain=int(len(Xtr)),
      n_val=int(nval),n_test=int(len(Xte)),best_epoch=best_epoch,stopped_epoch=stopped,
      epoch_log=log,mae_price=m["mae_price"],rmse_price=m["rmse_price"],mae_ret=m["mae_ret"],da=m["da"],
      pred_mean=float(pr.mean()),pred_sd=float(pr.std(ddof=1)),
      pred_quantiles=dict(zip(["min","q10","q25","median","q75","q90","max"],map(float,qs))),
      frac_pos=float((pr>0).mean()),runtime_s=time.time()-t0,pred_ret=pr.tolist(),
      actual_ret=np.log(actual[split:]/last[split:]).tolist(),
      test_dates=dates[61+split:61+len(X)],**extra)
    json.dump(res,open(os.path.join(OUT,"jobs",f"{model}__{ticker}__{seed}.json"),"w"))
    print(model,ticker,seed,"best",best_epoch,"MAE",round(m["mae_price"],4),
          "retMAE",round(m["mae_ret"],6),"DA",round(m["da"],2),round(res["runtime_s"]),"s",flush=True)

if __name__=="__main__": run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
