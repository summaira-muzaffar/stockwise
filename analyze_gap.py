#!/usr/bin/env python3
import json,os,glob
import numpy as np,pandas as pd
from scipy import stats
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(os.path.dirname(HERE))
def dm(d,lag=5):
    d=np.asarray(d,float); n=len(d); mu=d.mean(); dc=d-mu
    var=(dc@dc)/n
    for k in range(1,lag+1):
        w=1-k/(lag+1); var+=2*w*(dc[k:]@dc[:-k])/n
    se=np.sqrt(max(var,0)/n); t=mu/se if se>0 else np.nan
    hln=np.sqrt((n+1-2*1+1*(1-1)/n)/n)  # h=1 HLN factor sqrt((n-1)/n)? standard: sqrt((n+1-2h+h(h-1)/n)/n)
    t_hln=t*hln; p=2*stats.t.sf(abs(t_hln),df=n-1)
    return dict(diff=float(mu),dm=float(t_hln),p=float(p),n=n,ci95=[float(mu-1.96*se),float(mu+1.96*se)])
def bh(ps):
    ps=np.asarray(ps); n=len(ps); o=np.argsort(ps); q=np.empty(n); prev=1
    for i,idx in enumerate(o[::-1]):
        rank=n-i; prev=min(prev,ps[idx]*n/rank); q[idx]=prev
    return q.tolist()
def wilson(k,n):
    z=1.959964; p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den; return [float(c-h),float(c+h)]

pred=pd.read_csv(os.path.join(ROOT,"hidden_work/pathB/pathB_predictions.csv"))
actual=pred.actual_ret.values; n=len(actual); k=int((actual>0).sum())
out={}
out["always_up"]=dict(n=n,positive=k,frac=k/n,pct=100*k/n,wilson95=wilson(k,n),
  zero=int((actual==0).sum()),negative=int((actual<0).sum()))
# DA per model/seed + binomial vs always-up rate and vs 0.5
out["da"]={}
for model in ["TCN-GAN","faithful","inspired"]:
    rows=[]
    for s in [42,1,7,3,99]:
        pr=pred[f"{model}_{s}"].values; hits=int((np.sign(pr)==np.sign(actual)).sum())
        rows.append(dict(seed=s,hits=hits,da_pct=100*hits/n,wilson95=wilson(hits,n),
          binom_p_vs_alwaysup=float(stats.binomtest(hits,n,k/n).pvalue),
          binom_p_vs_half=float(stats.binomtest(hits,n,0.5).pvalue)))
    out["da"][model]=rows
# per-seed DM
out["per_seed_dm"]={}
for name,a,b in [("TCN vs persistence","TCN-GAN",None),("faithful vs persistence","faithful",None),
                 ("faithful vs TCN","faithful","TCN-GAN"),("inspired vs persistence","inspired",None)]:
    rows=[]
    for s in [42,1,7,3,99]:
        ea=np.abs(actual-pred[f"{a}_{s}"].values)
        eb=np.abs(actual) if b is None else np.abs(actual-pred[f"{b}_{s}"].values)
        r=dm(ea-eb); r["seed"]=s; rows.append(r)
    qs=bh([r["p"] for r in rows])
    for r,q in zip(rows,qs): r["q_bh_within5"]=q
    out["per_seed_dm"][name]=rows
# seed variance from stored results
old=pd.read_csv(os.path.join(ROOT,"github_publish_backup_prePE/results/results_daily_all.csv"))
new=pd.read_csv(os.path.join(ROOT,"github_publish/results/results_daily_all.csv"))
pb=pd.read_csv(os.path.join(ROOT,"hidden_work/pathB/pathB_results.csv"))
def sel(df,model,seeds=None):
    d=df[(df.ticker=="AAPL")&(df.model==model)] if "ticker" in df else df[df.model==model]
    if seeds: d=d[d.seed.isin(seeds)]
    return d.sort_values("seed")
out["seed_variance"]=[]
for label,df,model,ds,proto in [
 ("TCN-GAN old",old,"TCN-GAN","mislabelled","fixed30"),
 ("TCN-GAN new 3seed",new,"TCN-GAN","corrected","fixed30"),
 ("TCN-GAN new 5seed",new,"TCN-GAN","corrected","fixed30"),
 ("faithful fixed 3seed",None,"faithful","corrected","fixed30"),
 ("TCN-GAN PathB",pb,"TCN-GAN","corrected","earlystop"),
 ("faithful PathB",pb,"faithful","corrected","earlystop"),
 ("inspired PathB",pb,"inspired","corrected","earlystop")]:
    if df is None:
        abl=pd.read_csv(os.path.join(ROOT,"github_publish/results/results_ablations_aapl.csv"))
        d=abl[abl.model=="PatchGAN-faithful"].sort_values("seed")
    elif "3seed" in label: d=sel(df,model,[42,1,7])
    else: d=sel(df,model)
    mae=d.mae_price.values
    out["seed_variance"].append(dict(label=label,dataset=ds,protocol=proto,
      seeds=[int(x) for x in d.seed],per_seed_mae=[float(x) for x in mae],
      mean=float(mae.mean()),sd_sample=float(mae.std(ddof=1)) if len(mae)>1 else None))
# new jobs
jobs={}
for f in glob.glob(os.path.join(HERE,"jobs/*.json")):
    j=json.load(open(f)); jobs[(j["model"],j["ticker"],j["seed"])]=j
out["new_jobs"]={f"{m}|{t}|{s}":{kk:j.get(kk) for kk in
  ["mae_price","rmse_price","mae_ret","da","best_epoch","stopped_epoch","best_iteration",
   "pred_mean","pred_sd","pred_quantiles","frac_pos","n_test"]} for (m,t,s),j in sorted(jobs.items())}
# summaries AAPL new models
out["aapl_new_summary"]={}
for model in ["ridge","xgboost","LSTM","TCN-MSE","faithful-MSE"]:
    js=[j for (m,t,s),j in jobs.items() if m==model and t=="AAPL"]
    if js:
        js=sorted(js,key=lambda x:x["seed"])
        out["aapl_new_summary"][model]=dict(seeds=[j["seed"] for j in js],
          mae=[j["mae_price"] for j in js],mean_mae=float(np.mean([j["mae_price"] for j in js])),
          sd_mae=float(np.std([j["mae_price"] for j in js],ddof=1)) if len(js)>1 else None,
          da=[j["da"] for j in js],mean_da=float(np.mean([j["da"] for j in js])),
          best_epochs=[j.get("best_epoch") for j in js],
          best_iterations=[j.get("best_iteration") for j in js])
# DM: TCN PathB vs baselines (per seed where baseline seeded; ridge deterministic)
out["dm_tcn_vs_baselines"]={}
for base_model in ["ridge","xgboost","LSTM"]:
    rows=[]
    for s in [42,1,7,3,99]:
        bj=jobs.get((base_model,"AAPL",s)) or jobs.get((base_model,"AAPL",42))
        if not bj: continue
        ea=np.abs(actual-pred[f"TCN-GAN_{s}"].values); eb=np.abs(actual-np.array(bj["pred_ret"]))
        r=dm(ea-eb); r["seed"]=s; rows.append(r)
    if rows:
        for r,q in zip(rows,bh([r["p"] for r in rows])): r["q_bh_within5"]=q
        out["dm_tcn_vs_baselines"][base_model]=rows
# MSE-only DM vs GAN counterpart and persistence, per seed
out["dm_mse"]={}
for mse_model,gan in [("TCN-MSE","TCN-GAN"),("faithful-MSE","faithful")]:
    for comp in ["persistence",gan]:
        rows=[]
        for s in [42,1,7,3,99]:
            j=jobs.get((mse_model,"AAPL",s))
            if not j: continue
            ea=np.abs(actual-np.array(j["pred_ret"]))
            eb=np.abs(actual) if comp=="persistence" else np.abs(actual-pred[f"{gan}_{s}"].values)
            r=dm(ea-eb); r["seed"]=s; rows.append(r)
        if rows:
            for r,q in zip(rows,bh([r["p"] for r in rows])): r["q_bh_within5"]=q
            out["dm_mse"][f"{mse_model} vs {comp}"]=rows
# 25-stock faithful/TCN early seed42
tickers=["AAPL","MSFT","GOOGL","AMZN","META","NVDA","JPM","BAC","V","MA","UNH","JNJ","PG","HD","XOM","CVX","WMT","DIS","NFLX","CRM","ADBE","PEP","KO","MRK","COST"]
out["stocks25"]={"per_stock":[],"complete":False}
rows=[]
for t in tickers:
    f=jobs.get(("faithful",t,42)); tc=jobs.get(("TCN-GAN",t,42))
    if f and tc:
        rows.append(dict(ticker=t,n_test=f["n_test"],faithful_ret_mae=f["mae_ret"],tcn_ret_mae=tc["mae_ret"],
          persistence_ret_mae=float(np.mean(np.abs(f["actual_ret"]))),
          faithful_da=f["da"],tcn_da=tc["da"],
          always_up_pct=float(100*np.mean(np.array(f["actual_ret"])>0))))
out["stocks25"]["per_stock"]=rows
if len(rows)==25:
    out["stocks25"]["complete"]=True
    for m in ["faithful_ret_mae","tcn_ret_mae","persistence_ret_mae"]:
        out["stocks25"][f"mean_{m}"]=float(np.mean([r[m] for r in rows]))
    out["stocks25"]["faithful_beats_persistence"]=int(sum(r["faithful_ret_mae"]<r["persistence_ret_mae"] for r in rows))
    out["stocks25"]["faithful_beats_tcn"]=int(sum(r["faithful_ret_mae"]<r["tcn_ret_mae"] for r in rows))
    # per-date averaged DM: align by date intersection
    def per_date(model):
        series={}
        for t in tickers:
            j=jobs[(model,t,42)]
            series[t]=pd.Series(np.abs(np.array(j["actual_ret"])-np.array(j["pred_ret"])),index=j["test_dates"])
        return pd.DataFrame(series).mean(axis=1)
    def per_date_pers():
        series={}
        for t in tickers:
            j=jobs[("faithful",t,42)]
            series[t]=pd.Series(np.abs(np.array(j["actual_ret"])),index=j["test_dates"])
        return pd.DataFrame(series).mean(axis=1)
    ef,et,ep=per_date("faithful"),per_date("TCN-GAN"),per_date_pers()
    idx=ef.index.intersection(et.index).intersection(ep.index)
    out["stocks25"]["dm_per_date"]=dict(n_dates=len(idx),
      faithful_vs_persistence=dm((ef.loc[idx]-ep.loc[idx]).values),
      faithful_vs_tcn=dm((ef.loc[idx]-et.loc[idx]).values),
      tcn_vs_persistence=dm((et.loc[idx]-ep.loc[idx]).values))
json.dump(out,open(os.path.join(HERE,"analysis.json"),"w"),indent=2)
print(json.dumps({k:out[k] for k in ["always_up","seed_variance","aapl_new_summary"]},indent=2))
print("per-seed DM")
for k,v in out["per_seed_dm"].items(): print(k,[(r["seed"],round(r["dm"],2),round(r["p"],4)) for r in v])
print("DA faithful",out["da"]["faithful"])
print("stocks25 complete",out["stocks25"]["complete"],len(rows))
