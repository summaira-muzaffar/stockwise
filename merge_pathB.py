import json, os, numpy as np, pandas as pd
from scipy import stats
rng=np.random.default_rng(42)
H=os.path.dirname(os.path.abspath(__file__))
models=["TCN-GAN","faithful","inspired"]; seeds=[42,1,7,3,99]
jobs={}
for m in models:
    for s in seeds:
        jobs[(m,s)]=json.load(open(f"{H}/jobs/{m}__{s}.json"))
rows=[]
for (m,s),j in jobs.items():
    rows.append(dict(model=m,seed=s,best_epoch=j['best_epoch'],stopped_epoch=j['stopped_epoch'],
        best_val_mse=j['best_val_mse_std'],mae_price=j['mae_price'],rmse_price=j['rmse_price'],
        mae_ret=j['mae_ret'],da=j['da'],pred_mean=j['pred_mean'],pred_sd=j['pred_sd'],
        **{f"pred_{k}":v for k,v in j['pred_quantiles'].items()},frac_pos=j['frac_pos']))
df=pd.DataFrame(rows); df.to_csv(f"{H}/pathB_results.csv",index=False)
# epoch logs long
logs=[dict(model=m,seed=s,**e) for (m,s),j in jobs.items() for e in j['epoch_log']]
pd.DataFrame(logs).to_csv(f"{H}/pathB_epoch_logs.csv",index=False)
# predictions wide
pred={"date":jobs[("TCN-GAN",42)]['test_dates'],"actual_ret":jobs[("TCN-GAN",42)]['actual_ret']}
for (m,s),j in jobs.items(): pred[f"{m}_{s}"]=j['pred_ret']
pd.DataFrame(pred).to_csv(f"{H}/pathB_predictions.csv",index=False)

def dm(d,lag=5):
    d=np.asarray(d,float);n=len(d);md=d.mean();e=d-md
    var=(e@e)/n
    for k in range(1,lag+1): var+=2*(1-k/(lag+1))*(e[k:]@e[:-k])/n
    var/=n; stat=md/np.sqrt(var)*np.sqrt((n-1)/n)
    return float(md),float(stat),float(2*(1-stats.t.cdf(abs(stat),df=n-1)))
def boot(d,block=10,reps=2000):
    d=np.asarray(d,float);n=len(d)
    starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
    idx=(starts[:,:,None]+np.arange(block)[None,None,:])%n
    means=d[idx.reshape(reps,-1)[:,:n]].mean(axis=1)
    return [float(np.percentile(means,2.5)),float(np.percentile(means,97.5))]
def bh(p):
    p=np.asarray(p);m=len(p);o=np.argsort(p);q=np.empty(m);prev=1.
    for i in range(m-1,-1,-1):
        prev=min(prev,p[o[i]]*m/(i+1));q[o[i]]=prev
    return q.tolist()
actual=np.array(jobs[("TCN-GAN",42)]['actual_ret'])
err={}
for m in models:
    # per-date average of abs return error across 5 seeds
    err[m]=np.mean([np.abs(actual-np.array(jobs[(m,s)]['pred_ret'])) for s in seeds],axis=0)
err['persistence']=np.abs(actual)
tests=[]
for a,b in [("TCN-GAN","persistence"),("faithful","persistence"),("faithful","TCN-GAN"),("inspired","persistence")]:
    d=err[a]-err[b]; md,st,p=dm(d)
    tests.append(dict(comparison=f"{a} vs {b}",mean_diff_abs_ret_err=md,dm=st,p=p,ci95_blockboot=boot(d),n=len(d)))
qs=bh([t['p'] for t in tests])
for t,q in zip(tests,qs): t['bh_q']=q
summary={}
for m in models:
    sub=df[df.model==m]
    summary[m]={c:dict(mean=float(sub[c].mean()),sd=float(sub[c].std(ddof=1))) for c in
                ['mae_price','rmse_price','mae_ret','da','best_epoch','pred_sd']}
out=dict(protocol=dict(n_train_all=jobs[("TCN-GAN",42)]['n_train_all'],
    n_subtrain=jobs[("TCN-GAN",42)]['n_subtrain'],n_val=jobs[("TCN-GAN",42)]['n_val'],
    n_test=jobs[("TCN-GAN",42)]['n_test'],
    subtrain_target=jobs[("TCN-GAN",42)]['subtrain_target'],
    val_target=jobs[("TCN-GAN",42)]['val_target'],test_target=jobs[("TCN-GAN",42)]['test_target']),
    summary=summary,dm_tests=tests,bh_family="4 Path B DM tests",
    persistence_mae_ret=float(err['persistence'].mean()))
json.dump(out,open(f"{H}/pathB_summary.json","w"),indent=2)
print(df.to_string(index=False)); print(json.dumps(out,indent=2))
