import json, numpy as np, pandas as pd
from scipy import stats
root="/home/hatch/workspace/proactivity/stockwise-berti-round2-2026-12-31"
old=pd.read_csv(f"{root}/github_publish_backup_prePE/predictions/predictions_daily_aapl.csv")
new=pd.read_csv(f"{root}/github_publish/predictions/predictions_daily_aapl.csv")
aapl=pd.read_csv(f"{root}/github_publish/data/AAPL.csv",index_col=0,parse_dates=True)
def dist(r):
    r=np.asarray(r,float)
    return dict(n=len(r),mean=float(r.mean()),sd=float(r.std(ddof=1)),skew=float(stats.skew(r)),
                kurtosis_excess=float(stats.kurtosis(r)),min=float(r.min()),max=float(r.max()),
                mae_ret_persistence=float(np.abs(r).mean()))
old_ret=np.log(old.actual/old.last_close); new_ret=new.actual_ret
out={}
out['old_test_ret']=dist(old_ret); out['new_test_ret']=dist(new_ret)
# overlap check: old actual[1:] vs new actual[:-1] etc
out['old_actual_first_last']=[float(old.actual.iloc[0]),float(old.actual.iloc[-1])]
out['new_actual_first_last']=[float(new.actual_close.iloc[0]),float(new.actual_close.iloc[-1])]
out['overlap_old1_new0_maxabsdiff_actual']=float(np.max(np.abs(old.actual.values[1:]-new.actual_close.values[:-1])))
out['overlap_old1_new0_maxabsdiff_last']=float(np.max(np.abs(old.last_close.values[1:]-new.last_close.values[:-1])))
out['dropped_first_old'] = dict(actual=float(old.actual.iloc[0]),last=float(old.last_close.iloc[0]),ret=float(old_ret.iloc[0]))
out['added_last_new'] = dict(actual=float(new.actual_close.iloc[-1]),last=float(new.last_close.iloc[-1]),ret=float(new_ret.iloc[-1]),date=str(new.date.iloc[-1]))
out['new_test_dates']=[str(new.date.iloc[0]),str(new.date.iloc[-1])]
# match old first actual to aapl close
for v in [old.actual.iloc[0], old.actual.iloc[-1], new.actual_close.iloc[0]]:
    idx=(aapl.Close-v).abs().idxmin(); out[f'match_{v:.3f}']=str(idx.date())
# persistence price MAE old/new
out['persistence_mae_old']=float(np.abs(old.actual-old.last_close).mean())
out['persistence_mae_new']=float(np.abs(new.actual_close-new.last_close).mean())
# TCN per seed old/new from results
for label,path in [('old',f"{root}/github_publish_backup_prePE/results/results_daily_all.csv"),
                   ('new',f"{root}/github_publish/results/results_daily_all.csv")]:
    r=pd.read_csv(path); t=r[(r.ticker=='AAPL')&(r.model=='TCN-GAN')]
    out[f'tcn_{label}']={str(int(s)):float(m) for s,m in zip(t.seed,t.mae_price)}
# What MAE would old TCN preds get on shifted window? Cannot: preds are for old targets.
# Decomposition bound: test-window-only effect using persistence (deterministic)
out['aapl_rows']=len(aapl); out['aapl_range']=[str(aapl.index[0].date()),str(aapl.index[-1].date())]
out['columns']=list(aapl.columns)
print(json.dumps(out,indent=2))
json.dump(out,open(f"{root}/hidden_work/pathB/sanity.json","w"),indent=2)
