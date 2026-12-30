"""Read complete experiments from a single source for CSV and PDF export."""
from pathlib import Path
import numpy as np
import pandas as pd
from .plot_results import complete, plot

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'results_snapshots'
L=ROOT/'experiments/lorenz96'
S=ROOT/'experiments/shqg'
# Reference summary, generated summary, required number of complete groups.
FILES={
    'l96-main':('lorenz96/INDEPENDENT_SUMMARY.csv',L/'results_final_alpha/full/INDEPENDENT_SUMMARY.csv',72),
    'l96-dependent':('lorenz96/DEPENDENT_SUMMARY.csv',L/'results_final_alpha/full/DEPENDENT_SUMMARY.csv',40),
    'l96-inflation':('lorenz96/inflation_SUMMARY.csv',L/'results_inflation_final/full/SUMMARY.csv',84),
    'shqg-main':('shqg/results_shqg_final_alpha101/MAIN_SUMMARY.csv',S/'results_shqg_final_alpha101/MAIN_SUMMARY.csv',40),
}
for name,n in [('budget',20),('noise',15)]:
    FILES['shqg-'+name]=('shqg/results_budget_noise_alpha101/SUMMARY.csv',S/'results_budget_noise_alpha101/SUMMARY.csv',n)
for name,n in [('ensemble',15),('inflation',60)]:
    FILES['shqg-'+name]=('shqg/archived_ensemble_inflation/SUMMARY.csv',S/'results_ensemble_inflation/SUMMARY.csv',n)


def load(name,source):
    ref,fresh,expected=FILES[name]
    path=ARCHIVE/ref if source=='archive' else fresh
    d=complete(pd.read_csv(path),10 if name.startswith('l96') else 5)
    if name=='l96-dependent':
        d=d[d.method!='none']
    elif name=='l96-inflation':
        d=d[d.inflation_kind=='mult']
    elif name=='shqg-main':
        if source=='archive':
            d['mode']='global'
            ref=pd.read_csv(ARCHIVE/'shqg/LOCAL_ROUNDED.csv')
            d=pd.concat([d,ref.dropna(subset=['analysis_rmse_mean'])],ignore_index=True)
        missing=(d['mode']=='local')&(d.method=='point_only')&(d.coverage==1)
        if len(d)==39 and not missing.any():
            print('Omitting unavailable localized numerical-only result at 1% coverage.')
            expected=39
    elif name in ('shqg-budget','shqg-noise'):
        d=d[d.factor==name.split('-')[1]].copy()
        if name=='shqg-noise':
            d['logistic_scale']=d.x
            d['x']=d.x*np.pi/np.sqrt(3)
    elif name=='shqg-ensemble':
        d=d[d.inflation.eq(d.nmember.map({20:1.020,50:1.010,100:1.005}))]
    if len(d)!=expected:
        raise ValueError(f'{len(d)} of {expected} groups complete')
    if name.startswith('shqg'):
        d=d.copy()
        d['spread_to_rmse_ratio_of_means']=d.analysis_spread_mean/d.analysis_rmse_mean
    return d


def export(names,source,action):
    dest=ROOT/(action+'_generated')/source
    dest.mkdir(parents=True,exist_ok=True)
    count=0
    for name in names:
        try:
            d=load(name,source)
        except (FileNotFoundError,ValueError) as exc:
            if source=='archive' or len(names)==1:
                raise SystemExit(f'{name}: {exc}')
            print('Skipped',name,exc)
            continue
        if action=='tables':
            out=dest/(name+'.csv')
            if name in ('shqg-budget','shqg-noise'):
                d=d.rename(columns={'x':'budget' if name=='shqg-budget' else 'binary_noise_sd'})
            d.to_csv(out,index=False)
        else:
            out=dest/(name+'.pdf')
            plot(name,d,out)
        print(out)
        count+=1
    if not count:
        raise SystemExit('No complete experiments. Run or collect the selected experiments first.')
