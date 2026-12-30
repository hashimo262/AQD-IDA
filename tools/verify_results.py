"""Validate archived means against seed records, including the balanced budget reruns."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / 'results_snapshots'
L, S = BASE/'lorenz96', BASE/'shqg'
def verify(folder, prefix, keys, count, sh=False):
    data = pd.read_csv(folder/(prefix+'PER_SEED.csv'))
    summary = pd.read_csv(folder/(prefix+'SUMMARY.csv'))
    keys = keys.split()
    assert len(data)==count and not data.duplicated(keys+['seed']).any()
    assert set(data.seed)==set(range(5) if sh else range(100,110))
    if sh:
        assert data.cycles_completed.eq(3650).all()
    else:
        assert data.loc[data.stable.eq(1),'ncycles_completed'].eq(14600).all()
    metric = 'analysis_rmse' if sh else 'rmse'
    groups = data[data.stable.eq(1)].groupby(keys)[metric].agg(['mean','size']).reset_index()
    valid = summary[summary.completed.eq(5) if sh else summary.eligible.eq(1)]
    merged = valid.merge(groups,on=keys,validate='one_to_one')
    assert len(merged)==len(valid) and merged['size'].eq(5 if sh else 10).all()
    np.testing.assert_allclose(merged[metric+'_mean'],merged['mean'],rtol=1e-10)
    print('PASS',folder.name,prefix,len(data),'rows,',len(merged),'complete mean RMSEs')
    return data

if __name__=='__main__':
    main = verify(L,'INDEPENDENT_','localization coverage method',720)
    assert set(zip(main.localization,main.ensemble_size,main.inflation))=={('global',50,1.02),('local',20,1.015)}
    dep = verify(L,'DEPENDENT_','coverage rho method',480)
    assert len(dep[(dep.rho>0)&(dep.method!='none')])==300
    verify(L,'inflation_','localization method inflation_kind inflation',840)
    verify(S/'results_shqg_final_alpha101','MAIN_','coverage method',100,True)
    verify(S/'archived_ensemble_inflation','','nmember inflation method',300,True)
    path = S/'results_budget_noise_alpha101'
    d = pd.read_csv(path/'PER_SEED.csv')
    assert len(d)==125 and d.cycles_completed.eq(3650).all() and d.stable.eq(1).all()
    assert not d.duplicated(['budget','method','binary_scale','seed']).any()
    balanced = d.budget.isin([32,64]) & d.method.isin(['fixed_threshold','fixedsite_d'])
    assert balanced.sum()==20 and balanced.equals(d.profile.eq('balanced_v1'))
    summary = pd.read_csv(path/'SUMMARY.csv')
    assert len(summary)==35 and summary.completed.eq(5).all()
    for row in summary.itertuples():
        group=d[d.method==row.method]
        if row.method!='point_only':
            b,scale=(row.x,2.2053) if row.factor=='budget' else (128,row.x)
            group=group[(group.budget==b)&(group.binary_scale==scale)]
        assert len(group)==5 and set(group.seed)==set(range(5))
        np.testing.assert_allclose(group.analysis_rmse.mean(), row.analysis_rmse_mean,rtol=1e-10)
    print('PASS 35 budget/noise means including 20 balanced runs')
