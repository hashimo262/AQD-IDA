#!/usr/bin/env python3
"""Matched SHQG 4% ensemble size x inflation study, with verified reuse."""
import argparse, hashlib, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
import run_matched_4pct as m
import run_shqg as r

KS=(20,50,100)
ALPHAS=(1.005,1.01,1.015,1.02)
def build_plan():
    plan=[]
    for k in KS:
        for alpha in ALPHAS:
            for method in m.METHODS:
                a=SimpleNamespace(mode='global',coverage='4',methods=method,profile='full',seed_start=0,seeds=5,cycles=3650,spinup=1460,ne=k,inflation_table=None,inflation=alpha,alphas='all',mc_samples=32,plan=False)
                for c in r.make_plan(a):
                    c.update(profile='matched4',budget=128,binary_scale=2.2053)
                    plan.append(c)
    assert len(plan)==300 and len({m.key(c) for c in plan})==300
    return plan

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--threads',type=int,default=1)
    p.add_argument('--plan',action='store_true');p.add_argument('--collect-only',action='store_true')
    p.add_argument('--experiment',choices=['ensemble','inflation']);a=p.parse_args()
    if min(a.workers,a.threads)<1:p.error('workers and threads must be positive')
    plan=build_plan()
    matched={20:1.020,50:1.010,100:1.005}
    requested={m.key(c) for c in plan if a.experiment!='ensemble' or c['inflation']==matched[c['nmember']]}
    # Same layout as old archive, isolated from other runs in this new package.
    root=r.ROOT/'results_4pct_matched'/'seed_0_n5'
    report=r.ROOT/'results_ensemble_inflation'
    report.mkdir(exist_ok=True)
    root.mkdir(parents=True,exist_ok=True)
    lock=root/'RUNNING.lock'
    if a.plan:
        good,pending=m.gather(plan,root)
        pending=[c for c in pending if m.key(c) in requested]
        print('selected=',len(requested))
        print(f'VERIFIED {len(good)}/{len(plan)}; pending {len(pending)}')
        r.csvwrite(report/'PLAN.csv',plan)
        return
    with lock.open('x',encoding='utf8') as f:f.write(str(os.getpid()))
    try:
        good,pending=m.gather(plan,root)
        pending=[c for c in pending if m.key(c) in requested]
        print('selected=',len(requested))
        print(f'VERIFIED {len(good)}/{len(plan)}; pending {len(pending)}',flush=True)
        r.csvwrite(report/'PLAN.csv',plan)
        def summarize():r.summarize(report,plan,list(good.values()))
        summarize()
        if a.collect_only:
            return
        if pending:
            env=os.environ.copy()
            env.update({k:str(a.threads) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']})
            env.update(JAX_PLATFORMS='cpu',DASK_SCHEDULER='synchronous',PYTHONPATH=os.pathsep.join([str(r.ROOT),str(r.SRC),env.get('PYTHONPATH','')]))
            subprocess.run([sys.executable,'-c','import numpy,scipy,pandas,jax,pyshtools,xarray,zarr,numcodecs; assert zarr.__version__.split(".")[0]=="2"; from dajax.models.shqg import SHQG'],cwd=r.ROOT,env=env,check=True)
            fail=[]
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                jobs={pool.submit(r.worker,c,m.folder(root,c),env):c for c in pending}
                for f in as_completed(jobs):
                    c=jobs[f]
                    try:
                        result=f.result();good[m.key(c)]=result
                        print(f'DONE {len(good)}/{len(plan)} K={c["nmember"]} alpha={c["inflation"]} {c["method"]} seed={c["seed"]} RMSE={result["analysis_rmse"]:.6g}',flush=True)
                    except Exception as e:
                        fail.append(dict(case=c,error=str(e)));print('FAILED',m.key(c),e,flush=True)
                    summarize();r.atomic_json(report/'FAILURES.json',fail)
        summarize()
        if not requested.issubset(good):raise SystemExit('Incomplete. Inspect FAILURES.json and run.log; completed cases retained.')
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':main()
