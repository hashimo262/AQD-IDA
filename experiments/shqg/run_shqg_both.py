#!/usr/bin/env python3
"""Unified SHQG main (both localization modes) and nonlocalized budget/noise sensitivity."""
import argparse, csv, json, math, os, shutil, statistics, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
import run_budget_noise_alpha101 as b
import run_matched_4pct as m
import run_shqg as r

ROOT=r.ROOT
REPORT=ROOT/'results_shqg_final_alpha101'
RUNS=b.RUNS
MAIN_RUNS=REPORT/'main_runs'
COVERAGES=(1,4,16,32)
MODES={'global':(50,1.010),'local':(20,1.020)}
T95=2.7764451051977987  # df=4, two-sided pointwise 95% CI

def key(c):
    return (c['coverage'],)+m.key(c)

def folder(c):
    return m.folder(RUNS,c) if c['coverage']==4 else r.folder_for(MAIN_RUNS,c)

def build():
    ablation,panels=b.build_plan()
    main=[]
    # Interleave coverage/method/mode so global and local main runs both progress.
    for cov in COVERAGES:
        for method in m.METHODS:
            for mode,(ne,alpha) in MODES.items():
                a=SimpleNamespace(mode=mode,coverage=str(cov),methods=method,profile='full',
                    seed_start=0,seeds=5,cycles=3650,spinup=1460,ne=ne,
                    inflation_table=None,inflation=alpha,alphas='all',mc_samples=32,plan=False)
                for c in r.make_plan(a):
                    if cov==4:c.update(profile='matched4')
                    main.append(c)
    union={}
    # Alternate the two lists so both experimental groups make progress.
    for i in range(max(len(main),len(ablation))):
        for group in (main,ablation):
            if i>=len(group):continue
            c=group[i];k=key(c)
            if k in union and union[k]!=c:raise RuntimeError('Duplicate key with different config')
            union[k]=c
    assert len(main)==200 and len(ablation)==125 and len(union)==300
    return list(union.values()),main,ablation,panels

def reuse_index(paths,plan):
    """Read only complete matching cases; never copy an unverified or conflicting run."""
    bykey={key(c):c for c in plan}
    imported=0
    for path in paths:
        root=Path(path).expanduser().resolve()
        if not root.is_dir():raise ValueError('Reuse directory not found: '+str(root))
        for f in root.rglob('launcher.json'):
            if any('.incomplete.' in p for p in f.parts):continue
            try:
                old=json.loads(f.read_text(encoding='utf8'))
                k=key(old)
            except (OSError,ValueError,KeyError,TypeError):continue
            c=bykey.get(k)
            if c is None or old!=c:continue
            dest=folder(c)
            if dest.exists():continue
            if r.check(f.parent,c) is None:continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_name(dest.name+'.importing')
            if tmp.exists():raise RuntimeError('Inspect incomplete import: '+str(tmp))
            try:
                # Only copy the files used for validation, plus provenance/logs.
                tmp.mkdir()
                names=['launcher.json','config.json','per_seed.csv',
                       f"trace_{c['method']}_seed{c['seed']}.csv",'command.json','run.log']
                for name in names:
                    src=f.parent/name
                    if src.is_file():shutil.copy2(src,tmp/name)
                if r.check(tmp,c) is None:raise RuntimeError('Import failed verification: '+str(f.parent))
                tmp.rename(dest);imported+=1
            finally:
                if tmp.exists():shutil.rmtree(tmp)
    return imported

def gather(plan):
    good={};pending=[]
    for c in plan:
        f=folder(c)
        if (f/'launcher.json').exists():
            if json.loads((f/'launcher.json').read_text(encoding='utf8'))!=c:
                raise RuntimeError('Conflicting case: '+str(f))
        result=r.check(f,c)
        if result is None:pending.append(c)
        else:good[key(c)]=result
    return good,pending

def main_summary(main,good):
    rows=[]
    for mode,(ne,alpha) in MODES.items():
        for cov in COVERAGES:
            for method in m.METHODS:
                group=[c for c in main if c['coverage']==cov and c['method']==method and c['mode']==mode]
                rr=[good[key(c)] for c in group if key(c) in good]
                n=len(rr);row=dict(mode=mode,coverage=cov,point_count=r.COVERAGES[cov],nmember=ne,
                    inflation=alpha,budget=128,binary_scale=2.2053,method=method,
                    completed=n,expected=5)
                for met in m.METRICS:
                    vals=[x[met] for x in rr]
                    row[met+'_mean']=statistics.mean(vals) if n==5 else ''
                    row[met+'_sd']=statistics.stdev(vals) if n==5 else ''
                if n==5:
                    mean=row['analysis_rmse_mean']
                    half=T95*row['analysis_rmse_sd']/math.sqrt(5)
                    row.update(rmse_ci95_low=max(0.,mean-half),rmse_ci95_high=mean+half,
                               spread_to_rmse_ratio_of_means=row['analysis_spread_mean']/mean if mean>0 else '')
                else:row.update(rmse_ci95_low='',rmse_ci95_high='',spread_to_rmse_ratio_of_means='')
                rows.append(row)
    r.csvwrite(REPORT/'MAIN_SUMMARY.csv',rows)
    r.csvwrite(REPORT/'MAIN_PER_SEED.csv',[good[key(c)] for c in main if key(c) in good])
    return rows

def report(main,ablation,panels,good):
    r.csvwrite(REPORT/'PER_SEED.csv',list(good.values()))
    mr=main_summary(main,good)
    bg={m.key(c):good[key(c)] for c in ablation if key(c) in good}
    br=b.summarize(panels,bg)
    print(f"GLOBAL MAIN {sum(key(c) in good for c in main if c['mode']=='global')}/100 | LOCAL MAIN {sum(key(c) in good for c in main if c['mode']=='local')}/100 | BUDGET/NOISE {len(bg)}/125 | UNIQUE {len(good)}/300",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--plan',action='store_true')
    p.add_argument('--collect-only',action='store_true')
    p.add_argument('--reuse-from',action='append',default=[])
    p.add_argument('--experiment',choices=['main','budget','noise']);a=p.parse_args()
    if min(a.workers,a.threads)<1:p.error('workers and threads must be positive')
    plan,main,ablation,panels=build()
    subset={None:plan,'main':main,
            'budget':[c for c in ablation if c['binary_scale']==b.SCALE],
            'noise':[c for c in ablation if c['budget']==b.BUDGET]}[a.experiment]
    requested={key(c) for c in subset}
    REPORT.mkdir(exist_ok=True);b.REPORT.mkdir(exist_ok=True);RUNS.mkdir(parents=True,exist_ok=True)
    lock=RUNS/'RUNNING.lock'
    try:
        with lock.open('x',encoding='utf8') as f:f.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit('RUNNING.lock exists. Confirm all related Python processes stopped before removing stale lock.')
    try:
        if a.reuse_from:print('Imported verified runs:',reuse_index(a.reuse_from,plan),flush=True)
        good,pending=gather(plan)
        pending=[c for c in pending if key(c) in requested]
        print('selected=',len(requested))
        r.csvwrite(REPORT/'PLAN.csv',[dict(c,group=('main+ablation' if c in main and c in ablation else 'main' if c in main else 'ablation')) for c in plan])
        r.csvwrite(b.REPORT/'PLAN.csv',ablation);r.csvwrite(b.REPORT/'PANEL_MAP.csv',panels)
        print(f'VERIFIED {len(good)}/{len(plan)}; pending {len(pending)}',flush=True)
        if a.plan:return
        report(main,ablation,panels,good)
        if a.plan or a.collect_only:return
        failures=[]
        if pending:
            env=os.environ.copy()
            env.update({k:str(a.threads) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
            env.update(JAX_PLATFORMS='cpu',DASK_SCHEDULER='synchronous',
                       PYTHONPATH=os.pathsep.join([str(ROOT),str(r.SRC),env.get('PYTHONPATH','')]))
            subprocess.run([sys.executable,'-c','import numpy,scipy,pandas,jax,pyshtools,xarray,zarr,numcodecs; assert zarr.__version__.split(".")[0]=="2"; from dajax.models.shqg import SHQG'],cwd=ROOT,env=env,check=True)
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                jobs={pool.submit(r.worker,c,folder(c),env):c for c in pending}
                try:
                    for future in as_completed(jobs):
                        c=jobs[future]
                        try:
                            result=future.result();good[key(c)]=result
                            print(f'DONE {len(good)}/300 mode={c["mode"]} cov={c["coverage"]}% {c["method"]} B={c["budget"]} scale={c["binary_scale"]} seed={c["seed"]} RMSE={result["analysis_rmse"]:.6g}',flush=True)
                        except Exception as e:
                            failures.append(dict(case=c,error=str(e)));print('FAILED',key(c),e,flush=True)
                        r.atomic_json(REPORT/'FAILURES.json',failures)
                        report(main,ablation,panels,good)
                except KeyboardInterrupt:
                    for future in jobs:
                        future.cancel()
                    print('Interrupted: queued jobs cancelled. Waiting for active workers to stop.',flush=True)
                    raise
        report(main,ablation,panels,good)
        r.atomic_json(REPORT/'FAILURES.json',failures)
        if not requested.issubset(good):raise SystemExit('Incomplete. Inspect FAILURES.json and individual run.log. Completed runs retained.')
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':main()
