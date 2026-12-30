"""Lorenz-96 independent and dependent experiments."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,math,hashlib,sys,time,subprocess
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.stats import t
from run_fast import terminate_tree
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'l96/AQD_IDA/examples/lorenz96/l96_mixed.py'
METHODS=['none','fixed_fixed','fixedsite_d','catalog_a_ind','catalog_a_joint','catalog_d']
DEP=['a_ind','independent_a_joint','a_joint','independent_d','d']
MAP=dict(a_ind='catalog_a_ind',independent_a_joint='catalog_a_joint',a_joint='catalog_a_joint',independent_d='catalog_d',d='catalog_d',none='none')
ALPHA=dict(global_=1.020,local=1.015)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomcsv(p,rows,columns=None):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        if rows or columns:
            w=csv.DictWriter(f,fieldnames=columns or list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(p)
def atomjson(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2),encoding='utf-8');tmp.replace(p)
def sig_ind(loc,c,m,seed,cycles):
    return dict(localization=loc,coverage=c,method=m,seed=seed,inflation_kind='mult',inflation=1.020 if loc=='global' else 1.015,cycles=cycles,ensemble_size=50 if loc=='global' else 20,spinup=1460,budget=12,mc_samples=32,point_noise='logistic',point_sigma=.55,binary_sigma=1.,catalog=[-4,-2,-1,0,1,2,4,6],anchor_layout='nested_random')
def make_jobs(out,smoke):
    cycles=12 if smoke else 14600;seeds=[100] if smoke else range(100,110)
    jobs=[]
    for loc in ('global','local'):
      for c in ([50] if smoke else range(50,101,10)):
       for m in METHODS:
        for seed in seeds:
         s=sig_ind(loc,c,m,seed,cycles)
         rel=Path(loc)/f'coverage_{c}'/'mult'/f'{s["inflation"]:g}'/m/f'seed_{seed}'
         folder=out/'independent'/rel
         cmd=[sys.executable,'-u',str(SRC),'--ncycles',str(cycles),'--nspinup','1460','--ensemble-size',str(s['ensemble_size']),'--anchor-count',str(round(.4*c)),'--binary-budget','12','--point-noise','logistic','--point-sigma','.55','--binary-sigma','1','--inflation-kind','mult','--inflation',str(s['inflation']),'--anchor-layout','nested_random','--local-radius',str(4 if loc=='local' else 0),'--seeds','1','--seed-start',str(seed),'--methods',m,'--mc-samples','32','--exact-limit','0','--output',str(folder)]
         jobs.append(('independent',s,folder,cmd))
    for c in ([50] if smoke else (50,70)):
      for rho in ([.9] if smoke else (.3,.6,.9)):
       for m in DEP:
        for seed in seeds:
         s=dict(model='dependent_l96',localization='global',coverage=c,rho=rho,method=m,seed=seed,ensemble_size=50,cycles=cycles,spinup=1460,budget=12,mc_samples=32,point_noise='logistic',point_scale=.55,binary_scale=1.,inflation=1.020,thresholds=[-4,-2,-1,0,1,2,4,6],analysis='true_copula_MAP_observed_Hessian')
         folder=out/'dependent'/f'coverage_{c}'/f'rho_{rho:g}'/m/f'seed_{seed}'
         cmd=[sys.executable,'-u',str(ROOT/'run_dependent_alpha.py'),'--coverage',str(c),'--rho',str(rho),'--method',m,'--seed',str(seed),'--cycles',str(cycles),'--spinup','1460','--inflation','1.020','--output',str(folder)]
         jobs.append(('dependent',s,folder,cmd))
    return jobs
def validated(job):
    suite,s,folder,_=job
    p=folder
    # A result is complete only when its launcher, actual model config, and final CSV agree.
    if not (p/'launcher.json').exists():raise RuntimeError('Missing launcher: '+str(p))
    if json.loads((p/'launcher.json').read_text())!=s:raise RuntimeError('Launcher mismatch: '+str(p))
    c=json.loads((p/'config.json').read_text())
    if suite=='independent':
        expected=dict(seeds=1,seed_start=s['seed'],ncycles=s['cycles'],nspinup=1460,anchor_count=round(.4*s['coverage']),binary_budget=12,ensemble_size=s['ensemble_size'],point_noise='logistic',point_sigma=.55,binary_sigma=1.,fixed_catalog=s['catalog'],exclude_anchor=False,methods=s['method'],inflation_kind='mult',inflation=s['inflation'],local_radius=4 if s['localization']=='local' else 0,divergence_rmse=100.,anchor_layout='nested_random',mc_samples=32,exact_limit=0,save_trace=False)
    else:
        expected=dict(cycles=s['cycles'],spinup=1460,ensemble_size=50,coverage=s['coverage'],rho=s['rho'],method=s['method'],seed=s['seed'],budget=12,mc_samples=32,point_noise='logistic',point_scale=.55,binary_scale=1.,inflation=1.020,thresholds=s['thresholds'],analysis=s['analysis'],localization=0,one_per_target=True)
    if any(c.get(k)!=v for k,v in expected.items()):raise RuntimeError('Actual model config mismatch: '+str(p))
    with (p/'per_seed.csv').open(newline='') as f:rs=list(csv.DictReader(f))
    if len(rs)!=1:raise RuntimeError('Unexpected result length: '+str(p))
    r=rs[0]; stable=int(r['stable']);n=int(r['ncycles_completed'])
    if r['method']!=s['method'] or int(r['seed'])!=s['seed'] or stable not in (0,1) or not 0<=n<=s['cycles']:raise RuntimeError('Result identity mismatch: '+str(p))
    if suite=='independent':
        if int(r['anchor_count'])!=round(.4*s['coverage']) or int(r['binary_budget'])!=12 or r['inflation_kind']!='mult' or float(r['inflation'])!=s['inflation'] or float(r['local_radius'])!=(4 if s['localization']=='local' else 0):raise RuntimeError('Result settings mismatch: '+str(p))
    else:
        if int(r['ensemble_size'])!=50 or int(r['coverage'])!=s['coverage'] or float(r['rho'])!=s['rho']:raise RuntimeError('Dependent result mismatch: '+str(p))
        with (p/'trace.csv').open(newline='') as f:
            count=0
            for line in csv.DictReader(f):
                if int(line['cycle'])!=count:raise RuntimeError('Invalid trace: '+str(p))
                count+=1
        if count!=s['cycles']:raise RuntimeError('Incomplete trace: '+str(p))
    if stable and (n!=s['cycles'] or not all(math.isfinite(float(r[k])) for k in ('rmse','spread','selection_ms','runtime_s'))):raise RuntimeError('Invalid completed result: '+str(p))
    return dict(suite=suite,localization=s['localization'],coverage=s['coverage'],rho=s.get('rho',''),method=s['method'],seed=s['seed'],inflation=s['inflation'],ensemble_size=s['ensemble_size'],cycles=s['cycles'],budget=12,stable=stable,ncycles_completed=n,rmse=float(r['rmse']) if stable else '',spread=float(r['spread']) if stable else '',selection_ms=float(r['selection_ms']) if stable else '',complete_pairs=float(r['complete_pairs']) if stable and r.get('complete_pairs') else '',runtime_s=float(r['runtime_s']),origin='new')
def summary(rows,keys,ns):
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    out=[]
    for k,rs in sorted(groups.items()):
        good=[r for r in rs if r['stable']];n=len(good);v=np.array([r['rmse'] for r in good]);m=v.mean() if n else float('nan');sd=v.std(ddof=1) if n>1 else float('nan');h=t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else float('nan');sp=np.mean([r['spread'] for r in good]) if n else float('nan');pc=[r['complete_pairs'] for r in good if r['complete_pairs']!='']
        out.append(dict(zip(keys,k),n_expected=ns,n_recorded=len(rs),n_stable=n,eligible=int(n==ns==len(rs)),rmse_mean=m,rmse_sd=sd,ci95_low=m-h,ci95_high=m+h,spread_mean=sp,spread_rmse=sp/m if n and m else float('nan'),selection_ms_mean=np.mean([r['selection_ms'] for r in good]) if n else float('nan'),complete_pairs_mean=np.mean(pc) if pc else float('nan')))
    return out
def aggregate(out,rows,smoke):
    ns=1 if smoke else 10
    ind=sorted([r for r in rows if r['suite']=='independent'],key=lambda r:(r['localization'],r['coverage'],r['method'],r['seed']))
    dep=[r.copy() for r in rows if r['suite']=='dependent']
    # Rho=0 comes from matching new independent settings; numerical-only does not depend on rho.
    for r in ind:
        if r['localization']!='global' or r['coverage'] not in (50,70):continue
        for m,src in MAP.items():
            if r['method']!=src:continue
            for rho in ((0.,.9) if smoke else (0.,.3,.6,.9)) if m=='none' else (0.,):
                dep.append(dict(r,suite='dependent',method=m,rho=rho,origin='independent_reference_'+r['origin']))
    dep.sort(key=lambda r:(r['coverage'],r['rho'],r['method'],r['seed']))
    keys=['localization','coverage','inflation','ensemble_size','cycles','budget','method']
    atomcsv(out/'INDEPENDENT_PER_SEED.csv',ind)
    atomcsv(out/'INDEPENDENT_SUMMARY.csv',summary(ind,keys,ns))
    atomcsv(out/'DEPENDENT_PER_SEED.csv',dep)
    atomcsv(out/'DEPENDENT_SUMMARY.csv',summary(dep,['rho']+keys,ns))
    # Paired CIs for dependence-aware improvements, not multiple-comparison adjusted.
    pairs=[]
    for c in (50,70):
      for rho in (0.,.3,.6,.9):
       for tag,ref,aware in [('A-joint','independent_a_joint','a_joint'),('D','independent_d','d')]:
        x={r['seed']:r for r in dep if r['coverage']==c and r['rho']==rho and r['method']==ref and r['stable']}
        y={r['seed']:r for r in dep if r['coverage']==c and r['rho']==rho and r['method']==aware and r['stable']}
        ids=sorted(x.keys()&y.keys());n=len(ids)
        if not n:continue
        v=np.array([x[i]['rmse']-y[i]['rmse'] for i in ids]);m=v.mean();h=t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n) if n>1 else float('nan')
        pairs.append(dict(coverage=c,rho=rho,criterion=tag,n_paired=n,n_expected=ns,eligible=int(n==ns),mean_difference=m,ci95_low=m-h,ci95_high=m+h))
    atomcsv(out/'DEPENDENT_PAIRED_CI.csv',pairs)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',choices=['full','smoke'],default='full');p.add_argument('--suite',choices=['all','independent','dependent'],default='all');p.add_argument('--workers',type=int,default=2);p.add_argument('--dry-run',action='store_true');p.add_argument('--collect-only',action='store_true');p.add_argument('--output');a=p.parse_args()
    if a.workers<1:p.error('workers must be >=1')
    smoke=a.profile=='smoke';out=Path(a.output).resolve() if a.output else ROOT/'results_final_alpha'/a.profile
    jobs=make_jobs(out,smoke)
    selected=[j for j in jobs if a.suite=='all' or j[0]==a.suite]
    if a.suite=='dependent':
        # Include matching zero-correlation references from the independent study.
        selected.extend(j for j in jobs if j[0]=='independent' and j[1]['localization']=='global'
                        and j[1]['coverage'] in (50,70) and j[1]['method'] in
                        ('catalog_a_ind','catalog_a_joint','catalog_d'))
    ready={};pending=[]
    for j in jobs:
        suite,s,folder,_=j
        if (folder/'per_seed.csv').exists() and (folder/'config.json').exists():ready[str(folder)]=validated(j)
        elif j in selected:pending.append(j)
    print(f'PLAN {len(jobs)} actual trials; verified={len(ready)}; selected={len(selected)}; pending={len(pending)}; cycles={12 if smoke else 14600}',flush=True)
    if a.dry_run:return
    out.mkdir(parents=True,exist_ok=True);lock=out/'RUNNING.lock'
    try:
        with lock.open('x') as f:f.write(str(os.getpid()))
    except FileExistsError:raise SystemExit('RUNNING.lock exists: confirm no active processes before removing it.')
    running={};failed=[];stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    try:
        paths=list(ROOT.glob('*.py'))+list((ROOT/'l96').rglob('*.py'))
        hashes={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths))}
        for name,value in [('source_hashes.json',hashes),('plan.json',[j[1] for j in jobs])]:
            q=out/name
            if q.exists() and json.loads(q.read_text())!=value:raise RuntimeError('Different source/plan; choose a new output folder')
            atomjson(q,value)
        aggregate(out,list(ready.values()),smoke)
        if a.collect_only:return
        # Run independent experiments first; resume by rerunning this command.
        env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'l96'),env.get('PYTHONPATH','')])
        last=time.monotonic()
        while pending or running:
            while pending and len(running)<a.workers and not failed:
                j=pending.pop(0);suite,s,folder,cmd=j
                if folder.exists():
                    # Only preserve interrupted runs whose manifest agrees; never overwrite.
                    if (folder/'launcher.json').is_file() and json.loads((folder/'launcher.json').read_text())!=s:raise RuntimeError('Incompatible partial job: '+str(folder))
                    dest=out/'interrupted'/stamp/folder.relative_to(out);dest.parent.mkdir(parents=True,exist_ok=True);folder.rename(dest)
                folder.mkdir(parents=True);atomjson(folder/'launcher.json',s)
                log=(folder/'worker.log').open('w',encoding='utf-8')
                kw={'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=='nt' else {'start_new_session':True}
                try:proc=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=log,stderr=subprocess.STDOUT,**kw)
                except BaseException:log.close();raise
                running[proc]=(j,log);print('START',folder.relative_to(out),flush=True)
            for proc,(j,log) in list(running.items()):
                if proc.poll() is None:continue
                log.close();del running[proc];folder=j[2]
                try:
                    if proc.returncode:raise RuntimeError(f'worker exit {proc.returncode}')
                    r=validated(j);ready[str(folder)]=r;aggregate(out,list(ready.values()),smoke)
                    print(f'DONE {len(ready)}/{len(jobs)} {folder.relative_to(out)} stable={r["stable"]} RMSE={r["rmse"]}',flush=True)
                except Exception as e:
                    failed.append(f'{folder}: {e}');print('FAILED',failed[-1],flush=True)
            if failed and not running:raise RuntimeError('Worker failed; see worker.log. Completed runs preserved; same command retries incomplete runs.')
            if running and time.monotonic()-last>=60:
                print(f'PROGRESS {len(ready)}/{len(jobs)}; remaining={len(pending)}; running={len(running)}',flush=True);last=time.monotonic()
            if running:time.sleep(.5)
        print(f'RECORDED {len(ready)}/{len(jobs)}; stable={sum(r["stable"] for r in ready.values())}',flush=True)
    finally:
        for proc,(_,log) in running.items():terminate_tree(proc);log.close()
        if failed:(out/'ERRORS.txt').write_text('\n'.join(failed))
        lock.unlink(missing_ok=True)
if __name__=='__main__':main()
