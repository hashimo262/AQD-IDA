"""L96 mixed-observation inflation comparison using the original Section 3 code."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse,csv,json,math,sys,hashlib,subprocess,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'l96/AQD_IDA/examples/lorenz96/l96_mixed.py'
ALL='none,fixed_fixed,fixedsite_d,catalog_a_ind,catalog_a_joint,catalog_d'
def write(path,rows):
    if not rows:return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=['smoke','full'],default='full')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--output')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--collect-only',action='store_true')
    a=p.parse_args()
    if a.workers<1:p.error('workers must be positive')
    smoke=a.profile=='smoke'
    cycles=12 if smoke else 14600
    ns=1 if smoke else 10
    methods=ALL.split(',')
    params={'mult':[1.015] if smoke else [1.,1.005,1.01,1.015,1.02,1.025,1.03]}
    out=Path(a.output or ('results_inflation_final/'+a.profile)).resolve();jobs=[]
    for loc in ('global','local'):
      for kind,vals in params.items():
       for val in vals:
        for seed in range(100,100+ns):
         for m in (methods if kind=='mult' and not smoke else ['none','catalog_d']):
          sig=dict(localization=loc,coverage=50,method=m,seed=seed,inflation_kind=kind,inflation=val,cycles=cycles,ensemble_size=50 if loc=='global' else 20,spinup=1460,budget=12,mc_samples=32,point_noise='logistic',point_sigma=.55,binary_sigma=1.,catalog=[-4,-2,-1,0,1,2,4,6],anchor_layout='nested_random')
          folder=out/loc/'coverage_50'/kind/f'{val:.8g}'/m/f'seed_{seed}';jobs.append((sig,folder))
    selected_jobs=jobs
    pending=sum(not ((j[1]/'per_seed.csv').is_file() and (j[1]/'config.json').is_file()) for j in selected_jobs)
    print(f'PLAN {len(jobs)} unique cases; selected={len(selected_jobs)}; pending files={pending}; {cycles} cycles; {ns} seeds; {out}',flush=True)
    if a.dry_run:return
    out.mkdir(parents=True,exist_ok=True);lock=out/'RUNNING.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
      paths=[ROOT/'aqd_design.py',ROOT/'run_inflation_final.py']+sorted((ROOT/'l96').rglob('*.py'));hashes={x.relative_to(ROOT).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in paths};hp=out/'source_hashes.json'
      if hp.exists() and json.loads(hp.read_text())!=hashes:raise RuntimeError('Source changed: choose a new output folder')
      hp.write_text(json.dumps(hashes,indent=2))
      plan=out/'plan.json'; expected=[sig for sig,_ in jobs]
      if plan.exists() and json.loads(plan.read_text())!=expected:raise RuntimeError('Different experiment grid: use a separate --output directory')
      plan.write_text(json.dumps(expected,indent=2))
      def worker(job):
        s,folder=job
        manifest=folder/'launcher.json';result=folder/'per_seed.csv'
        def read():
          c=json.loads((folder/'config.json').read_text())
          expected={'seeds':1,'seed_start':s['seed'],'ncycles':s['cycles'],'nspinup':s['spinup'],'anchor_count':20,'binary_budget':s['budget'],'ensemble_size':s['ensemble_size'],'point_noise':s['point_noise'],'point_sigma':s['point_sigma'],'binary_sigma':s['binary_sigma'],'fixed_catalog':s['catalog'],'exclude_anchor':False,'methods':s['method'],'inflation_kind':s['inflation_kind'],'inflation':s['inflation'],'local_radius':4 if s['localization']=='local' else 0,'divergence_rmse':100.,'anchor_layout':s['anchor_layout'],'mc_samples':s['mc_samples'],'exact_limit':0}
          if any(c.get(k)!=v for k,v in expected.items()):raise RuntimeError('Result config mismatch '+str(folder))
          with result.open(newline='') as f:rs=list(csv.DictReader(f))
          if len(rs)!=1:raise RuntimeError('Unexpected row count')
          r=rs[0];stable=int(r['stable']);completed=int(r['ncycles_completed'])
          if stable not in (0,1) or int(r['anchor_count'])!=20 or int(r['binary_budget'])!=12 or float(r['local_radius'])!=(4 if s['localization']=='local' else 0) or r['method']!=s['method'] or int(r['seed'])!=s['seed'] or r['inflation_kind']!=s['inflation_kind'] or float(r['inflation'])!=s['inflation'] or (stable and (completed!=cycles or not all(math.isfinite(float(r[x])) for x in ('rmse','spread')))):raise RuntimeError('Invalid result '+str(folder))
          return {**s,**{k:r[k] for k in ('stable','ncycles_completed','diverged_cycle','rmse','spread','selection_ms','runtime_s')},'status':'complete' if stable else 'diverged','origin':'new'}
        if manifest.exists():
          if json.loads(manifest.read_text())!=s:raise RuntimeError('Configuration mismatch '+str(folder))
          if result.exists() and (folder/'config.json').exists():return read()
          folder.rename(folder.with_name(folder.name+'_interrupted_'+str(time.time_ns())))
        elif folder.exists() and any(folder.iterdir()):raise RuntimeError('Unknown files '+str(folder))
        folder.mkdir(parents=True,exist_ok=True);manifest.write_text(json.dumps(s,indent=2))
        cmd=[sys.executable,'-u',str(SRC),'--ncycles',str(cycles),'--nspinup','1460','--ensemble-size',str(s['ensemble_size']),'--anchor-count',str(round(.4*s['coverage'])),'--binary-budget','12','--point-noise','logistic','--point-sigma','.55','--binary-sigma','1','--inflation-kind',s['inflation_kind'],'--inflation',str(s['inflation']),'--anchor-layout','nested_random','--local-radius',str(4 if s['localization']=='local' else 0),'--seeds','1','--seed-start',str(s['seed']),'--methods',s['method'],'--mc-samples','32','--exact-limit','0','--output',str(folder)]
        env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'l96'),env.get('PYTHONPATH','')])
        with (folder/'worker.log').open('w') as log:subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        return read()
      rows=[];errors=[]
      def aggregate():
        rows.sort(key=lambda r:(r['localization'],r['coverage'],r['inflation_kind'],r['inflation'],r['method'],r['seed']));write(out/'PER_SEED.csv',rows)
        groups={};keys=['localization','coverage','method','inflation_kind','inflation','cycles','ensemble_size']
        for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
        summary=[]
        for k,rs in groups.items():
          good=[r for r in rs if r['status']=='complete'];n=len(good);v=np.array([float(r['rmse']) for r in good]);sd=v.std(ddof=1) if n>1 else float('nan');mean=v.mean() if n else float('nan');half=t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else float('nan');spread=np.mean([float(r['spread']) for r in good]) if n else float('nan')
          summary.append(dict(zip(keys,k),n_expected=ns,n_recorded=len(rs),n_stable=n,eligible=int(n==ns and len(rs)==ns),rmse_mean=mean,rmse_sd=sd,ci95_low=mean-half,ci95_high=mean+half,spread_mean=spread,spread_rmse=spread/mean if n and mean else float('nan')))
        write(out/'SUMMARY.csv',summary)
      ready=[j for j in jobs if ((j[1]/'per_seed.csv').is_file() and (j[1]/'config.json').is_file())]
      for j in ready:
        try:rows.append(worker(j))
        except Exception as e:errors.append(str(j[1])+': '+str(e))
      aggregate()
      waiting=[j for j in selected_jobs if j not in ready]
      if not a.collect_only:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
          futures={ex.submit(worker,j):j for j in waiting}
          for f in as_completed(futures):
            try:r=f.result();rows.append(r);print(f'{len(rows)}/{len(jobs)} {r["localization"]} {r["method"]} {r["inflation_kind"]}={r["inflation"]} seed={r["seed"]} RMSE={r["rmse"]} {r["status"]}',flush=True)
            except Exception as e:errors.append(str(futures[f][1])+': '+str(e));print('ERROR',errors[-1],flush=True)
            aggregate()
      if errors:(out/'ERRORS.txt').write_text('\n'.join(errors));raise SystemExit(1)
      if (out/'ERRORS.txt').exists():(out/'ERRORS.txt').unlink()
      print(f'RECORDED {len(rows)}/{len(jobs)}; stable={sum(r["status"]=="complete" for r in rows)}',flush=True)
    finally:
      if lock.exists():lock.unlink()
if __name__=='__main__':main()
