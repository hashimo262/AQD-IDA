"""One full or smoke Section 3f L96 run. Independent numerical observations.
Physical copula shared by all designs; truth and noise share the original seeds.
Pairs (0,1),(2,3),...,(38,39), one query per site. No localization.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,sys,time
from pathlib import Path
import numpy as np
from paired_copula import PairedDesign,paired_noise,update
from aqd_design import select,gram
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'l96'),str(ROOT/'l96/AQD_IDA/examples/lorenz96')]
import jax
import jax.numpy as jnp
from dajax.models.lorenz96 import Lorenz96,Config,Param,State
from active_query_ida_with_full_expected_gain import make_initial_conditions,rmse,ensemble_spread
from l96_mixed import DEFAULT_FIXED_THRESHOLDS
METHODS=['a_ind','independent_a_joint','a_joint','independent_d','d']

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if any(p.name not in ('launcher.json','worker.log') for p in out.iterdir()):raise RuntimeError('Refusing to overwrite '+str(out))
    cfg=dict(vars(a),point_noise='logistic',point_scale=.55,binary_scale=1.,thresholds=list(DEFAULT_FIXED_THRESHOLDS),pairing='adjacent disjoint site pairs',analysis='true_copula_MAP_observed_Hessian',localization=0,one_per_target=True)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    model=Lorenz96(Config(nx=40,dt=.05));param=Param(F=jnp.array(8.))
    @jax.jit
    def step(x):return model.forward(State(u=x),param).u
    vm=jax.jit(jax.vmap(step))
    step(jnp.zeros(40)).block_until_ready();vm(jnp.zeros((a.ensemble_size,40))).block_until_ready()
    truth,E=make_initial_conditions(model,param,a.seed,a.spinup,a.ensemble_size,1.)
    anchors=np.sort(np.random.default_rng(a.seed+2026000).permutation(40)[:round(.4*a.coverage)])
    pn,bn=paired_noise(a.seed,a.cycles,a.rho);groups=np.repeat(np.arange(40),len(DEFAULT_FIXED_THRESHOLDS));th=np.tile(DEFAULT_FIXED_THRESHOLDS,40)
    vals=[];spreads=[];times=[];pair_counts=[];start=time.perf_counter();trace=out/'trace.csv'
    with trace.open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['cycle','rmse','spread','selection_ms','complete_pairs','selected_sites','selected_thresholds']);f.flush()
        for t in range(a.cycles):
            truth=np.asarray(step(jnp.asarray(truth)));E=np.asarray(vm(jnp.asarray(E)))
            if not np.isfinite(E).all() or np.max(np.abs(E))>300 or rmse(E.mean(0),truth)>100:raise FloatingPointError(f'diverged forecast at {t}')
            y=truth[anchors]+pn[t,anchors];rng=np.random.default_rng(np.random.SeedSequence([a.seed,t,88283]));tick=time.perf_counter()
            if a.method.startswith('independent_') or a.method=='a_ind' or a.rho==0:
                method=a.method.removeprefix('independent_');q=select(method,E[:,groups],th,1.,groups,a.budget,rng=rng,loss_gram=gram(E) if method!='d' else None,samples=a.mc_samples)
            else:q=PairedDesign(E,groups,th,a.rho).select(a.method,a.budget,rng,a.mc_samples)
            times.append(1000*(time.perf_counter()-tick));sites=groups[q];thresholds=th[q];o=(truth[sites]+bn[t,sites]>=thresholds).astype(int)
            E=update(E,anchors,y,sites,thresholds,o,a.rho,inflation=a.inflation);v=rmse(E.mean(0),truth);spread=ensemble_spread(E)
            if not np.isfinite(E).all() or not np.isfinite(v) or v>=100:raise FloatingPointError(f'diverged analysis at {t}')
            ss=set(sites);pc=sum(i^1 in ss for i in ss)//2;pair_counts.append(pc);vals.append(v);spreads.append(spread)
            wr.writerow([t,v,spread,times[-1],pc,';'.join(map(str,sites)),';'.join(map(str,thresholds))])
            if (t+1)%100==0:f.flush()
            if (t+1)%500==0:print(f'cycle {t+1}/{a.cycles} RMSE(last)={v:.6f} elapsed_s={time.perf_counter()-start:.1f}',flush=True)
    h=a.cycles//2
    row=dict(seed=a.seed,method=a.method,coverage=a.coverage,rho=a.rho,ensemble_size=a.ensemble_size,ncycles_completed=len(vals),stable=1,rmse=np.mean(vals[h:]),spread=np.mean(spreads[h:]),selection_ms=np.mean(times[h:]),complete_pairs=np.mean(pair_counts[h:]),runtime_s=time.perf_counter()-start)
    tmp=out/'per_seed.tmp';
    with tmp.open('w',newline='') as f:wr=csv.DictWriter(f,fieldnames=list(row));wr.writeheader();wr.writerow(row)
    tmp.replace(out/'per_seed.csv');print(row,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inflation',type=float,default=1.020);p.add_argument('--cycles',type=int,default=14600);p.add_argument('--spinup',type=int,default=1460);p.add_argument('--seed',type=int,default=100);p.add_argument('--ensemble-size',type=int,default=50);p.add_argument('--rho',type=float,required=True);p.add_argument('--coverage',type=int,choices=[50,70],required=True);p.add_argument('--budget',type=int,default=12);p.add_argument('--mc-samples',type=int,default=32);p.add_argument('--method',choices=METHODS,required=True);p.add_argument('--output',required=True);a=p.parse_args()
    if not(a.inflation>0 and 0<=a.rho<1 and a.cycles>=2 and a.spinup>=1 and a.ensemble_size>=2 and 1<=a.budget<=40 and a.mc_samples>=1):p.error('invalid parameters')
    run(a)
if __name__=='__main__':main()
