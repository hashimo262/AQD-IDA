#!/usr/bin/env python3
"""Lorenz-96 mixed observations and global or localized IDA."""
from __future__ import annotations
import argparse, csv, json, math, sys, time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from dajax.models.lorenz96 import Lorenz96, Config, Param, State
from active_query_ida_with_full_expected_gain import (
    ensemble_mean_and_sqrt, sigmoid, symmetric_inv_sqrt,
    make_initial_conditions, logistic_noise, rmse, ensemble_spread,
)

DEFAULT_FIXED_THRESHOLDS = (-4.,-2.,-1.,0.,1.,2.,4.,6.)
DEFAULT_QUANTILES = (.10,.25,.50,.75,.90)


def gc_taper(dist: np.ndarray, cutoff: float) -> np.ndarray:
    """Gaspari-Cohn compact support: r=dist/radius, zero at r>=2."""
    r=np.asarray(dist,dtype=float)/cutoff
    out=np.zeros_like(r)
    k1=(r<=1); a=r[k1]
    out[k1]=1-5*a*a/3+5*a**3/8+a**4/2-a**5/4
    k2=(r>1)&(r<2); a=r[k2]
    out[k2]=4-5*a+5*a*a/3+5*a**3/8-a**4/2+a**5/12-2/(3*a)
    return np.clip(out,0,1)


def candidate_matrices(ens: np.ndarray, setting: str, fixed: np.ndarray):
    """Forecast-dependent values only for adaptive. Fixed is absolute, time-invariant."""
    n=ens.shape[1]
    if setting=='fixed':
        theta=np.tile(fixed,(n,1))
    elif setting=='adaptive':
        theta=np.quantile(ens,DEFAULT_QUANTILES,axis=0).T
        # Keep the reference threshold 1 available, matching submitted paper.
        theta=np.concatenate([theta,np.ones((n,1))],axis=1)
    else: raise ValueError(setting)
    indices=np.repeat(np.arange(n),theta.shape[1])
    return indices,theta.reshape(-1)


def query_scores(ens: np.ndarray, indices: np.ndarray, thresholds:np.ndarray,
                 scale:float, score:str, localization_radius:float=0):
    mean,X=ensemble_mean_and_sqrt(ens)
    a=X[indices,:]/scale
    val=ens[:,indices]
    z=(val-thresholds[None,:])/scale
    p=sigmoid(z)
    omega=np.mean(p*(1-p),axis=0)
    var=np.sum(X[indices,:]**2,axis=1)
    if score=='curvature':
        return omega*var/scale**2, omega,a
    if score=='eg_proxy':
        # Submitted-paper EG proxy: A-optimal trace reduction using ensemble-space G=X^T X.
        G=X.T@X
        numer=omega*np.einsum('qi,ij,qj->q',a,G,a)
        denom=1+omega*np.sum(a*a,axis=1)
        return numer/denom,omega,a
    if score=='eg_exact':
        # Exact one-bit expected posterior-trace gain for the *empirical discrete prior*.
        py=p.mean(axis=0)
        py=np.clip(py,1e-12,1-1e-12)
        mean1=(p.T@ens)/(ens.shape[0]*py[:,None])
        mean0=((1-p).T@ens)/(ens.shape[0]*(1-py[:,None]))
        gain=py*(1-py)*np.sum((mean1-mean0)**2,axis=1)
        return gain,omega,a
    if score=='local_curvature':
        if localization_radius<=0:raise ValueError('local needs positive localization_radius')
        nx=ens.shape[1]
        c=np.arange(nx)
        d=np.abs(c[:,None]-c[None,:]);d=np.minimum(d,nx-d)
        R=gc_taper(d,localization_radius)
        cov=X@X.T
        # Localized, single-query state-variance gain approx;
        # proper state-space local trace proxy instead of global ensemble-weight trace.
        influence=np.sum((R[:,indices]*cov[:,indices])**2,axis=0)
        gain=(omega/scale**2)*influence/(1.+omega*var/scale**2)
        return gain,omega,a
    raise ValueError(score)


def select_local_greedy(ens, B, sigma, fixed, anchors, radius, criterion='aopt',
                        exclude_anchor=False, setting='fixed', point_sigma=0.55):
    """C ONLY: Duc Eq.(29) localized forecast-Hessian query design.

    The local likelihood uses z_loc = rho*z, not a rho-weighted log likelihood.
    A_j = I + 0.5 sum_anchor rho_ja^2 a_a a_a^T
            + sum_selected rho_jq^2 mean_k sigmoid(rho_jq z_qk)
              (1-sigmoid(rho_jq z_qk)) a_q a_q^T.
    Point anchor information is the forecast-only zero-residual approximation
    to the two-sided logistic point likelihood (two terms each with curvature 1/4).
    """
    if radius<=0: raise ValueError('C requires radius > 0')
    if setting!='fixed': raise ValueError('C requires the fixed threshold catalog')
    _,X=ensemble_mean_and_sqrt(ens)
    k,n=ens.shape
    idx,theta=candidate_matrices(ens,'fixed',np.asarray(fixed))
    if exclude_anchor:
        keep=~np.isin(idx,anchors);idx=idx[keep];theta=theta[keep]
    if len(np.unique(idx))<B:raise ValueError('Insufficient distinct query sites')
    dis=np.abs(np.arange(n)[:,None]-np.arange(n)[None,:]);dis=np.minimum(dis,n-dis)
    taper=gc_taper(dis,radius)
    a=X[idx,:]/sigma
    z=(ens[:,idx]-theta[None,:])/sigma
    rho=taper[:,idx]
    zz=np.clip(rho[:,None,:]*z[None,:,:],-700,700)
    p=sigmoid(zz)
    h=rho*rho*np.mean(p*(1-p),axis=1) # (local analysis j, candidate q)
    inv=np.broadcast_to(np.eye(k),(n,k,k)).copy()
    for site in anchors:
        av=X[int(site)]/point_sigma
        inv+=.5*taper[:,int(site),None,None]**2*np.outer(av,av)[None,:,:]
    inv=np.linalg.inv(inv)
    available=np.ones(len(idx),dtype=bool)
    selected=[]
    # Original EG proxy/curvature are top-B single-query scores; only logdet is greedy.
    for step in range(min(B,len(np.unique(idx)))):
        ids=np.flatnonzero(available)
        if not len(ids):break
        scores=np.zeros(len(ids))
        for j in range(n):
            av=a[ids]@inv[j]
            quad=np.einsum('ci,ci->c',av,a[ids])
            hj=h[j,ids]
            if criterion=='aopt':
                proj=av@X[j]
                scores+=hj*proj**2/(1+hj*quad)
            elif criterion=='curvature':
                # Single-query local D gain; log is monotone only per local point.
                scores+=np.log1p(hj*quad)
            elif criterion=='logdet':
                scores+=np.log1p(hj*quad)
            else:raise ValueError(criterion)
        best=ids[int(np.argmax(scores))]
        selected.append(best)
        available &= idx!=idx[best]
        if criterion=='logdet':
            for j in range(n):
                if h[j,best]<=0:continue
                v=inv[j]@a[best];d=1+h[j,best]*a[best]@v
                inv[j]-=(h[j,best]/d)*np.outer(v,v)
    selected=np.asarray(selected,dtype=int)
    return idx[selected],theta[selected]

def select_queries(ens:np.ndarray, mode:str, B:int, obs_sigma:float,
                   fixed:np.ndarray, anchor_idx:np.ndarray, exclude_anchor:bool,
                   localization_radius:float=0,point_sigma:float=.55,
                   design_rng=None, mc_samples=32, exact_limit=0):
    if mode=='none' or B==0:return np.array([],int),np.array([],float)
    # Section 3: the same fixed catalogue for A-ind, A-joint and D.
    if mode in {prefix+rule for prefix in ('catalog_','fixedsite_','adaptive_')
                for rule in ('a_ind','a_joint','d')}:
        from aqd_design import select, gram
        rule=next(rule for rule in ('a_ind','a_joint','d') if mode.endswith('_'+rule))
        idx,theta=candidate_matrices(ens,'adaptive' if mode.startswith('adaptive_') else 'fixed',fixed)
        keep=np.ones(len(idx),dtype=bool)
        if mode.startswith('fixedsite_'):
            pool=np.arange(ens.shape[1])
            if exclude_anchor:pool=pool[~np.isin(pool,anchor_idx)]
            if len(pool)<B:raise ValueError('insufficient fixed sites')
            keep &= np.isin(idx,pool[np.linspace(0,len(pool)-1,B,dtype=int)])
        if exclude_anchor:keep &= ~np.isin(idx,anchor_idx)
        idx,theta=idx[keep],theta[keep]
        if len(np.unique(idx))<B:raise ValueError('insufficient targets')
        local=None
        if localization_radius>0:
            n=ens.shape[1]; dis=np.abs(np.arange(n)[:,None]-idx[None,:]); dis=np.minimum(dis,n-dis)
            rho=gc_taper(dis,localization_radius)
            if rule=='a_joint':
                # Preserve the original unnormalized loss Gram exactly in
                # factored form: G_j = centered[:,j] centered[:,j].T.
                centered=np.asarray(ens,dtype=float)
                centered=centered-centered.mean(axis=0)
                local=((rho[j],None,1.,centered[:,j]) for j in range(n))
            else:
                local=((rho[j],gram(ens[:,j:j+1]) if rule!='d' else None,1.) for j in range(n))
        chosen=select(rule,ens[:,idx],theta,obs_sigma,idx,B,rng=design_rng,
                      loss_gram=gram(ens) if rule!='d' and local is None else None,
                      locals_=local,samples=mc_samples,exact_limit=exact_limit)
        return idx[chosen],theta[chosen]
    if mode=='maxspread_median':
        site_candidates=np.arange(ens.shape[1]);
        if exclude_anchor:site_candidates=site_candidates[~np.isin(site_candidates,anchor_idx)]
        order=np.argsort(-np.var(ens[:,site_candidates],axis=0,ddof=1),kind='stable')[:B]
        sites=site_candidates[order];return sites,np.median(ens[:,sites],axis=0)
    if mode=='maxspread_fisher':
        indices,thresholds=candidate_matrices(ens,'adaptive',fixed)
        scores,omega,a=query_scores(ens,indices,thresholds,obs_sigma,'curvature')
        sites=np.arange(ens.shape[1]);
        if exclude_anchor:sites=sites[~np.isin(sites,anchor_idx)]
        order=np.argsort(-np.var(ens[:,sites],axis=0,ddof=1),kind='stable')[:B]
        sites=sites[order]
        best=[]
        for site in sites:
            ids=np.flatnonzero(indices==site);best.append(thresholds[ids[np.argmax(omega[ids])]])
        return sites,np.asarray(best)
    if mode in ('local_catalog_egproxy','local_catalog_curvature','local_catalog_logdet'):
        return select_local_greedy(ens,B,obs_sigma,fixed,anchor_idx,localization_radius,
            ('aopt' if mode.endswith('egproxy') else 'curvature' if mode.endswith('curvature') else 'logdet'),
            exclude_anchor,setting='fixed',point_sigma=point_sigma)
    # fixed_fixed: static site set and static threshold; same as paper reference
    if mode=='fixed_fixed':
        inds=np.linspace(0,ens.shape[1]-1,B,dtype=int)
        return inds, np.full(inds.shape,1.0)
    if mode=='fixedsite_median':
        inds=np.linspace(0,ens.shape[1]-1,B,dtype=int)
        return inds, np.median(ens[:,inds],axis=0)
    if mode in ('fixedsite_catalog','fixedsite_adaptive'):
        setting='fixed' if mode=='fixedsite_catalog' else 'adaptive'
        indices, thresholds=candidate_matrices(ens,setting,fixed)
        site_set=set(np.linspace(0,ens.shape[1]-1,B,dtype=int))
        keep=np.isin(indices,np.array(sorted(site_set)))
    else:
        setting='fixed' if mode.startswith('catalog_') else 'adaptive'
        indices, thresholds=candidate_matrices(ens,setting,fixed)
        keep=np.ones_like(indices,dtype=bool)
    if exclude_anchor:keep &= ~np.isin(indices,anchor_idx)
    indices,thresholds=indices[keep],thresholds[keep]
    if mode in ('catalog_logdet','adaptive_logdet'):
        _mean,X=ensemble_mean_and_sqrt(ens)
        a=X[indices,:]/obs_sigma
        z=(ens[:,indices]-thresholds[None,:])/obs_sigma
        prob=sigmoid(z);omega=np.mean(prob*(1-prob),axis=0)
        k=ens.shape[0];inv=np.eye(k)
        available=np.ones(len(indices),dtype=bool)
        selected=[]
        for _ in range(min(B,len(np.unique(indices)))):
            ids=np.flatnonzero(available)
            quad=np.sum((a[ids]@inv)*a[ids],axis=1)
            gains=np.log1p(omega[ids]*np.maximum(quad,0))
            best=ids[int(np.argmax(gains))]
            selected.append(best)
            available &= indices!=indices[best]  # one independent binary draw per location
            v=inv@a[best]
            inv-=omega[best]/(1+omega[best]*(a[best]@v))*np.outer(v,v)
            inv=(inv+inv.T)/2
        chosen=np.array(selected,dtype=int)
        return indices[chosen],thresholds[chosen]
    score='curvature'
    if mode=='catalog_exacteg':score='eg_exact'
    if mode in ('catalog_egproxy','adaptive_egproxy'):score='eg_proxy'
    if mode=='catalog_localcurv':score='local_curvature'
    gains,_,_=query_scores(ens,indices,thresholds,obs_sigma,score,localization_radius)
    order=np.argsort(-gains,kind='stable')
    chosen=[];sites=set()
    for ix in order:
        site=int(indices[ix]);
        if site in sites:continue
        chosen.append(ix);sites.add(site)
        if len(chosen)>=B:break
    chosen=np.array(chosen,dtype=int)
    return indices[chosen],thresholds[chosen]


def ida_mixed_update(ens_f: np.ndarray, point_sites:np.ndarray, point_values:np.ndarray,
                     point_sigma:float, sites:np.ndarray, thresholds:np.ndarray,
                     signs:np.ndarray,binary_sigma:float,
                     inflation_kind:str='mult',inflation:float=1.08,
                     localization_radius:float=0):
    """Duc IDA joint negative log likelihood for equalities + inequalities.
    Equalities are TWO signed logistic constraints, *not* a Gaussian surrogate.
    No double-counting binary responses; same realized binary observation for all methods.
    """
    k,n=ens_f.shape; mean,X=ensemble_mean_and_sqrt(ens_f)
    eq_sites=np.r_[point_sites,point_sites]
    eq_values=np.r_[point_values,point_values]
    eq_signs=np.r_[np.ones(len(point_sites)),-np.ones(len(point_sites))]
    allsites=np.r_[eq_sites,sites]
    vals=np.r_[eq_values,thresholds]
    b=np.r_[eq_signs,signs.astype(float)]
    sigma=np.r_[np.full(len(eq_sites),point_sigma),np.full(len(sites),binary_sigma)]
    if len(allsites)==0:return ens_f.copy(),0
    Y=X[allsites,:]/(b*sigma)[:,None]
    d=(vals-mean[allsites])/(b*sigma)
    identity=np.eye(k)

    def solve(Yloc,dloc,weights=None):
        # Solver also supports the existing unlocalized objective. For C, the
        # caller scales both Yloc and dloc by rho, as in Duc et al. Eq.(29).
        if weights is None:weights=np.ones(len(dloc))
        w=np.zeros(k)
        for _ in range(12):
            z=Yloc@w-dloc;s=sigmoid(z)
            grad=w-Yloc.T@(weights*(1-s))
            h=identity+Yloc.T@((weights*s*(1-s))[:,None]*Yloc)
            step=np.linalg.solve(h,grad)
            def objective(ww):
                zz=Yloc@ww-dloc
                return float(.5*(ww@ww)+np.sum(weights*np.logaddexp(0.,-zz)))
            before=objective(w)
            alpha_ls=1.0
            for _ls in range(12):
                cand=w-alpha_ls*step
                if objective(cand)<=before+1e-12:
                    w=cand
                    break
                alpha_ls*=.5
            else:
                w-=.05*step
            if float(step@step)<1e-12:break
        z=Yloc@w-dloc;s=sigmoid(z)
        h=identity+Yloc.T@((weights*s*(1-s))[:,None]*Yloc)
        return w,h

    def make_transform(h):
        eigen,V=np.linalg.eigh((h+h.T)/2)
        lam=1/np.sqrt(np.maximum(eigen,1e-10))
        W=(V*lam)@V.T
        return W

    if localization_radius<=0:
        w,h=solve(Y,d)
        W=make_transform(h)
        anomalies=(X@(math.sqrt(k-1)*W)).T
        if inflation_kind=='mult':anomalies*=inflation
        else:raise ValueError(inflation_kind)
        mean_a=mean+X@w
        ens_a=mean_a[None,:]+anomalies
    else:
        # C-only Duc Eq.(29) local ensemble transform: scale Y and d by rho;
        # per analysis coordinate; row-wise analysis ensemble reconstruction.
        c=np.arange(n);dist=np.minimum(abs(c[:,None]-allsites[None,:]),n-abs(c[:,None]-allsites[None,:]))
        R=gc_taper(dist,localization_radius)
        ens_a=np.empty_like(ens_f)
        for j in range(n):
            nonzero=R[j]>1e-10
            Yloc=Y[nonzero]
            dloc=d[nonzero]
            w,h=solve(Yloc*R[j,nonzero,None],dloc*R[j,nonzero])
            W=make_transform(h)
            row_anom=math.sqrt(k-1)*(X[j,:]@W)
            if inflation_kind=='mult':row_anom*=inflation
            else:raise ValueError(inflation_kind)
            ens_a[:,j]=mean[j]+X[j,:]@w+row_anom
    ens_a += (ens_a.mean(axis=0)[None,:]-ens_a.mean(axis=0)[None,:])
    return ens_a,len(allsites)


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    fixed=np.asarray(args.fixed_catalog,dtype=float)
    model=Lorenz96(Config(nx=40,dt=0.05));param=Param(F=jnp.array(8.0))
    @jax.jit
    def step(x):return model.forward(State(u=x),param).u
    vm=jax.jit(jax.vmap(step))
    step(jnp.zeros(40)).block_until_ready();vm(jnp.zeros((args.ensemble_size,40))).block_until_ready()
    methods=args.methods.split(',')
    per_seed=[]; trace=[]
    for seed in range(args.seed_start,args.seed_start+args.seeds):
        truth0,ens0=make_initial_conditions(model,param,seed,args.nspinup,args.ensemble_size,1.0)
        # CRN: physical truth, point-observation, binary noises same across methods;
        # binary noise indexed by (cycle,site), so threshold changes never change noise.
        rng=np.random.default_rng(seed+100000)
        points_noise=(rng.normal(0,args.point_sigma,size=(args.ncycles,40))
                      if getattr(args,"point_noise","logistic")=="gaussian" else
                      rng.logistic(0,args.point_sigma,size=(args.ncycles,40)))
        binary_noise=rng.logistic(0,args.binary_sigma,size=(args.ncycles,40))
        if args.anchor_count and args.anchor_layout=='nested_random':
            # Nested, seeded, random observation network; fixed for all assimilation cycles.
            perm=np.random.default_rng(seed+2026000).permutation(40)
            anchor=np.sort(perm[:args.anchor_count])
        elif args.anchor_count and args.anchor_layout=='random':
            anchor=np.sort(np.random.default_rng(seed+2026000).choice(40,args.anchor_count,replace=False))
        else:
            anchor=np.linspace(0,39,args.anchor_count,dtype=int) if args.anchor_count else np.array([],int)
        for method in methods:
            truth=truth0.copy();ens=ens0.copy(); rmses=[]; spreads=[]; select_times=[];unique_count=[]
            first_diverged=None
            t0=time.perf_counter()
            for t in range(args.ncycles):
                truth=np.asarray(step(jnp.asarray(truth)))
                ens=np.asarray(vm(jnp.asarray(ens)))
                if not (np.all(np.isfinite(truth)) and np.all(np.isfinite(ens))) or np.max(np.abs(ens))>300 or rmse(ens.mean(axis=0),truth)>args.divergence_rmse:
                    first_diverged=t;break
                point_y=truth[anchor]+points_noise[t,anchor]
                q_start=time.perf_counter()
                sites, thresholds=select_queries(ens,method,args.binary_budget,args.binary_sigma,fixed,anchor,args.exclude_anchor, args.local_radius, args.point_sigma,
                    np.random.default_rng(np.random.SeedSequence([seed,t,88283])),
                    getattr(args,"mc_samples",32),getattr(args,"exact_limit",0))
                select_times.append(1e3*(time.perf_counter()-q_start))
                signs=np.where(truth[sites]+binary_noise[t,sites]>=thresholds,1.,-1.)
                ens,_=ida_mixed_update(ens,anchor,point_y,args.point_sigma,sites,thresholds,signs,
                                args.binary_sigma,args.inflation_kind,args.inflation,args.local_radius)
                val=rmse(ens.mean(axis=0),truth)
                rmses.append(val);spreads.append(ensemble_spread(ens))
                unique_count.append(len(np.unique(sites)))
                if not(np.isfinite(val) and val<args.divergence_rmse and np.all(np.isfinite(ens))):
                    first_diverged=t;break
                if args.save_trace:
                    trace.append(dict(seed=seed,method=method,cycle=t,rmse=val,spread=spreads[-1],unique_sites=unique_count[-1]))
            half=args.ncycles//2
            is_stable=first_diverged is None
            # Strictly exclude divergence from summary; no nanmean cherry-pick.
            row=dict(seed=seed,method=method,anchor_count=args.anchor_count,binary_budget=args.binary_budget,
                inflation_kind=args.inflation_kind,inflation=args.inflation,local_radius=args.local_radius,
                ncycles_completed=len(rmses),diverged_cycle=first_diverged,stable=int(is_stable),
                rmse=float(np.mean(rmses[half:])) if is_stable else None,
                spread=float(np.mean(spreads[half:])) if is_stable else None,
                selection_ms=float(np.mean(select_times[half:])) if is_stable else None,
                unique_sites=float(np.mean(unique_count[half:])) if is_stable else None,
                runtime_s=time.perf_counter()-t0)
            per_seed.append(row)
            with open(out/'per_seed_incremental.csv','w',newline='') as ff:
                wr=csv.DictWriter(ff,fieldnames=list(per_seed[0]));wr.writeheader();wr.writerows(per_seed)
            print('seed=',seed,'method=',method,'RMSE=',row['rmse'],'stable=',is_stable,'sec=',round(row['runtime_s'],1),flush=True)
    def write_csv(path, rows):
        if not rows:return
        with open(path,'w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    write_csv(out/'per_seed.csv',per_seed)
    write_csv(out/'trace.csv',trace)
    summary=[]
    for method in methods:
        v=[r for r in per_seed if r['method']==method]
        good=[r for r in v if r['stable']]
        summary.append(dict(method=method,stable=f"{len(good)}/{len(v)}",
            rmse_mean=float(np.mean([r['rmse'] for r in good])) if good else None,
            rmse_std=float(np.std([r['rmse'] for r in good],ddof=1)) if len(good)>1 else None,
            spread_mean=float(np.mean([r['spread'] for r in good])) if good else None,
            selection_ms=float(np.mean([r['selection_ms'] for r in good])) if good else None,
            unique_sites=float(np.mean([r['unique_sites'] for r in good])) if good else None))
    write_csv(out/'summary.csv',summary)
    (out/'config.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
    if args.save_trace and trace:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9,4.8))
        for method in methods:
            group=[r for r in trace if r['method']==method]
            by_t={}
            for r in group:by_t.setdefault(r['cycle'],[]).append(r['rmse'])
            x=np.array(sorted(by_t)); y=np.array([np.mean(by_t[t]) for t in x])
            if len(x):plt.plot(x,y,label=method,lw=1.1)
        plt.xlabel('Assimilation cycle');plt.ylabel('Analysis RMSE')
        plt.legend(fontsize=7);plt.grid(alpha=.2);plt.tight_layout();plt.savefig(out/'rmse.png',dpi=175);plt.close()
    print('OUTPUT',out.resolve());return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,default=2)
    ap.add_argument('--seed-start',type=int,default=0)
    ap.add_argument('--ncycles',type=int,default=350)
    ap.add_argument('--nspinup',type=int,default=1460)
    ap.add_argument('--anchor-count',type=int,default=8)
    ap.add_argument('--binary-budget',type=int,default=12)
    ap.add_argument('--ensemble-size',type=int,default=16)
    ap.add_argument('--point-noise',choices=['gaussian','logistic'],default='logistic',help='Restored original logistic numerical observation noise')
    ap.add_argument('--point-sigma',type=float,default=0.55,help='Numerical noise Gaussian SD (or logistic scale); also paired-logistic IDA analysis scale')
    ap.add_argument('--binary-sigma',type=float,default=1.0)
    ap.add_argument('--fixed-catalog',type=float,nargs='+',default=list(DEFAULT_FIXED_THRESHOLDS))
    ap.add_argument('--exclude-anchor',action='store_true')
    ap.add_argument('--methods',default='none,fixed_fixed,fixedsite_catalog,catalog_curvature,catalog_logdet,adaptive_curvature,adaptive_logdet,catalog_exacteg')
    ap.add_argument('--inflation-kind',choices=['mult'],default='mult')
    ap.add_argument('--inflation',type=float,default=1.0)
    ap.add_argument('--local-radius',type=float,default=0.0)
    ap.add_argument('--divergence-rmse',type=float,default=100.)
    ap.add_argument('--anchor-layout',choices=['even','random','nested_random'],default='even')
    ap.add_argument('--mc-samples',type=int,default=32)
    ap.add_argument('--exact-limit',type=int,default=0)
    ap.add_argument('--save-trace',action='store_true')
    ap.add_argument('--output',default='results/l96')
    run(ap.parse_args())
