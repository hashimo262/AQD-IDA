#!/usr/bin/env python3
"""SHQG mixed numerical and binary observations with forecast-based query selection."""
from __future__ import annotations
import argparse, json, math, os, platform, sys, time, traceback, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from shqg_revised_core import (site_pool, get_ensemble_values, candidate_table,
    choose_queries, make_mixed_terms, analysis_coefficients)


def imports():
    # Local import lets --help work without SHQG-only dependencies.
    from shqg_aqd_ida import (SHQG, Config, Ensemble, QueryBatch, fixed_locations,
        get_uv_arrays, obs_values_ens_from_phy, obs_values_from_phy,
        ensemble_mean_X_q, tree_from_flat_q, physical_rmse, phy_mean)
    from dajax.models.shqg import PhyState
    import jax
    return locals()


def q_empty(QueryBatch):
    return QueryBatch(*[np.empty(0,dtype=int) for _ in range(4)],
                      np.empty(0,dtype=float),'none')


def q_rows(rows, QueryBatch, name):
    if not len(rows):return q_empty(QueryBatch)
    rows=np.asarray(rows)
    return QueryBatch(*[rows[:,i].astype(int) for i in range(4)],
                      rows[:,4].astype(float),name)


def do_analysis(state_f, phy_f, anchors, point_y, queries, signs,
                args, functions):
    ens_point=functions['obs_values_ens_from_phy'](phy_f,anchors)
    ens_binary=functions['obs_values_ens_from_phy'](phy_f,queries)
    Y,c=make_mixed_terms(ens_point,point_y,args.point_scale,
                         ens_binary,queries.thresholds,signs,args.binary_scale)
    w,Transform,info=analysis_coefficients(Y,c,args.inflation,args.newton_iter,args.grad_tol,
                                           getattr(args,'newton_gap_tol',1e-12))
    mean,X,shape=functions['ensemble_mean_X_q'](state_f)
    K=shape[0]
    mean_a=mean+X@w
    members=mean_a[None,:]+math.sqrt(K-1)*(X@Transform).T
    members+=mean_a[None,:]-members.mean(axis=0,keepdims=True)
    if not np.isfinite(members).all():raise FloatingPointError('Nonfinite updated ensemble')
    return functions['tree_from_flat_q'](members,shape),info


def gc_taper(distance_km, radius_km):
    """Gaspari-Cohn taper; support extends to 2*radius_km."""
    if radius_km <= 0:
        raise ValueError('positive localization radius required')
    r=np.asarray(distance_km,dtype=float)/radius_km
    out=np.zeros_like(r)
    q=(r>=0)&(r<=1)
    x=r[q]
    out[q]=1-5*x*x/3+5*x**3/8+x**4/2-x**5/4
    q=(r>1)&(r<2)
    x=r[q]
    out[q]=4-5*x+5*x*x/3+5*x**3/8-x**4/2+x**5/12-2/(3*x)
    return np.clip(out,0,1)


def great_circle_km(lat_a,lon_a,lat_b,lon_b):
    """Great-circle distances, all coordinates in degrees."""
    a=np.deg2rad(np.asarray(lat_a,dtype=float))
    b=np.deg2rad(np.asarray(lat_b,dtype=float))
    dl=np.deg2rad(np.asarray(lon_b,dtype=float)-np.asarray(lon_a,dtype=float))
    h=np.sin((a-b)/2)**2 + np.cos(a)*np.cos(b)*np.sin(dl/2)**2
    return 2*6371.*np.arcsin(np.sqrt(np.clip(h,0,1)))


def _tile_blends(nlat,nlon,tile_lat,tile_lon):
    """Overlapping continuous weights for coarse local patches; sum exactly to 1."""
    if nlat%tile_lat or nlon%tile_lon:
        raise ValueError('Tile dimensions must divide the SHQG latitude/longitude grid')
    la_centers=np.arange(tile_lat/2-.5,nlat,tile_lat)
    lo_centers=np.arange(tile_lon/2-.5,nlon,tile_lon)
    la_w=np.maximum(0.,1.-np.abs(np.arange(nlat)[None,:]-la_centers[:,None])/tile_lat)
    d=(np.arange(nlon)[None,:]-lo_centers[:,None]+nlon/2)%nlon-nlon/2
    lo_w=np.maximum(0.,1.-np.abs(d)/tile_lon)
    assert np.all(la_w.sum(axis=0)>0) and np.all(lo_w.sum(axis=0)>0)
    la_w/=la_w.sum(axis=0)[None,:]
    lo_w/=lo_w.sum(axis=0)[None,:]
    return [(float(lat),float(lon), i,j, la_w[i],lo_w[j])
            for i,lat in enumerate(la_centers) for j,lon in enumerate(lo_centers)]


def local_physical_analysis(state_f,phy_f,anchors,point_y,queries,signs,
                            args,functions,ensemble,ens_param,nature):
    """SHQG patch-localized IDA: per-patch logistic MAP + wind-increment projection.

    Both observation-space normalized anomalies Y and innovations c are tapered,
    exactly as in Duc et al. (2026), Eq. (29), at each coarse spatial patch.
    Local transforms are blended smoothly before reconstructing a spectral PV
    increment via the model's phy2mod. This is a patch approximation, not a
    claim of identical outputs to the grid-point LIDA implementation.
    """
    ens_point=functions['obs_values_ens_from_phy'](phy_f,anchors)
    ens_binary=functions['obs_values_ens_from_phy'](phy_f,queries)
    Y,c=make_mixed_terms(ens_point,point_y,args.point_scale,
                         ens_binary,queries.thresholds,signs,args.binary_scale)
    u,v=functions['get_uv_arrays'](phy_f)
    K,nlev,nlat,nlon=u.shape
    latitudes=np.asarray(nature.transformer.lat)
    longitudes=np.asarray(nature.transformer.lon)
    # Longitude indices cross 360/0; interpolate on an unwrapped circle.
    unwrapped_lon=np.rad2deg(np.unwrap(np.deg2rad(longitudes)))
    obs_lat=np.r_[anchors.lat,anchors.lat,queries.lat].astype(int)
    obs_lon=np.r_[anchors.lon,anchors.lon,queries.lon].astype(int)
    assert len(obs_lat)==len(c)
    blends=_tile_blends(nlat,nlon,args.local_tile_lat,args.local_tile_lon)
    inc_u=np.zeros_like(u,dtype=np.float64)
    inc_v=np.zeros_like(v,dtype=np.float64)
    backtracks=0;worst_gap=0.; maxiter=0;stops={}
    scale=np.sqrt(K-1)
    for center_la,center_lo,ilat,ilon,wla,wlo in blends:
        # latitude centers may not coincide exactly with Gaussian grid latitude
        lat_center=np.interp(center_la,np.arange(nlat),latitudes)
        lon_center=np.interp(center_lo,np.arange(nlon),unwrapped_lon)%360.
        rho=gc_taper(great_circle_km(lat_center,lon_center,
                    latitudes[obs_lat],longitudes[obs_lon]),args.localization_radius_km)
        active=rho>1e-12
        # local IDA requires both Y_i and d_i/c_i scaled by rho_i
        w,T,stats=analysis_coefficients(Y[active]*rho[active,None],c[active]*rho[active],
                         args.inflation,args.newton_iter,args.grad_tol,args.newton_gap_tol)
        backtracks+=stats['backtracks'];worst_gap=max(worst_gap,stats['gap_upper'])
        maxiter=max(maxiter,stats['iterations']);reason=stats['stop_reason'];stops[reason]=stops.get(reason,0)+1
        ila=np.flatnonzero(wla>0);ilo=np.flatnonzero(wlo>0)
        weights=wla[ila,None]*wlo[None,ilo]
        for values,increments in ((u,inc_u),(v,inc_v)):
            block=values[:,:,ila[:,None],ilo[None,:]]
            mean=block.mean(axis=0)
            A=(block-mean[None])/scale
            mean_a=mean+np.einsum('klij,k->lij',A,w,optimize=True)
            members=mean_a[None]+scale*np.einsum('klij,km->mlij',A,T,optimize=True)
            members+=mean_a[None]-members.mean(axis=0,keepdims=True)
            increments[:,:,ila[:,None],ilo[None,:]]+=(members-block)*weights[None,None]
    if not np.isfinite(inc_u).all() or not np.isfinite(inc_v).all():
        raise FloatingPointError('Nonfinite localized wind increments')
    phy_delta=functions['PhyState'](u=functions['jax'].numpy.asarray(inc_u),
                                     v=functions['jax'].numpy.asarray(inc_v))
    # SHQG's phy2mod expects physical *increments* and a reference forecast.
    state_a=ensemble.phy2mod(phy_delta,state_f,ens_param)
    if not np.isfinite(np.asarray(state_a.q)).all():
        raise FloatingPointError('Nonfinite projected localized PV ensemble')
    return state_a, dict(iterations=maxiter,backtracks=backtracks,
                         gap_upper=worst_gap,stop_reason='tile_local:' + ','.join(sorted(stops)))


def sample_panel(phy_f,args,seed,cycle):
    all_sites=site_pool(phy_f,args.lat_stride,args.lon_stride,args.nlev)
    # Critical fairness: use the same site panel for every fixed-threshold selection method.
    # Candidate cap counts queries, so divide by largest number of thresholds.
    catalog_n = args.catalog_grid.shape[-1] if getattr(args, "catalog_grid", None) is not None else len(args.fixed_catalog)
    cap_sites = args.panel_size if getattr(args, "panel_size", None) is not None else max(1,args.max_candidates//max(catalog_n,len(args.quantiles)))
    if len(all_sites)>cap_sites:
        raise ValueError('All candidate targets must be evaluated; increase --max-candidates/--panel-size')
    return all_sites


def fixed_panel(phy_f,args,seed,cycle,f):
    """Fixed subset of the same strided catalogue, no forecast-based selection."""
    pool=sample_panel(phy_f,args,seed,cycle)
    positions=np.unique(pool[:,2:4],axis=0)
    npos=len(positions); layers=args.nlev; B=args.binary_budget
    if B>len(pool):raise ValueError('Budget exceeds full catalogue')
    rows=[]
    # First pass covers all horizontal positions evenly; later passes use other components/levels.
    for i in range(B):
        if B<=npos:
            pos=int(i*npos/B); block=0
        else:
            pos=i%npos; block=i//npos
        la,lo=positions[pos]; c=(pos+block)%(2*layers)
        if B in (32,64):
            assert npos==128 and layers==3
            # Keep the original horizontal position and level. Each group
            # of four positions uses one wind, alternating between groups.
            wind=(pos//4)%2
            c=2*(c//2)+wind
        rows.append((c%2,c//2,la,lo,0.))
    return q_rows(rows,f['QueryBatch'],'fixed_panel')

def choose(method, phy_f, state_f, args, seed, cycle, f, nature=None):
    qb=f['QueryBatch']
    if method=='point_only' or args.binary_budget==0:
        return q_empty(qb),np.empty(0,dtype=int),0,{ }
    if method=='fixed_threshold':
        q=fixed_panel(phy_f,args,seed,cycle,f)
        q.thresholds[:]=args.fixed_reference
        return q,np.zeros(len(q.thresholds),dtype=int),len(q.thresholds),{}
    if method=='median_threshold':
        q=f['fixed_locations'](phy_f,args.binary_budget,threshold=0.)
        values=f['obs_values_ens_from_phy'](phy_f,q)
        q.thresholds[:]=np.median(values,axis=0)
        return q,np.zeros(len(q.thresholds),dtype=int),len(q.thresholds),{}
    if method in ('catalog_fixedsite','fixedsite_a_ind','fixedsite_a_joint','fixedsite_d'):
        fixed=fixed_panel(phy_f,args,seed,cycle,f)
        sites=np.column_stack([fixed.var,fixed.lev,fixed.lat,fixed.lon]).astype(int)
        setting='catalog';criteria='curvature' if method=='catalog_fixedsite' else method.split('_',1)[1]
    else:
        sites=sample_panel(phy_f,args,seed,cycle)
        if method.startswith('catalog_'):
            setting='catalog';criteria=method.split('_',1)[1]
        elif method.startswith('legacy_'):
            setting='legacy';criteria=method.split('_',1)[1]
        elif method.startswith('adaptive_'):
            setting='forecast_quantile';criteria=method.split('_',1)[1]
        else:raise ValueError('Unknown method '+method)
    th=(args.fixed_catalog if setting=='catalog' else
        getattr(args, "legacy_fixed_catalog", [-4.,-2.,0.,2.,4.]) if setting=='legacy' else args.quantiles)
    grid=getattr(args, "catalog_grid", None) if setting=='catalog' else None
    rows, values, variant=candidate_table(phy_f,sites,th,args.binary_scale,
                   setting='forecast_quantile' if setting=='forecast_quantile' else 'catalog',
                   threshold_grid=grid)
    _,X,_=f['ensemble_mean_X_q'](state_f)
    rng=np.random.default_rng(np.random.SeedSequence([seed,cycle,88283]))
    wind_X=None
    if criteria=='eg_wind':
        # Use the actual forecast physical wind ensemble. Physical RMSE is
        # sqrt((mean((u-u_true)^2)+mean((v-v_true)^2))/2), with no latitude weights.
        u,v=f['get_uv_arrays'](phy_f)
        K=u.shape[0]
        if v.shape!=u.shape or K!=X.shape[1]:
            raise ValueError('Unexpected wind ensemble dimensions')
        wind=np.concatenate((u.reshape(K,-1),v.reshape(K,-1)),axis=1)
        wind_X=((wind-wind.mean(axis=0,keepdims=True))/math.sqrt(K-1)).T
    if criteria in ('a_ind','a_joint','d'):
        from aqd_design import select as select_aqd, gram
        _,groups=np.unique(rows[:,:4].astype(int),axis=0,return_inverse=True)
        local=None; G=None
        u,v=f['get_uv_arrays'](phy_f); K,nlev,nlat,nlon=u.shape
        if args.localization_radius_km>0:
            # Same analysis centers and taper as local_physical_analysis.
            # Local loss: the physical u/v variables in each patch footprint
            # (blend-weighted patch support); equal beta. See README for overlap.
            if nature is None:raise ValueError('nature required for local selection')
            lat=np.asarray(nature.transformer.lat); lon=np.asarray(nature.transformer.lon)
            ulon=np.rad2deg(np.unwrap(np.deg2rad(lon)))
            def local_terms():
                for cla,clo,_,_,wla,wlo in _tile_blends(nlat,nlon,args.local_tile_lat,args.local_tile_lon):
                    c_lat=np.interp(cla,np.arange(nlat),lat)
                    c_lon=np.interp(clo,np.arange(nlon),ulon)%360.
                    rho=gc_taper(great_circle_km(c_lat,c_lon,lat[rows[:,2].astype(int)],lon[rows[:,3].astype(int)]),args.localization_radius_km)
                    rho=np.where(rho>1e-12,rho,0.)
                    G_j=None
                    if criteria!='d' and np.any(rho>0):
                        ila=np.flatnonzero(wla>0); ilo=np.flatnonzero(wlo>0)
                        # Partition-of-unity weights: each physical grid component counted once
                        # across the overlapping patch losses (before spectral projection).
                        sw=np.sqrt(wla[ila,None]*wlo[None,ilo])
                        block=np.concatenate([(a[:,:,ila[:,None],ilo[None,:]]*sw[None,None,:,:]).reshape(K,-1) for a in (u,v)],axis=1)
                        G_j=gram(block)
                    yield rho,G_j,1.
            local=local_terms()
        elif criteria!='d':
            if args.a_loss=='wind':
                G=gram(np.concatenate([u.reshape(K,-1),v.reshape(K,-1)],axis=1))
            else:G=(K-1)*(np.asarray(X,dtype=float).T@np.asarray(X,dtype=float))
        select=select_aqd(criteria,values,rows[:,4],args.binary_scale,groups,args.binary_budget,
                          rng=rng,loss_gram=G,locals_=local,samples=args.mc_samples,
                          exact_limit=args.exact_limit,one_per_target=not args.allow_multiple_per_site)
    else:
        select=choose_queries(criteria,rows,values,X,args.binary_scale,
                              args.binary_budget,rng,one_per_site=not args.allow_multiple_per_site,
                              wind_X=wind_X)
    if len(select)<args.binary_budget:
        raise RuntimeError(f'Only {len(select)} of {args.binary_budget} queries selected; expand candidate panel')
    # Explicit coverage check of all candidate sites; not just balanced selected outcomes.
    p1=sigmoid_probs=(1./(1.+np.exp(-np.clip((values-rows[:,4][None,:])/args.binary_scale,-700,700)))).mean(axis=0)
    sites_n=len(sites); nvariant=grid.shape[-1] if grid is not None else len(th)
    valid=((p1>=.2)&(p1<=.8)).reshape(sites_n,nvariant).any(axis=1)
    details={'candidate_coverage_02_08':float(np.mean(valid)),
             'selected_pred_prob_balanced':float(np.mean((p1[select]>=.2)&(p1[select]<=.8))),
             'selected_pred_prob_mean':float(np.mean(p1[select])),
             'selected_theta_min':float(np.min(rows[select,4])),
             'selected_theta_max':float(np.max(rows[select,4])),
             'selected_theta_median':float(np.median(rows[select,4]))}
    return q_rows(rows[select],qb,method), variant[select],len(rows),details


def nested_unique_point_sites(phy_f, count, seed, QueryBatch):
    """Fixed per-seed, nested, unique 3-D grid-point network; one of u/v per site.

    A deterministic permutation of all (level,lat,lon) is reused for each
    coverage. Selecting the first `count` locations guarantees nesting, and
    the component assigned to any selected site does not change with coverage.
    This is different from the legacy fixed_locations grid layout.
    """
    u, _ = get_ensemble_uv_shape(phy_f)
    nlev,nlat,nlon = u
    total=nlev*nlat*nlon
    if not (0 <= count <= total):
        raise ValueError(f'point-count must be within 0..{total} for nested_unique')
    rng=np.random.default_rng(np.random.SeedSequence([int(seed), 20261113, 77139]))
    order=rng.permutation(total)[:count]
    # A deterministic component assignment for *all* sites, independent of count.
    components=rng.integers(0,2,size=total)
    lev, lat, lon=np.unravel_index(order,(nlev,nlat,nlon))
    rows=np.column_stack((components[order],lev,lat,lon,np.zeros(count)))
    return q_rows(rows, QueryBatch, 'nested_unique_numeric')


def get_ensemble_uv_shape(phy_f):
    import numpy as _np
    shape=_np.shape(phy_f.u)
    if len(shape)!=4: raise ValueError('Expected physical SHQG u shape (K,levels,lat,lon)')
    return shape[1:],shape[0]


def grid_noise(seed,cycle,dimensions,maxvariants,scale):
    rng=np.random.default_rng(np.random.SeedSequence([seed,cycle,220003]))
    return rng.logistic(scale=scale,size=(2,*dimensions,maxvariants))


def run_one(method,seed,args,nature,ensemble,param,functions,outdir):
    jax=functions['jax']
    key=jax.random.PRNGKey(seed)
    key,k0,k1,k2=jax.random.split(key,4)
    ens_param=ensemble.random_param(k0,param,noise_scale=0.0)
    truth=nature.default_state(param)
    truth=nature.random_state(k1,param,truth,noise_scale=args.truth_noise)
    if args.spinup_steps:truth,_=nature.integrate(truth,param,args.spinup_steps)
    ens=ensemble.random_state(k2,ens_param,truth,noise_scale=args.init_noise)
    anchor=None; trace=[]; filename=outdir/f'trace_{method}_seed{seed}.csv'
    for cycle in range(args.cycles):
        truth,_=nature.integrate(truth,param,args.dawindow)
        ens_f,_=ensemble.integrate(ens,ens_param,args.dawindow)
        phy_true=nature.mod2phy(truth,param)
        phy_f=ensemble.mod2phy(ens_f,ens_param)
        if anchor is None:
            anchor=(nested_unique_point_sites(phy_f,args.point_count,seed,functions['QueryBatch'])
                    if args.point_layout=='nested_unique' else
                    functions['fixed_locations'](phy_f,args.point_count,threshold=0.)) if args.point_count else q_empty(functions['QueryBatch'])
        ya_true=functions['obs_values_from_phy'](phy_true,anchor)
        # Seed+cycle keyed: same observation errors across methods, regardless of
        # query-selection random-number consumption, and independent point/binary channels.
        rng_p=np.random.default_rng(np.random.SeedSequence([seed,cycle,110001]))
        point_y=ya_true+rng_p.logistic(scale=args.point_scale,size=len(ya_true))
        begin=time.perf_counter()
        q,variants,candidates,details=choose(method,phy_f,ens_f,args,seed,cycle,functions,nature)
        select_ms=(time.perf_counter()-begin)*1000.
        if len(q.thresholds):
            _,nlev,nlat,nlon=functions['get_uv_arrays'](phy_f)[0].shape
            # Fair counterfactual comparisons: one shared noisy physical wind
            # measurement per site/cycle, regardless of which fixed threshold
            # a method chooses. Independent additional queries at the same
            # site are permitted only under the original per-variant noise rule.
            if args.allow_multiple_per_site:
                nslots=max(len(args.fixed_catalog),len(args.quantiles),
                           args.catalog_grid.shape[-1] if getattr(args, 'catalog_grid', None) is not None else 0,
                           len(getattr(args, 'legacy_fixed_catalog', [-4.,-2.,0.,2.,4.])))
                noise=grid_noise(seed,cycle,(nlev,nlat,nlon),nslots,args.binary_scale)
                errors=noise[q.var,q.lev,q.lat,q.lon,variants]
            else:
                noise=grid_noise(seed,cycle,(nlev,nlat,nlon),1,args.binary_scale)
                errors=noise[q.var,q.lev,q.lat,q.lon,0]
            obs_true=functions['obs_values_from_phy'](phy_true,q)
            signs=np.where(obs_true+errors>=q.thresholds,1.,-1.)
        else:signs=np.empty(0,dtype=float)
        if getattr(args,"localization_radius_km",0.)>0:
            ens,st=local_physical_analysis(ens_f,phy_f,anchor,point_y,q,signs,
                                      args,functions,ensemble,ens_param,nature)
        else:
            ens,st=do_analysis(ens_f,phy_f,anchor,point_y,q,signs,args,functions)
        physical=ensemble.mod2phy(ens,ens_param)
        analysis_rmse=functions['physical_rmse'](functions['phy_mean'](physical),phy_true)
        f_rmse=functions['physical_rmse'](functions['phy_mean'](phy_f),phy_true)
        _ua,_va=functions['get_uv_arrays'](physical)
        _uf,_vf=functions['get_uv_arrays'](phy_f)
        analysis_spread=float(np.sqrt(.5*(np.var(_ua,axis=0,ddof=1).mean()+np.var(_va,axis=0,ddof=1).mean())))
        forecast_spread=float(np.sqrt(.5*(np.var(_uf,axis=0,ddof=1).mean()+np.var(_vf,axis=0,ddof=1).mean())))
        if not np.isfinite(analysis_rmse) or analysis_rmse>args.divergence_rmse:
            raise FloatingPointError(f'Analysis diverged at cycle {cycle}: RMSE {analysis_rmse}')
        trace.append(dict(seed=seed,method=method,cycle=cycle,analysis_rmse=analysis_rmse,
                          forecast_rmse=f_rmse,analysis_spread=analysis_spread,forecast_spread=forecast_spread,selection_ms=select_ms,
                          n_binary=len(q.thresholds),candidate_count=candidates,
                          unique_sites=len(set(zip(q.var,q.lev,q.lat,q.lon))),
                          positive_rate=float(np.mean(signs>0)) if len(signs) else np.nan,
                          newton_iter=st['iterations'],newton_backtracks=st['backtracks'],
                          newton_gap_upper=st['gap_upper'],newton_stop_reason=st['stop_reason'],
                          n_u=int(np.sum(q.var==0)),n_v=int(np.sum(q.var==1)), **details))
        if (cycle+1)%args.checkpoint_every==0 or cycle+1==args.cycles:
            tmp=filename.with_suffix('.csv.tmp')
            pd.DataFrame(trace).to_csv(tmp,index=False)
            tmp.replace(filename)
            print(f'  {method} seed={seed}: {cycle+1}/{args.cycles} RMSE={analysis_rmse:.6g}',flush=True)
    cut=args.cycles//2
    last=pd.DataFrame(trace).iloc[cut:]
    return dict(method=method,seed=seed,stable=1,cycles_completed=args.cycles,
                analysis_rmse=float(last.analysis_rmse.mean()),
                forecast_rmse=float(last.forecast_rmse.mean()),
                analysis_spread=float(last.analysis_spread.mean()),
                forecast_spread=float(last.forecast_spread.mean()),
                selection_ms=float(last.selection_ms.mean()),
                unique_sites=float(last.unique_sites.mean()),
                mean_newton_backtracks=float(last.newton_backtracks.mean()),
                error='')


def output_summary(rows,out):
    df=pd.DataFrame(rows)
    df.to_csv(out/'per_seed.csv',index=False)
    summary=[]
    for method,g in df.groupby('method',sort=False):
        v=g[g.stable==1]
        all_complete=(len(v)==len(g))
        summary.append(dict(method=method,complete=f'{len(v)}/{len(g)}',
            rmse_all_complete=float(v.analysis_rmse.mean()) if all_complete else np.nan,
            rmse_complete_subset=float(v.analysis_rmse.mean()) if len(v) else np.nan,
            rmse_sd_complete_subset=float(v.analysis_rmse.std(ddof=1)) if len(v)>1 else np.nan,
            selection_ms=float(v.selection_ms.mean()) if len(v) else np.nan))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--mc-samples',type=int,default=32)
    pa.add_argument('--exact-limit',type=int,default=0)
    pa.add_argument('--a-loss',choices=['spectral','wind'],default='wind')
    pa.add_argument('--cycles',type=int,default=3650)
    pa.add_argument('--spinup-steps',type=int,default=1460)
    pa.add_argument('--dawindow',type=int,default=1)
    pa.add_argument('--seeds',type=int,default=5)
    pa.add_argument('--seed-start',type=int,default=0)
    pa.add_argument('--methods',default='point_only,catalog_curvature,catalog_logdet,adaptive_curvature')
    pa.add_argument('--nmember',type=int,default=50)
    pa.add_argument('--binary-budget',type=int,default=128)
    pa.add_argument('--point-count',type=int,default=128)
    pa.add_argument('--point-layout',choices=['legacy','nested_unique'],default='legacy',
                    help='nested_unique: unique spatial grid points, held fixed over time, nested across coverages')
    pa.add_argument('--binary-scale',type=float,default=2.2053)
    pa.add_argument('--point-scale',type=float,default=2.2053)
    pa.add_argument('--inflation',type=float,default=1.02)
    pa.add_argument('--localization-radius-km',type=float,default=0.,
                    help='0=global IDA; >0 uses Gaspari-Cohn localization in local physical-wind tiles')
    pa.add_argument('--local-tile-lat',type=int,default=8,
                    help='Tile-center spacing in latitude index (1=gridpoint LIDA)')
    pa.add_argument('--local-tile-lon',type=int,default=8,
                    help='Tile-center spacing in longitude index (1=gridpoint LIDA)')
    pa.add_argument('--fixed-reference',type=float,default=2.)
    pa.add_argument('--fixed-catalog',type=float,nargs='+',default=[-4.,-2.,0.,2.,4.],
                    help='Legacy globally constant catalog; used only if --catalog-file is not supplied')
    pa.add_argument('--legacy-fixed-catalog',type=float,nargs='+',default=[-4.,-2.,0.,2.,4.])
    pa.add_argument('--catalog-file',type=str,default='',
                    help='Frozen pre-specified thresholds per component/site NPZ; no forecast quantiles required')
    pa.add_argument('--panel-size',type=int,default=None,
                    help='Number of shared site candidates, independent of catalog size; set for fair comparisons')
    pa.add_argument('--quantiles',type=float,nargs='+',default=[.25,.50,.75])
    pa.add_argument('--allow-multiple-per-site',action='store_true',
                    help='Independent binary acquisition at repeated sites; not a shared measured value')
    pa.add_argument('--T',type=int,default=21);pa.add_argument('--Tgrid',type=int,default=31)
    pa.add_argument('--nlev',type=int,default=3);pa.add_argument('--dt',type=float,default=21600.)
    pa.add_argument('--lat-stride',type=int,default=4);pa.add_argument('--lon-stride',type=int,default=4)
    pa.add_argument('--max-candidates',type=int,default=2000)
    pa.add_argument('--init-noise',type=float,default=1e-6)
    pa.add_argument('--truth-noise',type=float,default=1e-7)
    pa.add_argument('--newton-iter',type=int,default=30)
    pa.add_argument('--grad-tol',type=float,default=1e-7)
    pa.add_argument('--newton-gap-tol',type=float,default=1e-12,
                    help='Rigorous objective-suboptimality upper bound, used ONLY on stalled Newton steps')
    pa.add_argument('--resume-complete',action='store_true',
                    help='Skip previously completed and verified method/seed traces, rerun incomplete pairs')
    pa.add_argument('--divergence-rmse',type=float,default=100.)
    pa.add_argument('--checkpoint-every',type=int,default=20)
    pa.add_argument('--output',default='results/shqg_mixed')
    args=pa.parse_args()
    if args.point_count < 0:pa.error('point-count must be >= 0')
    if args.point_layout=='nested_unique' and args.point_count>args.nlev*(args.Tgrid+1)*(2*args.Tgrid+2):
        pa.error('point-count exceeds number of unique 3-D physical grid points')
    if args.localization_radius_km<0 or not np.isfinite(args.localization_radius_km):
        pa.error('localization radius must be >= 0')
    if (args.Tgrid+1)%args.local_tile_lat or (2*args.Tgrid+2)%args.local_tile_lon:
        pa.error('local tile strides must divide the physical SHQG grid')
    if args.local_tile_lat<1 or args.local_tile_lon<1:
        pa.error('local tile strides must be positive')
    if args.newton_gap_tol < 0 or not np.isfinite(args.newton_gap_tol):
        pa.error('--newton-gap-tol must be finite and nonnegative')
    if not args.fixed_catalog or any(not np.isfinite(x) for x in args.fixed_catalog):
        pa.error('--fixed-catalog must contain finite values')
    if any(x<=0 or x>=1 for x in args.quantiles):pa.error('--quantiles must lie in (0,1)')
    args.catalog_grid=None
    args.catalog_sha256=''
    if args.catalog_file:
        from shqg_catalog import load_catalog
        catalog_path=Path(args.catalog_file).resolve()
        args.catalog_grid,args.catalog_info=load_catalog(catalog_path)
        args.catalog_sha256=hashlib.sha256(catalog_path.read_bytes()).hexdigest()
        if args.catalog_grid.shape[1]!=args.nlev:
            pa.error('Fixed catalog level count differs from SHQG --nlev')
        for field, current in (('T',args.T),('Tgrid',args.Tgrid),('nlev',args.nlev),('dt',args.dt)):
            if field in args.catalog_info and args.catalog_info[field] != current:
                pa.error(f'Fixed catalog {field} does not match SHQG evaluation settings')
        eval_seeds=set(range(args.seed_start,args.seed_start+args.seeds))
        if eval_seeds.intersection(args.catalog_info.get('calibration_seeds',[])) or eval_seeds.intersection(args.catalog_info.get('validation_seeds',[])):
            pa.error('Catalog metadata lists seeds overlapping evaluation seeds')
    if args.panel_size is not None and args.panel_size < args.binary_budget:
        pa.error('--panel-size must be >= --binary-budget')
    catalog_size=args.catalog_grid.shape[-1] if args.catalog_grid is not None else len(args.fixed_catalog)
    if args.nmember<2 or args.cycles<2 or args.max_candidates<max(len(args.quantiles),catalog_size,len(args.legacy_fixed_catalog))*args.binary_budget:
        pa.error('Check ensemble size, cycles, and --max-candidates')
    if args.panel_size and args.max_candidates<args.panel_size*max(len(args.quantiles),catalog_size,len(args.legacy_fixed_catalog)):
        pa.error('--max-candidates must fit all variants at --panel-size sites')
    methods=[x.strip() for x in args.methods.split(',') if x.strip()]
    valid={'point_only','fixed_threshold','median_threshold','catalog_fixedsite',
           'legacy_curvature','legacy_logdet','legacy_random',
           'catalog_curvature','catalog_eg_proxy','catalog_eg_wind','catalog_eg_empirical','catalog_eg_gaussian','catalog_logdet','catalog_random',
           'adaptive_curvature','adaptive_eg_proxy','adaptive_eg_empirical','adaptive_eg_gaussian','adaptive_logdet','adaptive_random'}
    valid.update(prefix+rule for prefix in ('catalog_','fixedsite_','adaptive_') for rule in ('a_ind','a_joint','d'))
    if any(x not in valid for x in methods):pa.error(f'Unknown method(s); valid: {sorted(valid)}')
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    catalog_array=args.catalog_grid
    args.catalog_grid=None  # Keep possibly large fixed grid out of config.json.
    manifest=dict(vars(args),methods_list=methods,version='AQD_SHQG_SECTION3_WIND_V1',
        python=platform.python_version(),numpy=np.__version__,
        caveat='The objective-gap certificate is accepted only if Newton stalls. '
               'Completed traces may be retained from the matching previous solver release.')
    existing_records={}
    previous_config=out/'config.json'
    previous_per_seed=out/'per_seed.csv'
    if args.resume_complete:
        if not previous_config.is_file() or not previous_per_seed.is_file():
            pa.error('--resume-complete requires both config.json and per_seed.csv in the output directory')
        old=json.loads(previous_config.read_text(encoding='utf-8'))
        # Check every experimental input, including fixed-catalog digest and method ordering.
        # These are expected to be the SAME as the previous source. Solver gap tolerance
        # and run management flags are the only new configuration parameters.
        exclude={'version','python','numpy','caveat','output','resume_complete',
                 'newton_gap_tol','catalog_grid'}
        mismatches=[key for key in manifest if key not in exclude and key in old
                    and manifest[key]!=old[key]]
        if mismatches:
            pa.error('Refusing to merge incompatible experiments: '+', '.join(mismatches))
        missing=[key for key in manifest if key not in exclude and key not in old]
        if missing:
            pa.error('Original config missing verification fields: '+', '.join(missing))
        # The current per_seed.csv may have been rewritten after a partial
        # recovery. Also consult the immutable full pre-recovery table to
        # retain all originally successful traces after an interruption.
        pre_table=out/'pre_recovery_inputs'/'per_seed.csv'
        record_tables=[pd.read_csv(pre_table)] if pre_table.is_file() else []
        record_tables.append(pd.read_csv(previous_per_seed))
        for _,r in pd.concat(record_tables,ignore_index=True).iterrows():
            m=str(r['method']);seed=int(r['seed']);
            if m not in methods or seed not in range(args.seed_start,args.seed_start+args.seeds):
                continue
            if int(r['stable'])!=1 or int(r['cycles_completed'])!=args.cycles:
                continue
            tfile=out/f'trace_{m}_seed{seed}.csv'
            if not tfile.is_file():continue
            t=pd.read_csv(tfile,usecols=['cycle','analysis_rmse'])
            if len(t)!=args.cycles or not np.array_equal(t.cycle.to_numpy(),np.arange(args.cycles)):
                continue
            if not np.isfinite(t.analysis_rmse).all():continue
            if not np.isclose(float(t.analysis_rmse.iloc[args.cycles//2:].mean()),
                              float(r['analysis_rmse']),rtol=0,atol=1e-10):continue
            existing_records[(m,seed)]={k:(v if pd.notna(v) else '') for k,v in r.to_dict().items()}
        print('Resuming with verified completed method-seed pairs:',len(existing_records),flush=True)
        backup=out/'pre_recovery_inputs';backup.mkdir(exist_ok=True)
        for name in ('config.json','per_seed.csv','summary.csv','paired_summary.csv','paired_vs_point_only.csv'):
            fp=out/name
            if fp.is_file() and not (backup/name).exists():
                import shutil
                shutil.copy2(fp,backup/name)
        (out/'config_before_newton_cert.json').write_text(json.dumps(old,indent=2),encoding='utf-8')
        manifest['resume_provenance']={'previous_version':old.get('version'),
                                       'verified_previous_complete_pairs':len(existing_records),
                                       'note':'Only incomplete pairs are rerun; see pre_recovery_inputs/'}
    else:
        if previous_per_seed.exists():
            pa.error('Output directory already has per_seed.csv; use a new output directory '
                     'or --resume-complete to avoid overwriting results')
    (out/'config.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    args.catalog_grid=catalog_array
    try: f=imports()
    except Exception as ex:
        raise RuntimeError('SHQG model dependencies missing or incompatible. '
                           'Install AQD_IDA/requirements.txt (pyshtools, zarr<3). '
                           'No real SHQG run was executed.') from ex
    config=f['Config'](T=args.T,Tgrid=args.Tgrid,nlev=args.nlev,dt=args.dt)
    param=f['SHQG'].default_param()
    nature=f['SHQG'](config=config,param=param)
    ensemble=f['Ensemble'](f['SHQG'](config=config,param=param),args.nmember,observation=None)
    if args.catalog_grid is not None:
        phy_probe=nature.mod2phy(nature.default_state(param),param)
        grid_shape=np.asarray(phy_probe.u).shape
        if args.catalog_grid.shape[:4] != (2,*grid_shape):
            raise ValueError('Preset fixed catalog dimensions do not match SHQG physical fields')
    records=[]
    for method in methods:
        for seed in range(args.seed_start,args.seed_start+args.seeds):
            if (method,seed) in existing_records:
                r=existing_records[(method,seed)]
                print(f'SKIP verified completed: {method} seed={seed}',flush=True)
            else:
                print(f'Start SHQG {method} seed={seed}',flush=True)
                tracefile=out/f'trace_{method}_seed{seed}.csv'
                # An incomplete historical trace is NOT a resumable SHQG state.
                # It is moved out of the final trace namespace, so failure cannot
                # be accidentally interpreted as a new run's progress.
                if tracefile.exists():
                    preserved=out/'pre_recovery_inputs';preserved.mkdir(exist_ok=True)
                    import shutil
                    if not (preserved/tracefile.name).exists():shutil.move(str(tracefile),str(preserved/tracefile.name))
                    else:tracefile.unlink()
                # Preserve previous error text even if the new run fails too.
                errfile=out/f'ERROR_{method}_seed{seed}.txt'
                if errfile.exists():
                    preserved=out/'pre_recovery_inputs';preserved.mkdir(exist_ok=True)
                    import shutil
                    if not (preserved/errfile.name).exists():shutil.move(str(errfile),str(preserved/errfile.name))
                    else:errfile.unlink()
                try:
                    r=run_one(method,seed,args,nature,ensemble,param,f,out)
                except Exception as exc:
                    # Keep failed/partial seeds in denominator; never hide them.
                    tb=traceback.format_exc()
                    (out/f'ERROR_{method}_seed{seed}.txt').write_text(tb,encoding='utf-8')
                    completed=max(0,len(pd.read_csv(tracefile))) if tracefile.exists() else 0
                    r=dict(method=method,seed=seed,stable=0,cycles_completed=completed,
                           analysis_rmse=np.nan,forecast_rmse=np.nan,
                           selection_ms=np.nan,unique_sites=np.nan,
                           mean_newton_backtracks=np.nan,error=str(exc))
                    print('FAILED:',exc,flush=True)
            records.append(r)
            output_summary(records,out)
    if any(row['stable']==0 for row in records):
        print('At least one run failed; see ERROR_*.txt. No all-seed RMSE claim allowed.',flush=True)
        sys.exit(2)
    print('All requested SHQG model trajectories finished.',flush=True)

if __name__=='__main__':main()
