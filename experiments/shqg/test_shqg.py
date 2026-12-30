"""Numerical and interface tests, never a replacement for SHQG trajectories."""
import sys,time,json,argparse
from pathlib import Path
from dataclasses import dataclass
from types import SimpleNamespace as NS
import numpy as np
from numpy.testing import assert_allclose,assert_array_equal
from scipy.special import expit
import aqd_design as new, aqd_design_reference as old
import run_shqg as launcher
from test_section3_reference import run as test_reference
sys.path.insert(0,str(launcher.SRC/'examples/shqg'))
import shqg_mixed as sh
from shqg_catalog import load_catalog
@dataclass
class QB:
    var:object;lev:object;lat:object;lon:object;thresholds:object;name:str

def fixtures(K=20,B=128):
    rng=np.random.default_rng(19); u=rng.normal(6,5,(K,3,32,64));v=rng.normal(0,5,u.shape)
    phy=NS(u=u,v=v)
    f={'QueryBatch':QB,'ensemble_mean_X_q':lambda _: (None,np.zeros((3,K)),None),'get_uv_arrays':lambda p:(p.u,p.v)}
    nature=NS(transformer=NS(lat=np.linspace(-86,86,32),lon=np.arange(64)*360/64))
    grid,_=load_catalog(launcher.CAT)
    args=NS(binary_budget=B,lat_stride=4,lon_stride=4,nlev=3,panel_size=768,max_candidates=6912,catalog_grid=grid,fixed_catalog=[-4.,-2.,0.,2.,4.],quantiles=[.25,.5,.75],binary_scale=2.2053,allow_multiple_per_site=False,localization_radius_km=0.,a_loss='wind',mc_samples=32,exact_limit=0,local_tile_lat=8,local_tile_lon=8,fixed_reference=0.)
    return phy,f,nature,args

def run():
    test_reference()
    rng=np.random.default_rng(932)
    for K in [7,20,50]:
        x=rng.normal(size=(K,12));groups=np.repeat(np.arange(12),5);th=np.tile([-10.,-2.,0.,2.,10.],12);V=x[:,groups];G=old.gram(x)
        z=(V-th)/.7
        for selected in [[],[0],[1,10,17]]:
            for limit in [0,4]:
                a=new.a_gains(z,G,selected,np.arange(len(th)),np.random.default_rng(8),32,limit)
                b=old.a_gains(z,G,selected,np.arange(len(th)),np.random.default_rng(8),32,limit)
                assert_allclose(a,b,atol=1e-13,rtol=1e-11)
        local=[(rng.choice([0.,.1,.6,1.],len(th)),old.gram(x[:,j:j+2]),1.) for j in range(4)]
        for locals_ in [None,local]:
            for method in ['a_ind','a_joint','d']:
                args=dict(loss_gram=G,locals_=locals_,samples=32)
                a=new.select(method,V,th,.7,groups,6,rng=np.random.default_rng(7),**args)
                b=old.select(method,V,th,.7,groups,6,rng=np.random.default_rng(7),**args)
                assert_array_equal(a,b)
    print('PASS blocked float64 A gains / greedy selections against original MC and exact enumeration',flush=True)
    phy,f,nature,a=fixtures(B=128)
    pool=set(map(tuple,sh.sample_panel(phy,a,0,0)))
    assert len(pool)==768
    fixed=sh.fixed_panel(phy,a,0,0,f)
    fp=set(zip(fixed.var,fixed.lev,fixed.lat,fixed.lon));assert len(fp)==128 and fp<=pool
    for radius in [0.,4000.]:
        a.localization_radius_km=radius
        for method in ['point_only','fixed_threshold','fixedsite_d','catalog_a_ind','catalog_d']:
            q,_,c,_=sh.choose(method,phy,None,a,0,0,f,nature)
            sites=set(zip(q.var,q.lev,q.lat,q.lon));assert sites<=pool
            assert len(sites)==(0 if method=='point_only' else 128)
            if method in ['fixed_threshold','fixedsite_d']:assert sites==fp
            if method.startswith('catalog_'):assert c==6912
            if len(sites):assert all(t in a.catalog_grid[i,l,la,lo] for i,l,la,lo,t in zip(q.var,q.lev,q.lat,q.lon,q.thresholds))
    # Patch weights form a partition of unity; constant common member mean difference has same total norm.
    w=np.zeros((32,64))
    for _,_,_,_,wl,wo in sh._tile_blends(32,64,8,8):w+=wl[:,None]*wo[None,:]
    assert_allclose(w,1.,atol=2e-15)
    for c,n in launcher.COVERAGES.items():
        q=sh.nested_unique_point_sites(phy,n,0,QB);assert len(set(zip(q.lev,q.lat,q.lon)))==n
    print('PASS full 6912 candidates, fixed-panel subset, threshold membership, B=128, numeric network, patch weights',flush=True)
    print('NOTE: no SHQG dynamics executed by these tests.',flush=True)

def bench(mode,B):
    K=50 if mode=='global' else 20
    phy,f,nature,a=fixtures(K,B);a.localization_radius_km=0. if mode=='global' else 4000.
    begin=time.perf_counter();q,_,c,_=sh.choose('catalog_a_joint',phy,None,a,0,0,f,nature);t=time.perf_counter()-begin
    assert len(q.thresholds)==B and c==6912
    print(f'SYNTHETIC benchmark mode={mode} Ne={K} B={B} candidates={c} MC=32 selection_s={t:.6f}; not physical SHQG forecast',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bench',choices=['global','local']);p.add_argument('--budget',type=int,default=8);a=p.parse_args()
    if a.bench:bench(a.bench,a.budget)
    else:run()
