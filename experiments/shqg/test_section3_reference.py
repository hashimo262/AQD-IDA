"""Executable mathematical and adapter regression tests (no full climate run)."""
import sys
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from numpy.testing import assert_allclose, assert_array_equal
from aqd_design import gram, a_utility, a_gains, select, conditional_gains
from aqd_dependent import CopulaDesign, rect


def run():
    rng=np.random.default_rng(17)
    K=7; E=rng.normal(size=(K,4)); groups=np.repeat(np.arange(4),3)
    th=np.tile([-1.,0.,1.],4); V=E[:,groups]; z=(V-th)/.8; G=gram(E)
    S=[0,5]; ids=[6,7,10]
    a=a_gains(z,G,S,ids,rng,exact_limit=3)
    assert_allclose(a,[a_utility(z,G,S+[q])-a_utility(z,G,S) for q in ids],atol=1e-13)
    # Direct posterior covariance reduction equals posterior-mean utility.
    from aqd_design import posterior_cases
    f=np.mean(np.sum((E-E.mean(0))**2,axis=1)); r=0.
    for mass,w in posterior_cases(z,S,None,exact_limit=2):
        r+=mass*np.sum(w*np.sum((E-w@E)**2,axis=1))
    assert_allclose(f-r,a_utility(z,G,S),atol=1e-13)
    mc=a_gains(z,G,S,ids,np.random.default_rng(33),samples=200000)
    assert_allclose(mc,a,rtol=.015,atol=.001)
    print('PASS empirical A, conditional gains, posterior covariance, MC')
    # Dense reference for D-greedy, group exclusion; local logdet sum.
    Aq=((V-V.mean(0))/np.sqrt(K-1)/.8).T
    omega=np.mean(expit(z)*expit(-z),axis=0)
    def greedy(fun):
        S=[]
        for _ in range(3):
            ids=[q for q in range(len(th)) if groups[q] not in groups[S]]
            S.append(ids[np.argmax([fun(S+[q])-fun(S) for q in ids])])
        return S
    def dutil(S,rho):
        a=Aq[S]*rho[S,None]; w=np.mean(expit(z[:,S]*rho[S])*expit(-z[:,S]*rho[S]),axis=0)
        return np.linalg.slogdet(np.eye(K)+a.T@(w[:,None]*a))[1]
    assert_array_equal(select('d',V,th,.8,groups,3),greedy(lambda S:dutil(S,np.ones(len(th)))))
    rho=rng.uniform(size=(2,len(th))); rho[0,:3]=0
    Gs=[gram(E[:,j:j+1]) for j in range(2)]
    loc=[(rho[j],Gs[j],j+1.) for j in range(2)]
    assert_array_equal(select('d',V,th,.8,groups,3,locals_=loc),greedy(lambda S:sum((j+1)*dutil(S,rho[j]) for j in range(2))))
    assert_array_equal(select('a_joint',V,th,.8,groups,3,locals_=loc,exact_limit=3),greedy(lambda S:sum((j+1)*a_utility(z*rho[j],Gs[j],S) for j in range(2))))
    assert_array_equal(select('a_ind',V,th,.8,groups,3,locals_=loc),greedy(lambda S:sum((j+1)*sum(a_utility(z*rho[j],Gs[j],[q]) for q in S) for j in range(2))))
    for m in ('a_ind','a_joint','d'):
        args=dict(loss_gram=G,exact_limit=3)
        assert_array_equal(select(m,V,th,.8,groups,3,**args),select(m,V,th,.8,groups,3,locals_=[(np.ones(len(th)),G,1.)],exact_limit=3))
    print('PASS D cached update, local A/D, zero/unit taper, target constraint')
    # Copula gradient, marginal probabilities, independent limit.
    x=np.array([-.7,.2]); C=np.array([[1.,.8],[.8,1.]])
    for o in ([0,0],[0,1],[1,0],[1,1]):
        p,g=rect(x,C,o,True); I=np.eye(2)*1e-5
        fd=np.array([(rect(x+v,C,o)-rect(x-v,C,o))/(2e-5) for v in I])
        assert_allclose(g,fd,rtol=2e-8,atol=1e-10)
        assert_allclose(rect(x,np.eye(2),o),np.prod(np.where(o,expit(x),expit(-x))),atol=1e-11)
    assert_allclose(rect(x,C,[1,0])+rect(x,C,[1,1]),expit(x[0]),atol=1e-11)
    e=np.array([[-1.],[0.],[1.]]); V=np.repeat(e,3,axis=1); th=np.array([-1.,0.,1.]); G=gram(e)
    c=CopulaDesign(V,th,1.,np.eye(3),G)
    for S in ([],[0],[1,2]):
        assert_allclose(c.utility('a_joint',S),a_utility(V-th,G,S),atol=1e-10)
        _,M=c.tables(S,True)
        a=((V-V.mean(0))/np.sqrt(2)).T[S]; w=np.mean(expit(V[:,S]-th[S])*expit(th[S]-V[:,S]),axis=0)
        assert_allclose(M,a.T@(w[:,None]*a),atol=1e-10)
    c=CopulaDesign(V,th,1.,np.full((3,3),.8)+.2*np.eye(3),G)
    for m in ('a_ind','a_joint','d'):
        s=c.select(m,2,groups=np.array([0,1,1])); assert len(s)==2 and 0 in s
        assert c.utility(m,s)>=c.utility(m,s[:1])-1e-10
    assert c.utility('d',[1])>c.utility('d',[2]);assert c.utility('d',[0,1])<c.utility('d',[0,2])
    # Fisher chain increment PSD and A conditional likelihood ratio formula.
    _,M0=c.tables([0],True); P,M1=c.tables([0,1],True)
    assert np.linalg.eigvalsh(M1-M0).min()>-1e-10
    P0,_=c.tables([0]); delta=0.
    for i,L in enumerate(P0):
        w=L/L.sum(); h=np.divide(P[2*i+1],L,out=np.zeros_like(L),where=L>0)
        delta+=L.sum()/len(e)*conditional_gains(w,h[:,None],G)[0]
    assert_allclose(delta,c.utility('a_joint',[0,1])-c.utility('a_joint',[0]),atol=1e-10)
    w,T=c.analysis([0,1],[1,0]); assert np.isfinite(w).all() and np.linalg.eigvalsh(T).min()>0
    # Independent copula MAP agrees with closed logistic objective stationarity.
    ci=CopulaDesign(V,th,1.,np.eye(3),G); w,T=ci.analysis([0,1],[1,0]); a=ci.a[[0,1]]; sign=np.array([1,-1]); z=sign*(ci.zmean[[0,1]]+a@w)
    assert_allclose(w-(a*sign[:,None]).T@expit(-z),0,atol=1e-7)
    H=np.eye(len(w))+a.T@((expit(z)*expit(-z))[:,None]*a)
    assert_allclose(T@H@T,np.eye(len(w)),atol=1e-7)
    print('PASS copula rectangle gradient, independence, A/Fisher increments, D nonseparability, MAP/Laplace')
    # Actual SHQG selection adapter, synthetic forecast arrays ONLY (not SHQG integration).
    sys.path.insert(0,str(Path(__file__).resolve().parent/'shqg_source/AQD_IDA/examples/shqg'))
    import shqg_mixed as sh
    @dataclass
    class QB:
        var:object; lev:object; lat:object; lon:object; thresholds:object; name:str
    u=rng.normal(size=(7,1,4,8)); v=rng.normal(size=u.shape)
    phy=SimpleNamespace(u=u,v=v); X=E.T/np.sqrt(K-1)
    f={'QueryBatch':QB,'ensemble_mean_X_q':lambda _: (E.mean(0),X,None),'get_uv_arrays':lambda p:(p.u,p.v)}
    nature=SimpleNamespace(transformer=SimpleNamespace(lat=np.linspace(-70,70,4),lon=np.arange(8)*45))
    args=SimpleNamespace(binary_budget=3,lat_stride=1,lon_stride=2,nlev=1,panel_size=32,max_candidates=96,
        catalog_grid=None,fixed_catalog=[-1.,0.,1.],quantiles=[.25,.5,.75],binary_scale=1.,allow_multiple_per_site=False,
        localization_radius_km=0.,a_loss='wind',mc_samples=8,exact_limit=2,local_tile_lat=2,local_tile_lon=4)
    for radius in (0.,3000.):
        args.localization_radius_km=radius
        for m in ('catalog_a_ind','catalog_a_joint','catalog_d'):
            q,variants,_,_=sh.choose(m,phy,None,args,101,0,f,nature)
            assert len(q.thresholds)==3
            assert len(set(zip(q.var,q.lev,q.lat,q.lon)))==3
    print('PASS SHQG global/local adapter (synthetic array test, not dynamic model)')

if __name__=='__main__':run()
