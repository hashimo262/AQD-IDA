"""Regression against original dense reference; analytic gradient/Hessian;
exact A/D greedy marginal gains; independent-limit checks; same RNG noise."""
import itertools
import numpy as np
from numpy.testing import assert_allclose,assert_array_equal
from scipy.special import expit
from paired_copula import pair,PairedDesign,paired_noise
from aqd_dependent import rect,CopulaDesign
from aqd_design import gram,select

def main():
    rng=np.random.default_rng(73);maxerr=0.
    for r in (0.,.3,.6,.9):
        C=np.array([[1,r],[r,1]])
        for z in (rng.normal(size=(10,2))*2).tolist()+[[-12,12],[12,-12],[-8,-8],[8,8]]:
            z=np.array(z);tot=0.
            for o in itertools.product((0,1),repeat=2):
                p,g,H=pair(*z,r,*o,2);pr,gr=rect(z,C,o,True);maxerr=max(maxerr,abs(p-pr));assert_allclose(p,pr,atol=1e-10,rtol=1e-6);assert_allclose(g,gr,atol=1e-11,rtol=1e-6)
                fd=np.column_stack([(pair(*(z+h),r,*o,1)[1]-pair(*(z-h),r,*o,1)[1])/(2e-5) for h in np.eye(2)*1e-5]);assert_allclose(H,fd,atol=1e-9,rtol=1e-5);tot+=p
            assert_allclose(tot,1,atol=1e-10)
    print('PASS bivariate probabilities, gradients, observed Hessian; max probability error',maxerr,flush=True)
    E=rng.normal(size=(5,4));groups=np.repeat(np.arange(4),2);th=np.tile([-.5,1.],4);rho=.8
    fast=PairedDesign(E,groups,th,rho);C=np.eye(len(groups));
    for i,j in itertools.combinations(range(len(groups)),2):
        if groups[i]//2==groups[j]//2:C[i,j]=C[j,i]=rho
    # Dense reference uses independent blocks; exact joint utilities by direct
    # product over blocks (avoid high-dimensional stochastic MVN integration).
    def utility(S):
        W,mass,_=fast.histories(S,rng,32,True);return np.sum(mass*np.einsum('hk,kl,hl->h',W,gram(E),W))
    for S in ([],[0],[0,2],[0,4],[0,2,4]):
        ids=np.array([q for q in range(len(groups)) if groups[q] not in groups[S]])
        a=fast.a_scores(S,ids,rng,32,True);d=fast.d_scores(S,ids)
        assert_allclose(a,[utility(S+[q])-utility(S) for q in ids],atol=2e-12)
        ld=lambda s:np.linalg.slogdet(fast.d_info(s))[1]
        assert_allclose(d,[ld(S+[q])-ld(S) for q in ids],atol=2e-12)
    ref=CopulaDesign(E[:,groups],th,1.,C,gram(E),max_selected=2)
    for S in ([0],[0,2],[0,4]):
        assert_allclose(utility(S),ref.utility('a_joint',S),atol=2e-11);assert_allclose(np.linalg.slogdet(fast.d_info(S))[1],ref.utility('d',S),atol=2e-11)
    for m in ('a_ind','a_joint','d'):
        a=PairedDesign(E,groups,th,0.).select(m,4,np.random.default_rng(8));b=select(m,E[:,groups],th,1.,groups,4,rng=np.random.default_rng(8),loss_gram=gram(E));assert_array_equal(a,b)
    print('PASS block A/D gains vs exact enumeration and dense reference; independent-limit selection',flush=True)
    pn,bn=paired_noise(100,10000,0.);r=np.random.default_rng(100+100000);assert_array_equal(pn,r.logistic(0,.55,size=(10000,40)));assert_array_equal(bn,r.logistic(0,1.,size=(10000,40)))
    pn2,bn2=paired_noise(100,10000,.9);assert_array_equal(pn,pn2)
    from scipy.special import ndtri
    g=ndtri(expit(bn2));assert abs(np.corrcoef(g[:,0],g[:,1])[0,1]-.9)<.02;assert abs(np.corrcoef(g[:,0],g[:,2])[0,1])<.04;assert abs(bn2.std()-np.pi/np.sqrt(3))<.03
    print('PASS legacy physical noise CRN, latent correlation, logistic marginal',flush=True)
    # MAP / Laplace against slow dense reference including conventional cost.
    import sys
    from pathlib import Path
    root=Path(__file__).resolve().parent;sys.path[:0]=[str(root/'l96'),str(root/'l96/AQD_IDA/examples/lorenz96')]
    from paired_copula import update
    sites=np.array([0,1]);ths=np.array([-.5,1.]);o=np.array([1,0]);anchors=np.array([2,3]);y=np.array([.5,-.3]);m=E.mean(0);X=((E-m)/np.sqrt(len(E)-1)).T
    model=CopulaDesign(E[:,sites],ths,1.,np.array([[1.,rho],[rho,1.]]),gram(E));Y=X[anchors]/.55;c=(y-m[anchors])/.55
    w,T=model.analysis([0,1],o,np.r_[Y,-Y],np.r_[c,-c]);want=(m+X@w)[None,:]+1.03*np.sqrt(len(E)-1)*(X@T).T
    assert_allclose(update(E,anchors,y,sites,ths,o,rho),want,atol=3e-7,rtol=1e-6)
    print('PASS paired MAP and observed-Hessian Laplace vs dense reference',flush=True)
if __name__=='__main__':main()
