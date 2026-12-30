"""Section 3f, exact factorization for independent two-site Gaussian-copula blocks.
All selected thresholds are from the full catalogue (one query per site).
A: MC predictive histories, exact conditional likelihood ratios. D: exact
outcome-averaged Fisher blocks (numerical 1D quadrature), no MC.
Analysis: observed Hessian at MAP, NOT Fisher covariance approximation.
"""
import itertools
import numpy as np
from scipy.special import expit, log_expit, ndtri_exp, log_ndtr, ndtr, logsumexp
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
from aqd_design import select, gram, conditional_gains
from aqd_dependent import normal_cdf

_NODES,_WEIGHTS=leggauss(32)
_SQRT2PI=np.sqrt(2*np.pi)
def phi(b):return np.exp(-.5*b*b)/_SQRT2PI

def cdf2(b1,b2,r,base):
    """Plackett integral with fixed Gauss-Legendre nodes, robust tail fallback."""
    b1,b2,base=np.broadcast_arrays(b1,b2,base)
    if r==0:return base.copy()
    t=r*(_NODES+1)/2; den=1-t*t
    x=b1[...,None];y=b2[...,None]
    # Algebraically stable bivariate normal exponent.
    p=base+(r/2)*np.sum(_WEIGHTS*np.exp(-.5*(x*x+(y-t*x)**2/den))/(2*np.pi*np.sqrt(den)),axis=-1)
    # Cancellation is possible for negative signed correlations. Reintegrate
    # the affected entries using a positive conditional-normal integral.
    bad=(~np.isfinite(p))|(p<=0)|((r<0)&(p<1e-7*base))
    if np.any(bad):
        p=np.array(p,copy=True); flat=p.reshape(-1)
        for i in np.flatnonzero(bad):
            flat[i]=normal_cdf(np.array([b1.flat[i],b2.flat[i]]),np.array([[1.,r],[r,1.]]))
    if np.any(p<=0) or not np.isfinite(p).all():raise ArithmeticError('copula probability underflow; inspect forecast')
    return p

def pair(z1,z2,r,o1,o2,order=0):
    """Probability and derivatives with respect to standardized z1,z2.
    Inputs broadcast. order=2 additionally returns observed probability Hessian.
    """
    s1=1-2*o1;s2=1-2*o2
    def bound(z,s):
        c=np.where(z>=0,ndtri_exp(log_expit(-z)),-ndtri_exp(log_expit(z)))
        return s*c,c
    b1,c1=bound(z1,s1);b2,c2=bound(z2,s2);rr=r*s1*s2
    p=cdf2(b1,b2,rr,expit(-s1*z1)*expit(-s2*z2))
    if order==0:return p
    d=np.sqrt(1-rr*rr);f1=phi(b1)*ndtr((b2-rr*b1)/d);f2=phi(b2)*ndtr((b1-rr*b2)/d)
    c1p=-np.exp(log_expit(z1)+log_expit(-z1)+.5*c1*c1+np.log(_SQRT2PI));c2p=-np.exp(log_expit(z2)+log_expit(-z2)+.5*c2*c2+np.log(_SQRT2PI))
    b1p=s1*c1p;b2p=s2*c2p
    g=np.stack(np.broadcast_arrays(f1*b1p,f2*b2p),axis=-1)
    if order==1:return p,g
    f12=phi(b1)*phi((b2-rr*b1)/d)/d
    b1pp=s1*(c1p*(1-2*expit(z1))+c1*c1p*c1p);b2pp=s2*(c2p*(1-2*expit(z2))+c2*c2p*c2p)
    h11=(-b1*f1-rr*f12)*b1p*b1p+f1*b1pp
    h22=(-b2*f2-rr*f12)*b2p*b2p+f2*b2pp;h12=f12*b1p*b2p
    H=np.stack(np.broadcast_arrays(h11,h12,h12,h22),axis=-1).reshape(p.shape+(2,2))
    return p,g,H

def paired_noise(seed,cycles,r,point_scale=.55,binary_scale=1.):
    """Same independent physical noise arrays as restored original runner.
    Correlate latent normal of second member of each fixed pair only.
    At rho=0 return the original arrays bit-for-bit.
    """
    rng=np.random.default_rng(seed+100000)
    pn=rng.logistic(0,point_scale,size=(cycles,40));bn=rng.logistic(0,binary_scale,size=(cycles,40))
    if r==0:return pn,bn
    z=bn/binary_scale
    g=np.where(z<=0,ndtri_exp(log_expit(z)),-ndtri_exp(log_expit(-z)))
    g[:,1::2]=r*g[:,::2]+np.sqrt(1-r*r)*g[:,1::2]
    return pn,binary_scale*(log_ndtr(g)-log_ndtr(-g))

class PairedDesign:
    def __init__(self,E,groups,thresholds,rho,scale=1.):
        self.E=np.asarray(E,dtype=float);self.groups=np.asarray(groups);self.th=np.asarray(thresholds);self.r=float(rho);self.scale=scale
        if not 0<=self.r<1:raise ValueError('rho must be in [0,1)')
        self.K=len(E);self.z=(self.E[:,self.groups]-self.th)/scale;self.a=((self.E[:,self.groups]-self.E[:,self.groups].mean(0))/np.sqrt(self.K-1)/scale).T
        self.p=expit(self.z);self.p0=expit(-self.z);self.omega=np.mean(self.p*self.p0,axis=0);self.G=gram(self.E);self.centered=self.E-self.E.mean(0);self.cache={}
    def pair_table(self,q,ids,fish=False):
        """K x C x 2 x 2 probability table, or C x 2 x 2 Fisher in z coordinates."""
        ids=np.asarray(ids,dtype=int);key=(int(q),tuple(ids),fish)
        if key in self.cache:return self.cache[key]
        z1=self.z[:,q,None];z2=self.z[:,ids];P=[];F=np.zeros((len(ids),2,2))
        for o1,o2 in itertools.product((0,1),repeat=2):
            if fish:
                p,g=pair(z1,z2,self.r,o1,o2,1);F+=np.mean(g[..., :,None]*g[...,None,:]/p[...,None,None],axis=0)
            else:P.append(pair(z1,z2,self.r,o1,o2))
        result=F if fish else np.stack(P,axis=-1).reshape(self.K,len(ids),2,2)
        if not fish and not np.allclose(result.sum(axis=(-2,-1)),1,atol=1e-9,rtol=0):raise ArithmeticError('pair normalization')
        self.cache[key]=result;return result
    def blocks(self,S):
        pos={int(self.groups[q]):j for j,q in enumerate(S)}
        return [(j,pos[i^1]) if i^1 in pos else (j,) for i,j in pos.items() if i^1 not in pos or j<pos[i^1]]
    def histories(self,S,rng,samples,exact=False):
        if not S:return np.ones((1,self.K))/self.K,np.array([1.]),np.empty((1,0),int)
        blocks=self.blocks(S)
        if exact:out=np.array(list(itertools.product((0,1),repeat=len(S))),int);mass=None
        else:
            k=rng.integers(self.K,size=samples);latent=rng.normal(size=(samples,len(S)))
            for b in blocks:
                if len(b)==2:
                    i,j=b;latent[:,j]=self.r*latent[:,i]+np.sqrt(1-self.r*self.r)*latent[:,j]
            out=(self.z[k[:,None],np.array(S)]+log_ndtr(latent)-log_ndtr(-latent)>0).astype(int)
            out,ct=np.unique(out,axis=0,return_counts=True);mass=ct/samples
        ll=np.zeros((len(out),self.K))
        for b in blocks:
            i=b[0];q=S[i]
            if len(b)==1:ll+=np.where(out[:,i,None],log_expit(self.z[:,q]),log_expit(-self.z[:,q]))
            else:
                j=b[1];P=self.pair_table(q,[S[j]])[:,0]
                ll+=np.log(P[:,out[:,i],out[:,j]].T)
        norm=logsumexp(ll,axis=1);W=np.exp(ll-norm[:,None])
        return W,np.exp(norm)/self.K if exact else mass,out
    def a_scores(self,S,ids,rng,samples,exact=False):
        W,mass,O=self.histories(S,rng,samples,exact);ids=np.asarray(ids)
        P=self.p[:,ids];Q=self.p0[:,ids]
        # Candidate gains with unconditional response first, then replace only
        # candidates whose partner has been selected by conditional probabilities.
        scores=np.zeros(len(ids));special=[]
        for j,q in enumerate(S):
            ix=np.flatnonzero(self.groups[ids]==(self.groups[q]^1))
            if len(ix):
                tab=self.pair_table(q,ids[ix]);special.append((j,ix,tab))
        # Matrix algebra over all candidates for each common predictive history.
        for k,w in enumerate(W):
            h=P.copy() if special else P;h0=Q.copy() if special else Q
            for j,ix,tab in special:
                p=tab[:,:,O[k,j],:];den=p.sum(-1)
                h[:,ix]=p[:,:,1]/den;h0[:,ix]=p[:,:,0]/den
            # Use centered state factors rather than K x K Gram multiplication.
            r1=w@h;r0=w@h0;u=w[:,None]*(h*r0-h0*r1)
            v=self.centered.T@u
            scores+=mass[k]*np.divide(np.sum(v*v,axis=0),r1*r0,out=np.zeros(len(ids)),where=(r1*r0)>0)
        return scores
    def d_info(self,S):
        M=np.eye(self.K)
        for b in self.blocks(S):
            q=S[b[0]]
            if len(b)==1:M+=self.omega[q]*np.outer(self.a[q],self.a[q])
            else:
                j=S[b[1]];A=self.a[[q,j]];F=self.pair_table(q,[j],True)[0];M+=A.T@F@A
        return M
    def d_scores(self,S,ids):
        ids=np.asarray(ids);inv=np.linalg.inv(self.d_info(S));a=self.a[ids];quad=np.einsum('ci,ci->c',a@inv,a)
        score=np.log1p(self.omega[ids]*quad)
        for q in S:
            ix=np.flatnonzero(self.groups[ids]==(self.groups[q]^1))
            if not len(ix):continue
            F=self.pair_table(q,ids[ix],True).copy();F[:,0,0]-=self.omega[q]
            # determinant lemma on two-dimensional Fisher increment (not rank 1).
            b=self.a[q];cross=a[ix]@inv@b;B=np.empty_like(F);B[:,0,0]=b@inv@b;B[:,1,1]=quad[ix];B[:,0,1]=B[:,1,0]=cross
            sign,ld=np.linalg.slogdet(np.eye(2)+F@B)
            if np.any(sign<=0) or np.any(ld< -1e-8):raise ArithmeticError('invalid Fisher increment')
            score[ix]=ld
        return score
    def select(self,method,budget,rng,samples=32,exact=False):
        if self.r==0 or method=='a_ind':return select(method,self.E[:,self.groups],self.th,self.scale,self.groups,budget,rng=rng,loss_gram=self.G,samples=samples,exact_limit=budget if exact else 0)
        S=[];avail=np.ones(len(self.groups),bool)
        for _ in range(budget):
            ids=np.flatnonzero(avail)
            if not len(ids):raise ValueError('insufficient targets')
            v=self.a_scores(S,ids,rng,samples,exact) if method=='a_joint' else self.d_scores(S,ids)
            q=int(ids[np.argmax(v)]);S.append(q);avail &= self.groups!=self.groups[q]
        return np.array(S)

def update(E,anchors,point_y,sites,thresholds,outcomes,rho,point_scale=.55,binary_scale=1.,inflation=1.03):
    """True copula MAP + observed-Hessian Laplace. Same IDA for independent blocks.
    Optimization in coefficient space, exact gradients and Hessian by chain rule.
    """
    from l96_mixed import ida_mixed_update
    E=np.asarray(E);sites=np.asarray(sites,dtype=int);o=np.asarray(outcomes,dtype=int)
    pos={int(s):j for j,s in enumerate(sites)};pairs=[(j,pos[i^1]) for i,j in pos.items() if i^1 in pos and j<pos[i^1]]
    if rho==0 or not pairs:
        return ida_mixed_update(E,anchors,point_y,point_scale,sites,thresholds,2*o-1,binary_scale,'mult',inflation,0.)[0]
    K=len(E);m=E.mean(0);X=((E-m)/np.sqrt(K-1)).T;I=np.eye(K)
    pairix=np.array(pairs);single=np.array([j for j in range(len(sites)) if j not in pairix],dtype=int)
    A=X[sites]/binary_scale;mu=(m[sites]-thresholds)/binary_scale
    Y=X[anchors]/point_scale;d=(m[anchors]-point_y)/point_scale
    if len(single):Y=np.r_[Y,-Y,A[single]*(2*o[single]-1)[:,None]];d=np.r_[d,-d,mu[single]*(2*o[single]-1)]
    else:Y=np.r_[Y,-Y];d=np.r_[d,-d]
    Ap=A[pairix];mup=mu[pairix];op=o[pairix]
    def fgh(w,hess=False):
        z=Y@w+d;s=expit(-z);f=.5*w@w+np.logaddexp(0,-z).sum();g=w-Y.T@s
        H=I+Y.T@((s*expit(z))[:,None]*Y) if hess else None
        # At most four response types; vectorized within each type.
        zz=mup+Ap@w
        for u,v in itertools.product((0,1),repeat=2):
            mask=(op[:,0]==u)&(op[:,1]==v)
            if not mask.any():continue
            aa=Ap[mask];z1,z2=zz[mask].T
            if hess:p,dp,ddp=pair(z1,z2,rho,u,v,2)
            else:p,dp=pair(z1,z2,rho,u,v,1)
            ratio=dp/p[:,None];f-=np.log(p).sum();g-=np.einsum('bi,bik->k',ratio,aa)
            if hess:
                hz=ratio[:,:,None]*ratio[:,None,:]-ddp/p[:,None,None]
                H+=np.einsum('bik,bij,bjl->kl',aa,hz,aa)
        return (f,g,H) if hess else (f,g)
    w=np.zeros(K)
    for it in range(20):
        f,g,H=fgh(w,True)
        if np.linalg.norm(g)<1e-7:break
        try:step=np.linalg.solve(H,g)
        except np.linalg.LinAlgError:step=g
        if step@g<=0:step=g
        alpha=1.
        for _ in range(20):
            v=w-alpha*step
            if fgh(v)[0]<=f-1e-4*alpha*(g@step)+1e-13:w=v;break
            alpha*=.5
        else:break
    f,g,H=fgh(w,True)
    if np.linalg.norm(g)>1e-6:
        opt=minimize(fgh,w,jac=True,method='BFGS',options={'gtol':1e-8,'maxiter':300});w=opt.x;f,g,H=fgh(w,True)
    if np.linalg.norm(g)>1e-6:raise RuntimeError('copula MAP failed convergence')
    eig,Q=np.linalg.eigh((H+H.T)*.5)
    if eig.min()<=0:raise RuntimeError('copula observed Hessian not positive definite')
    T=(Q/np.sqrt(eig))@Q.T
    return (m+X@w)[None,:]+inflation*np.sqrt(K-1)*(X@T).T
