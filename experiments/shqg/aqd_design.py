"""Section 3a-e: forecast-only, empirical A and Fisher D query selection.
Arrays: K ensemble members by C candidate queries; one row per candidate in
returned indices. Loss Gram is UNNORMALIZED centered ensemble Gram Z.T W Z.
No current conventional observations enter the design. No posterior DA solves.
"""
import itertools
import numpy as np
from scipy.special import expit, logsumexp


def gram(members, W=None):
    z = np.asarray(members, dtype=float).reshape(len(members), -1)
    z = z-z.mean(axis=0)
    return z @ z.T if W is None else (z @ W) @ z.T


def conditional_gains(weights, p, G, p0=None):
    """eq:a_cond_gain / eq:a_gram; stable binary branch probabilities."""
    p0 = 1-p if p0 is None else p0
    r1, r0 = weights @ p, weights @ p0
    # v = lambda (h-r); using both tails avoids 1-p cancellation.
    u = weights[:, None]*(p*r0[None, :]-p0*r1[None, :])
    num = np.sum(u*(G @ u), axis=0)
    den = r1*r0
    return np.divide(np.maximum(num, 0), den, out=np.zeros_like(den), where=den>0)


def posterior_cases(z, selected, rng, samples=32, exact_limit=0):
    """Yield predictive probability and ensemble weights, eq:a_mc.
    Exact enumeration if |S| <= exact_limit; otherwise fresh joint MC outcomes.
    One common sampled member per response vector, independent given member.
    """
    K = len(z)
    if not selected:
        yield 1., np.full(K, 1./K)
        return
    zz = z[:, selected]
    lp = -np.logaddexp(0., -zz); l0 = -np.logaddexp(0., zz)
    if len(selected) <= exact_limit:
        outcomes = itertools.product((0, 1), repeat=len(selected))
        for o in outcomes:
            ll = np.where(np.asarray(o)[None,:], lp, l0).sum(axis=1)
            norm = logsumexp(ll)
            if np.isfinite(norm):
                yield np.exp(norm)/K, np.exp(ll-norm)
    else:
        if samples < 1: raise ValueError('samples must be positive')
        members = rng.integers(K, size=samples)
        outcomes = rng.random((samples,len(selected))) < expit(zz[members])
        # duplicate outcomes may share posterior calculation
        unique, counts = np.unique(outcomes, axis=0, return_counts=True)
        for o,count in zip(unique,counts):
            ll = np.where(o[None,:],lp,l0).sum(axis=1)
            yield count/samples, np.exp(ll-logsumexp(ll))


def batched_conditional_gains(weights, masses, p, p0, G, chunk=384):
    """Exact same empirical marginal-gain formula, blocked BLAS in float64.

    weights: [L,K], masses: [L], p/p0: [K,C].  Keep both tails.
    No screening, reduced rank, or changes to the response sampling law.
    """
    weights=np.asarray(weights,dtype=float); masses=np.asarray(masses,dtype=float)
    L,K=weights.shape; C=p.shape[1]
    result=np.empty(C,dtype=float)
    for start in range(0,C,chunk):
        end=min(C,start+chunk); pp=p[:,start:end]; pp0=p0[:,start:end]
        r1=weights@pp; r0=weights@pp0
        # U[k,l,c] = lambda[k] * (p[k,c]*r0[l,c]-p0[k,c]*r1[l,c])
        U=weights.T[:,:,None]*(pp[:,None,:]*r0[None,:,:]-pp0[:,None,:]*r1[None,:,:])
        flat=U.reshape(K,-1)
        num=np.sum(flat*(G@flat),axis=0).reshape(L,-1)
        den=r1*r0
        gain=np.divide(np.maximum(num,0),den,out=np.zeros_like(den),where=den>0)
        result[start:end]=masses@gain
    return result


def a_gains(z, G, selected, candidates, rng, samples=32, exact_limit=0):
    ids=np.asarray(candidates,dtype=int)
    p=expit(z[:,ids]); p0=expit(-z[:,ids])
    cases=list(posterior_cases(z,selected,rng,samples,exact_limit))
    masses=np.array([m for m,_ in cases]); weights=np.stack([w for _,w in cases])
    return batched_conditional_gains(weights,masses,p,p0,G)


def a_utility(z,G,selected):
    """Exact enumeration reference, eq:a_empirical_utility; exponential."""
    return sum(mass*float(w@G@w) for mass,w in posterior_cases(
        z,selected,None,exact_limit=len(selected)))


class LocalDesign:
    def __init__(self, z, a, ids, G, beta, method, rho=None):
        self.ids=np.asarray(ids,dtype=int); self.beta=float(beta); self.G=G
        self.z=z[:,self.ids] if rho is None else z[:,self.ids]*rho[None,:]
        self.a=a[self.ids] if rho is None else a[self.ids]*rho[:,None]
        self.selected=[]; self.method=method
        self.p=expit(self.z); self.p0=expit(-self.z)
        self.omega=np.mean(self.p*self.p0,axis=0)
        self.inv=np.eye(z.shape[0]); self.quad=np.sum(self.a*self.a,axis=1)
        if method=='a_ind':
            self.static=a_gains(self.z,G,[],np.arange(len(ids)),None)

    def gains(self, available,rng,samples,exact_limit):
        ix=np.flatnonzero(available[self.ids])
        if not len(ix):return self.ids[ix], np.empty(0)
        if self.method=='a_ind': s=self.static[ix]
        elif self.method=='a_joint':
            cases=list(posterior_cases(self.z,self.selected,rng,samples,exact_limit))
            s=batched_conditional_gains(np.stack([w for _,w in cases]),np.array([m for m,_ in cases]),self.p[:,ix],self.p0[:,ix],self.G)
        elif self.method=='d': s=np.log1p(self.omega[ix]*np.maximum(self.quad[ix],0))
        else:raise ValueError(self.method)
        return self.ids[ix], self.beta*s

    def add(self,q):
        pos=np.searchsorted(self.ids,q)
        if pos==len(self.ids) or self.ids[pos]!=q:return
        self.selected.append(pos)
        if self.method=='d':
            a=self.a[pos]; v=self.inv@a; h=self.omega[pos]
            d=1+h*(a@v)
            self.quad-=h/d*(self.a@v)**2
            self.inv-=h/d*np.outer(v,v)
            self.inv=(self.inv+self.inv.T)*.5


def select(method, values, thresholds, scale, target_ids, budget, rng=None,
           loss_gram=None, locals_=None, samples=32, exact_limit=0,
           one_per_target=True):
    """Algorithm 1. locals_: iterable of (rho[C], unnormalized G[K,K], beta).
    Local gains use only active queries; inactive responses are fair independent
    coins and contribute exactly zero. Global D uses I_K, never point anchors.
    """
    V=np.asarray(values,dtype=float); K,C=V.shape
    th=np.asarray(thresholds,dtype=float); sc=np.broadcast_to(scale,(C,)).astype(float)
    groups=np.asarray(target_ids)
    if K<2 or th.shape!=(C,) or groups.shape!=(C,) or np.any(sc<=0):raise ValueError('invalid inputs')
    if not np.isfinite(V).all() or not np.isfinite(th).all() or not np.isfinite(sc).all():raise ValueError('nonfinite inputs')
    if method not in ('a_ind','a_joint','d') or budget<0:raise ValueError('method/budget')
    if method!='d' and locals_ is None and loss_gram is None:raise ValueError('A requires loss Gram')
    if C==0 or budget==0:return np.empty(0,dtype=int)
    rng=np.random.default_rng(0) if rng is None else rng
    z=(V-th[None,:])/sc[None,:]
    a=((V-V.mean(axis=0))/np.sqrt(K-1)/sc).T
    if locals_ is None:
        models=[LocalDesign(z,a,np.arange(C),loss_gram,1.,method)]
    else:
        models=[]
        for rho,G,beta in locals_:
            rho=np.asarray(rho,dtype=float)
            if rho.shape!=(C,) or not np.isfinite(rho).all() or np.any((rho<0)|(rho>1)) or beta<0:raise ValueError('local inputs')
            ids=np.flatnonzero(rho>0)
            if len(ids) and beta>0:
                if method!='d' and G is None:raise ValueError('local A requires Gram')
                models.append(LocalDesign(z,a,ids,G,beta,method,rho[ids]))
    available=np.ones(C,dtype=bool); out=[]
    for _ in range(min(budget,C)):
        if not available.any():break
        scores=np.zeros(C)
        for model in models:
            ix,s=model.gains(available,rng,samples,exact_limit);scores[ix]+=s
        scores[~available]=-np.inf
        q=int(np.argmax(scores));out.append(q)
        available[q]=False
        if one_per_target:available &= groups!=groups[q]
        for model in models:model.add(q)
    return np.asarray(out,dtype=int)
