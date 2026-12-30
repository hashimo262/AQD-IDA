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


def a_gains(z, G, selected, candidates, rng, samples=32, exact_limit=0):
    ids=np.asarray(candidates,dtype=int)
    p=expit(z[:,ids]); p0=expit(-z[:,ids]); score=np.zeros(len(ids))
    for mass, weights in posterior_cases(z,selected,rng,samples,exact_limit):
        score += mass*conditional_gains(weights,p,G,p0)
    return score


def a_utility(z,G,selected):
    """Exact enumeration reference, eq:a_empirical_utility; exponential."""
    return sum(mass*float(w@G@w) for mass,w in posterior_cases(
        z,selected,None,exact_limit=len(selected)))


class ScalarLocalA:
    """Exact algebraic acceleration of local A-joint with scalar loss.

    Retains the old candidate order, local active set, MC random calls,
    lexicographic outcome ordering and duplicate multiplicities. No change to
    the predictive distribution or to the number of samples. Floating-point
    reduction order differs from dense Gram evaluation.
    """
    def __init__(self, z, centered):
        self.z = z
        self.x = np.asarray(centered, dtype=float).reshape(len(z))
        self.p = expit(z)
        self.p0 = expit(-z)
        self.lp = -np.logaddexp(0., -z)
        self.l0 = -np.logaddexp(0., z)
        # Concatenate both tails: one BLAS product yields both probabilities.
        self.probs = np.concatenate((self.p, self.p0), axis=1)
        self.n = z.shape[1]

    def cases(self, selected, rng, samples, exact_limit):
        K = len(self.z)
        if not selected:
            return np.ones(1), np.full((1, K), 1./K)
        if len(selected) <= exact_limit:
            cases = list(posterior_cases(self.z, selected, rng, samples, exact_limit))
            return np.array([m for m, _ in cases]), np.stack([w for _, w in cases])
        if samples < 1:
            raise ValueError('samples must be positive')
        # Same sampling calls and same response bits as posterior_cases.
        zz = self.z[:, selected]
        members = rng.integers(K, size=samples)
        outcomes = rng.random((samples, len(selected))) < expit(zz[members])
        if len(selected) <= 63:
            # Big-endian encoding preserves np.unique(axis=0) row ordering.
            powers = np.left_shift(np.int64(1), np.arange(len(selected)-1, -1, -1, dtype=np.int64))
            codes = outcomes @ powers
            _, first, counts = np.unique(codes, return_index=True, return_counts=True)
            unique = outcomes[first]
        else:
            unique, counts = np.unique(outcomes, axis=0, return_counts=True)
        ll = np.where(unique[:, None, :], self.lp[:, selected][None, :, :],
                      self.l0[:, selected][None, :, :]).sum(axis=2)
        weights = np.exp(ll-logsumexp(ll, axis=1, keepdims=True))
        return counts/samples, weights

    def gains(self, selected, ix, rng, samples, exact_limit):
        mass, weights = self.cases(selected, rng, samples, exact_limit)
        # v = (lambda*x)@p1 * r0 - (lambda*x)@p0 * r1.
        # Both tails are computed explicitly, avoiding cancellation in 1-r1.
        prob = self.probs[:, np.concatenate((ix, ix+self.n))]
        both = weights @ prob
        weighted = (weights*self.x[None, :]) @ prob
        r1, r0 = np.split(both, 2, axis=1)
        a1, a0 = np.split(weighted, 2, axis=1)
        v = a1*r0-a0*r1
        den = r1*r0
        d = np.divide(v*v, den, out=np.zeros_like(den), where=den>0)
        return mass @ d


class LocalDesign:
    def __init__(self, z, a, ids, G, beta, method, rho=None, scalar_loss=None):
        self.ids=np.asarray(ids,dtype=int); self.beta=float(beta); self.G=G
        self.z=z[:,self.ids] if rho is None else z[:,self.ids]*rho[None,:]
        self.a=a[self.ids] if rho is None else a[self.ids]*rho[:,None]
        self.selected=[]; self.method=method
        self.scalar = ScalarLocalA(self.z, scalar_loss) if method=='a_joint' and scalar_loss is not None else None
        self.omega=np.mean(expit(self.z)*expit(-self.z),axis=0)
        self.inv=np.eye(z.shape[0]); self.quad=np.sum(self.a*self.a,axis=1)
        if method=='a_ind':
            self.static=a_gains(self.z,G,[],np.arange(len(ids)),None)

    def gains(self, available,rng,samples,exact_limit):
        ix=np.flatnonzero(available[self.ids])
        if not len(ix):return self.ids[ix], np.empty(0)
        if self.method=='a_ind': s=self.static[ix]
        elif self.method=='a_joint':
            s=(self.scalar.gains(self.selected,ix,rng,samples,exact_limit) if self.scalar is not None
               else a_gains(self.z,self.G,self.selected,ix,rng,samples,exact_limit))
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
    Optional fourth element: centered scalar ensemble (K,) for A-joint.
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
        for local in locals_:
            rho,G,beta = local[:3]
            scalar_loss = local[3] if len(local)==4 else None
            rho=np.asarray(rho,dtype=float)
            if rho.shape!=(C,) or not np.isfinite(rho).all() or np.any((rho<0)|(rho>1)) or beta<0:raise ValueError('local inputs')
            ids=np.flatnonzero(rho>0)
            if len(ids) and beta>0:
                if method!='d' and G is None and not (method=='a_joint' and scalar_loss is not None):raise ValueError('local A requires loss')
                models.append(LocalDesign(z,a,ids,G,beta,method,rho[ids],scalar_loss))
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
