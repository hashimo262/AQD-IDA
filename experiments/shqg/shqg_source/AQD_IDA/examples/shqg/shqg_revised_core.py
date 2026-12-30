"""Physics-independent, audit-friendly numerical routines for revised SHQG AQD-IDA.

Design rules:
- binary likelihood is logistic comparison of *one newly drawn noisy measurement*;
- point observation uses the exactly normalized logistic density up to a constant,
  i.e. the sum of two opposing log-sigmoid terms;
- MAP is solved by damped Newton and backtracking, no silently accepted steps;
- selection uses the same pre-registered candidates and site constraint for
  every method within an experiment; static catalogs never change with forecast.
"""
from __future__ import annotations
import math
import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    mask = x >= 0
    out[mask] = 1.0 / (1.0 + np.exp(-x[mask]))
    ex = np.exp(x[~mask]); out[~mask] = ex / (1.0 + ex)
    return out


def objective(w, Y, c):
    z = Y @ w + c
    return float(0.5 * np.dot(w, w) + np.logaddexp(0.0, -z).sum())


def map_newton_damped(Y, c, max_iter=30, grad_tol=1e-7, min_step=2.0**-24,
                      gap_tol=1e-12):
    """MAP for convex logistic factors and standard Gaussian coefficient prior.

    Returns (w, H_at_w, diagnostics). Raises on failure; no false success.
    Empty terms are valid, yielding prior mean and identity Hessian.

    Certification on a stalled Armijo search: the exact objective is 1-strongly
    convex in w because its Hessian is I + Y.T @ diag(p*(1-p)) @ Y.
    Hence 0 <= f(w)-min f <= 0.5 * ||gradient(w)||_2**2.
    Only when Armijo fails or iterations are exhausted, a bound <= gap_tol
    is accepted. The original grad-inf stop and Armijo iteration are unchanged.
    No amount of objective stagnation is accepted without that certificate.

    """
    Y = np.asarray(Y, dtype=float)
    c = np.asarray(c, dtype=float)
    if Y.ndim != 2 or c.ndim != 1 or Y.shape[0] != c.size:
        raise ValueError('Incorrect Y (terms x members), c dimensions')
    k = Y.shape[1]; w = np.zeros(k, dtype=float); eye = np.eye(k)
    if not np.isfinite(Y).all() or not np.isfinite(c).all():
        raise FloatingPointError('non-finite MAP input')
    last_alpha = 1.0; n_backtracks = 0
    for it in range(max_iter + 1):
        z = Y @ w + c
        p = sigmoid(z)
        g = w - Y.T @ (1.0 - p)
        H = eye + Y.T @ ((p * (1.0-p))[:, None] * Y)
        norm_g = float(np.linalg.norm(g, ord=np.inf))
        upper_gap = float(0.5 * np.dot(g, g))
        if norm_g < grad_tol:
            return w, H, dict(converged=True, iterations=it, grad_inf=norm_g,
                              gap_upper=upper_gap, stop_reason='gradient',
                              last_alpha=last_alpha, backtracks=n_backtracks)
        if it == max_iter:
            if upper_gap <= gap_tol:
                return w, H, dict(converged=True, iterations=it, grad_inf=norm_g,
                                  gap_upper=upper_gap, stop_reason='gap_certified_max_iter',
                                  last_alpha=last_alpha, backtracks=n_backtracks)
            break
        direction = np.linalg.solve(H, g)
        decrease = float(g @ direction)
        f0 = objective(w, Y, c)
        step = 1.0
        while step >= min_step:
            trial = w - step * direction
            # Keep original Armijo behavior unchanged for existing successful runs.
            if objective(trial, Y, c) <= f0 - 1e-4 * step * decrease:
                w = trial; last_alpha = step; break
            step *= .5; n_backtracks += 1
        else:
            if upper_gap <= gap_tol:
                return w, H, dict(converged=True, iterations=it, grad_inf=norm_g,
                                  gap_upper=upper_gap, stop_reason='gap_certified_stagnation',
                                  last_alpha=last_alpha, backtracks=n_backtracks)
            raise RuntimeError(f'Backtracking failed, gradient infinity norm={norm_g:.3g}, '
                               f'objective-gap upper bound={upper_gap:.3g} > {gap_tol:.3g}')
    raise RuntimeError(f'Newton did not converge after {max_iter} iterations; '
                       f'gradient={norm_g:.3g}, gap bound={upper_gap:.3g} > {gap_tol:.3g}')


def make_mixed_terms(ens_point, point_y, point_scale, ens_binary,
                     binary_thresholds, binary_signs, binary_scale):
    """Assemble one joint logistic MAP objective from point+binary observations.

    ens_point: [K,n_point], ens_binary: [K,n_binary], raw physical values.
    point density: sigmoid((h-y)/s)*sigmoid((y-h)/s)/s.
    binary: response sign +1 when noisy h>=theta, else -1.
    """
    ens_point=np.asarray(ens_point,dtype=float)
    ens_binary=np.asarray(ens_binary,dtype=float)
    if ens_point.ndim != 2 or ens_binary.ndim != 2 or ens_point.shape[0]!=ens_binary.shape[0]:
        raise ValueError('Expected equal-K 2D point and binary ensemble observations')
    if ens_point.shape[0] < 2 or point_scale <= 0 or binary_scale <= 0:
        raise ValueError('Need K>=2 and positive noise scales')
    K = ens_point.shape[0]
    py=np.asarray(point_y,dtype=float)
    bt=np.asarray(binary_thresholds,dtype=float)
    bs=np.asarray(binary_signs,dtype=float)
    if py.size!=ens_point.shape[1] or bt.size!=ens_binary.shape[1] or bs.size!=bt.size:
        raise ValueError('Observation arrays have incompatible shapes')
    if np.any(~np.isin(bs,[-1.,1.])):
        raise ValueError('binary_signs must be +/-1')
    mat=[]; offs=[]
    if py.size:
        hmean=ens_point.mean(axis=0)
        H=((ens_point-hmean)/math.sqrt(K-1)).T/point_scale
        d=(hmean-py)/point_scale
        mat.extend([H,-H]);offs.extend([d,-d])
    if bt.size:
        hmean=ens_binary.mean(axis=0)
        H=((ens_binary-hmean)/math.sqrt(K-1)).T/binary_scale
        mat.append(bs[:,None]*H)
        offs.append(bs*(hmean-bt)/binary_scale)
    return (np.vstack(mat) if mat else np.empty((0,K))), (np.concatenate(offs) if offs else np.empty((0,)))


def inverse_sqrt_symmetric(matrix):
    matrix=.5*(matrix+matrix.T)
    vals, vec=np.linalg.eigh(matrix)
    if not np.all(np.isfinite(vals)) or np.min(vals) <= 0:
        raise FloatingPointError('Hessian must be SPD')
    return (vec*(1./np.sqrt(vals)))@vec.T


def analysis_coefficients(Y,c,inflation=1.02,newton_iter=30,grad_tol=1e-7,
                          gap_tol=1e-12):
    if inflation<=0: raise ValueError('inflation must be positive')
    w,H,stats=map_newton_damped(Y,c,newton_iter,grad_tol,gap_tol=gap_tol)
    return w,inflation*inverse_sqrt_symmetric(H),stats


def site_pool(phy_f,lat_stride,lon_stride,nlev=None):
    """Candidate physical locations in deterministic order. [var,lev,lat,lon]."""
    u=np.asarray(phy_f.u)
    if u.ndim!=4: raise ValueError('Expected physical ensemble [K,level,lat,lon]')
    levs=range(u.shape[1] if nlev is None else min(nlev,u.shape[1]))
    return np.asarray([(var,lev,la,lo) for var in (0,1) for lev in levs
                       for la in range(0,u.shape[2],lat_stride)
                       for lo in range(0,u.shape[3],lon_stride)],dtype=np.int32)


def get_ensemble_values(phy_f,sites):
    u=np.asarray(phy_f.u);v=np.asarray(phy_f.v)
    if not len(sites):return np.empty((u.shape[0],0))
    result=np.empty((u.shape[0],len(sites)),dtype=float)
    mask=sites[:,0]==0
    for v_id, arr,sel in ((0,u,mask),(1,v,~mask)):
        inds=sites[sel]
        if len(inds):result[:,sel]=arr[:,inds[:,1],inds[:,2],inds[:,3]]
    return result


def candidate_table(phy_f, sites, thresholds, scale, setting='catalog', threshold_grid=None):
    """Generate (rows [C,5], vals [K,C], variant indices [C]).

    'catalog' thresholds are literal fixed physical units; 'forecast_quantile'
    thresholds are probabilities (changes each cycle).
    """
    values=get_ensemble_values(phy_f,sites)
    if setting=='catalog':
        if threshold_grid is not None:
            grid=np.asarray(threshold_grid,dtype=float)
            th=grid[sites[:,0],sites[:,1],sites[:,2],sites[:,3],:]
            if th.ndim != 2 or th.shape[0] != len(sites):
                raise ValueError('Calibrated catalog dimensions do not match candidate sites')
            if not np.isfinite(th).all(): raise ValueError('Nonfinite calibrated thresholds')
        else:
            th=np.broadcast_to(np.asarray(thresholds,dtype=float),(len(sites),len(thresholds))).copy()
    elif setting=='forecast_quantile':
        th=np.quantile(values,thresholds,axis=0).T
    else:raise ValueError('unknown threshold policy')
    m=th.shape[1]
    rows=np.column_stack([np.repeat(sites,m,axis=0),th.ravel()])
    vals=np.repeat(values,m,axis=1)
    variant=np.tile(np.arange(m,dtype=np.int32),len(sites))
    return rows,vals,variant


def choose_queries(method, candidate_rows, candidate_values, state_X, scale,
                   budget, rng, one_per_site=True, wind_X=None):
    """Return integer row indices, with exactly shared candidate set across rules.

    Methods: random, curvature, eg_proxy, logdet. For all methods, optional
    identical per-site restriction (strict one-per-site by default).
    """
    C=len(candidate_rows)
    if budget==0 or C==0:return np.zeros(0,dtype=int)
    if C!=candidate_values.shape[1]:raise ValueError('candidate shape mismatch')
    K=candidate_values.shape[0]
    if K<2: raise ValueError('K>=2 required')
    anomaly=(candidate_values-candidate_values.mean(axis=0,keepdims=True))/math.sqrt(K-1)
    a=anomaly.T/scale
    z=(candidate_values-candidate_rows[:,4][None,:])/scale
    s=sigmoid(z)
    omega=np.mean(s*(1-s),axis=0)
    variance=np.sum(anomaly*anomaly,axis=0)
    if method=='curvature':
        score=omega*variance/scale**2
    elif method=='eg_proxy':
        G=state_X.T@state_X
        ga=np.einsum('ci,ij,cj->c',a,G,a,optimize=True)
        score=omega*ga/(1+omega*np.sum(a*a,axis=1))
    elif method=='eg_wind':
        # Rank-one A-optimal trace reduction in the same unweighted physical
        # gridded u/v norm used by physical_rmse(). A constant normalization
        # factor 1/(2 * nlev * nlat * nlon) cancels in the query ranking.
        if wind_X is None or wind_X.ndim!=2 or wind_X.shape[1]!=K:
            raise ValueError('wind_X must be the gridded wind anomaly matrix (2*nlev*nlat*nlon, K)')
        G=wind_X.T@wind_X
        ga=np.einsum('ci,ij,cj->c',a,G,a,optimize=True)
        score=omega*ga/(1+omega*np.sum(a*a,axis=1))
    elif method=='eg_empirical':
        # Exact expected posterior trace reduction for discrete prior that
        # gives each of the K forecast members probability 1/K.
        py=np.clip(np.mean(s,axis=0),1e-12,1.-1e-12)
        # x_k = mean + sqrt(K-1)*X[:,k]. Efficiently evaluate in K-space.
        delta=(math.sqrt(K-1)/K)*(s/py[None,:]-(1.-s)/(1.-py[None,:]))
        G=state_X.T@state_X
        score=py*(1.-py)*np.einsum('kc,kl,lc->c',delta,G,delta,optimize=True)
    elif method=='eg_gaussian':
        # Exact identity for the Gaussian coefficient prior, with 16-point
        # Gauss-Hermite approximation of its one-dimensional expectations.
        from numpy.polynomial.hermite import hermgauss
        xx,ww=hermgauss(16)
        c=(candidate_values.mean(axis=0)-candidate_rows[:,4])/scale
        variance=np.sum(a*a,axis=1)
        zz=c[:,None]+np.sqrt(2*variance[:,None])*xx[None,:]
        ss=sigmoid(zz)
        pgauss=np.clip((ss*ww[None,:]).sum(axis=1)/np.sqrt(np.pi),1e-12,1.-1e-12)
        gamma=((ss*(1.-ss))*ww[None,:]).sum(axis=1)/np.sqrt(np.pi)
        G=state_X.T@state_X
        qa=np.einsum('ci,ij,cj->c',a,G,a,optimize=True)
        score=(gamma*gamma/(pgauss*(1-pgauss)))*qa
    elif method=='random':
        score=rng.random(C)
    elif method=='logdet':
        inv=np.eye(K); keep=np.ones(C,dtype=bool); out=[]
        for _ in range(min(budget,C)):
            quad=np.einsum('ci,ij,cj->c',a,inv,a,optimize=True)
            score=np.log1p(np.maximum(omega,0)*np.maximum(quad,0))
            score[~keep]=-np.inf
            j=int(np.argmax(score))
            if not np.isfinite(score[j]):break
            out.append(j)
            if one_per_site:
                keep &= np.any(candidate_rows[:,:4]!=candidate_rows[j,:4],axis=1)
            else:keep[j]=False
            h=omega[j];v=inv@a[j];d=1+h*(a[j]@v)
            inv-=h/d*np.outer(v,v)
            inv=.5*(inv+inv.T)
        return np.asarray(out,dtype=int)
    else:raise ValueError(f'Unknown scoring rule: {method}')
    order=np.argsort(-score,kind='stable');out=[];used=set()
    for j in order:
        site=tuple(candidate_rows[j,:4].astype(int))
        if one_per_site and site in used:continue
        out.append(int(j));used.add(site)
        if len(out)==budget:break
    return np.asarray(out,dtype=int)
