"""Section 3f reference implementation: small dense Gaussian-copula catalogues.
Logistic marginals, full positive-definite correlation matrix. Exact outcome
enumeration, numerically integrated Gaussian rectangle probabilities. This is
not a scalable large-catalogue solver. Localization is deliberately excluded.
"""
import itertools
import numpy as np
from scipy.special import expit, log_expit, ndtri_exp, log_ndtr, ndtr
from scipy.integrate import quad
from scipy.stats import multivariate_normal
from scipy.optimize import minimize
from aqd_design import conditional_gains


def normal_cdf(b,C):
    """CDF of N(0,C); deterministic quadrature for dimension 2."""
    n=len(b)
    if n==0:return 1.
    if n==1:return float(ndtr(b[0]))
    if n==2:
        rho=C[0,1]; s=np.sqrt(1-rho*rho)
        return float(quad(lambda t: np.exp(-t*t/2)/np.sqrt(2*np.pi)*ndtr((b[1]-rho*t)/s),
                          -np.inf,b[0],epsabs=1e-12,epsrel=1e-9)[0])
    # Numerical MVN integration, fixed RNG for reproducibility (SciPy >= 1.15).
    return float(multivariate_normal.cdf(b,mean=np.zeros(n),cov=C,
                 maxpts=100000*n,abseps=1e-8,releps=1e-7,rng=np.random.default_rng(913)))


def rect(z,C,outcome,gradient=False):
    """L(o|x) and optional analytic derivative w.r.t. standardized z.
    Convert lower/upper rectangle to a signed upper rectangle.
    dPhi_d/db_i = phi(b_i) * conditional normal CDF of the other bounds.
    """
    z=np.asarray(z,dtype=float); o=np.asarray(outcome,dtype=int); n=len(z)
    if n==0:return (1.,np.zeros(0)) if gradient else 1.
    # c=Phi^-1(sigmoid(-z)); symmetry avoids rounding 1-small to 1.
    c=np.where(z>=0,ndtri_exp(log_expit(-z)),-ndtri_exp(log_expit(z)))
    sign=1-2*o; b=sign*c; R=sign[:,None]*C*sign[None,:]
    prob=normal_cdf(b,R)
    if not gradient:return prob
    # dc/dz = -sigmoid(z)*sigmoid(-z)/phi(c).
    dc=-np.exp(log_expit(z)+log_expit(-z)+.5*c*c+.5*np.log(2*np.pi))
    g=np.zeros(n)
    for i in range(n):
        ix=np.arange(n)!=i
        r=R[ix,i]; cov=R[np.ix_(ix,ix)]-np.outer(r,r)
        sd=np.sqrt(np.diag(cov))
        conditional=(b[ix]-r*b[i])/sd
        cc=cov/sd[:,None]/sd[None,:]
        g[i]=np.exp(-.5*b[i]**2)/np.sqrt(2*np.pi)*normal_cdf(conditional,cc)*sign[i]*dc[i]
    return prob,g


class CopulaDesign:
    def __init__(self, values,thresholds,scale,C,loss_gram=None,max_selected=5):
        V=np.asarray(values,dtype=float); self.K,self.N=V.shape
        scale=np.broadcast_to(scale,(self.N,)); self.C=np.asarray(C,dtype=float)
        if (self.C.shape!=(self.N,self.N) or not np.allclose(self.C,self.C.T)
            or not np.allclose(np.diag(self.C),1) or np.any(scale<=0)):
            raise ValueError('invalid correlation or scale')
        np.linalg.cholesky(self.C) # strict positive-definite scope
        self.z=(V-np.asarray(thresholds)[None,:])/scale
        self.zmean=self.z.mean(axis=0)
        self.a=((V-V.mean(axis=0))/np.sqrt(self.K-1)/scale).T
        self.G=loss_gram; self.cap=max_selected; self.cache={}

    def tables(self, selected, fisher=False):
        S=tuple(sorted(selected)); key=(S,fisher)
        if key in self.cache:return self.cache[key]
        if len(S)>self.cap:raise ValueError('dense reference budget exceeded')
        c=self.C[np.ix_(S,S)]; os=list(itertools.product((0,1),repeat=len(S)))
        P=np.empty((len(os),self.K)); M=np.zeros((self.K,self.K))
        for j,o in enumerate(os):
            for k in range(self.K):
                if fisher:
                    p,grad=rect(self.z[k,list(S)],c,o,True)
                    v=grad@self.a[list(S)]
                    if p>0:M+=np.outer(v,v)/(p*self.K)
                else:p=rect(self.z[k,list(S)],c,o)
                P[j,k]=p
        if not np.allclose(P.sum(axis=0),1,atol=2e-5,rtol=0):
            raise ArithmeticError('rectangle probabilities failed normalization')
        self.cache[key]=(P,M)
        return P,M

    def utility(self,method,selected):
        if method=='a_ind':return sum(self.utility('a_joint',[q]) for q in selected)
        if method=='a_joint':
            P,_=self.tables(selected)
            total=P.sum(axis=1); use=total>0
            w=P[use]/total[use,None]
            return float(np.sum(total[use]/self.K*np.einsum('ok,kl,ol->o',w,self.G,w)))
        if method=='d':
            _,M=self.tables(selected,True)
            return float(np.linalg.slogdet(np.eye(self.K)+M)[1])
        raise ValueError(method)

    def select(self,method,budget,groups=None):
        if budget>self.cap:raise ValueError('dense reference budget exceeded')
        groups=np.arange(self.N) if groups is None else np.asarray(groups)
        S=[]; available=np.ones(self.N,dtype=bool)
        for _ in range(budget):
            ids=np.flatnonzero(available)
            if not len(ids):break
            base=self.utility(method,S)
            q=int(ids[np.argmax([self.utility(method,S+[int(i)])-base for i in ids])])
            S.append(q); available &= groups!=groups[q]
        return np.array(S,dtype=int)

    def sample(self,z,selected,rng):
        S=list(selected); g=rng.multivariate_normal(np.zeros(len(S)),self.C[np.ix_(S,S)])
        # eta/sigma = logit(Phi(g)); stable in both tails.
        eta=log_ndtr(g)-log_ndtr(-g)
        return (np.asarray(z)+eta>0).astype(int)

    def analysis(self,selected,outcome,point_Y=None,point_c=None):
        """eq:joint_ida_cost. Optional independent paired-logistic point cost.
        Return MAP and symmetric Laplace transform, fail if Hessian not PD.
        No silent replacement by Fisher information or eigenvalue clipping.
        """
        S=list(selected); C=self.C[np.ix_(S,S)]; a=self.a[S]; mu=self.zmean[S]
        Y=np.zeros((0,self.K)) if point_Y is None else np.asarray(point_Y)
        c=np.zeros(0) if point_c is None else np.asarray(point_c)
        def fg(w):
            p,g=rect(mu+a@w,C,outcome,True)
            if not p>0:raise ArithmeticError('rectangle underflow at MAP iterate')
            z=Y@w-c
            return .5*w@w-np.log(p)+np.logaddexp(0,-z).sum(), w-(g@a)/p-Y.T@expit(-z)
        opt=minimize(fg,np.zeros(self.K),jac=True,method='BFGS',options={'gtol':1e-8,'maxiter':300})
        if np.linalg.norm(fg(opt.x)[1])>1e-6:raise RuntimeError('dependent MAP did not converge: '+str(opt.message))
        w=opt.x; h=1e-4; I=np.eye(self.K)
        H=np.column_stack([(fg(w+h*v)[1]-fg(w-h*v)[1])/(2*h) for v in I]); H=(H+H.T)*.5
        eig,Q=np.linalg.eigh(H)
        if eig.min()<=0:raise RuntimeError('Laplace Hessian is not positive definite')
        return w,(Q/np.sqrt(eig))@Q.T
