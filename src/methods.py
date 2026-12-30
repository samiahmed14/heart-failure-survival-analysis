"""Kaplan-Meier, log-rank, Efron Cox PH and parametric AFT from NumPy/SciPy."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2,norm
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

def step(times,values,q,initial=1.,left=False):
    ix=np.searchsorted(times,np.asarray(q),side="left" if left else "right")-1
    out=np.full(ix.shape,initial,dtype=float)
    ok=ix>=0;out[ok]=np.asarray(values)[ix[ok]]
    return out

def km(t,e):
    t=np.asarray(t,float);e=np.asarray(e,bool)
    u=np.unique(t);surv=1.;g=0.;rows=[]
    for x in u:
        n=np.sum(t>=x);d=np.sum((t==x)&e)
        surv*=1-d/n
        if n>d and d:g+=d/(n*(n-d))
        if 0<surv<1:
            z=np.log(-np.log(surv));se=np.sqrt(g)/abs(np.log(surv))
            lo=np.exp(-np.exp(z+1.96*se));hi=np.exp(-np.exp(z-1.96*se))
        else:lo=hi=surv
        rows.append((x,surv,lo,hi,n,d))
    return np.asarray(rows,float)

def logrank(t,e,group):
    t=np.asarray(t);e=np.asarray(e,bool);g=np.asarray(group,bool)
    delta=var=0.
    for u in np.unique(t[e]):
        risk=t>=u;death=(t==u)&e;n=risk.sum();n1=(risk&g).sum();d=death.sum();d1=(death&g).sum()
        delta+=d1-d*n1/n
        if n>1:var+=d*(n-d)*n1*(n-n1)/(n*n*(n-1))
    stat=delta*delta/var if var>0 else 0.
    return float(stat),float(chi2.sf(stat,1))

class CoxPH:
    def __init__(self,penalty=0.):self.penalty=penalty
    def fit(self,X,t,e):
        X=np.asarray(X,float);t=np.asarray(t,float);e=np.asarray(e,bool);self.scaler=StandardScaler().fit(X);z=self.scaler.transform(X)
        risks=[(np.where(t>=u)[0],np.where((t==u)&e)[0]) for u in np.unique(t[e])]
        def objective(b,hessian=False):
            eta=z@b; loss=.5*self.penalty*len(z)*np.dot(b,b);grad=self.penalty*len(z)*b;hess=np.eye(len(b))*self.penalty*len(z)
            for r,d in risks:
                shift=eta[r].max();w=np.exp(eta[r]-shift);wd=np.exp(eta[d]-shift);zr=z[r];zd=z[d];k=len(d)
                loss-=eta[d].sum();grad-=zd.sum(0)
                a=w.sum();a1=w@zr;da=wd.sum();da1=wd@zd
                if hessian:a2=(zr.T*w)@zr;da2=(zd.T*wd)@zd
                for j in range(k):
                    frac=j/k;den=a-frac*da;mean=(a1-frac*da1)/den
                    loss+=np.log(den)+shift;grad+=mean
                    if hessian:hess+=(a2-frac*da2)/den-np.outer(mean,mean)
            return (loss,grad,hess) if hessian else (loss,grad)
        opt=minimize(objective,np.zeros(z.shape[1]),jac=True,method="BFGS",options={"maxiter":250,"gtol":1e-6})
        if np.linalg.norm(opt.jac)>1e-3:raise RuntimeError(f"Cox optimization failed: {opt.message}")
        self.beta=opt.x;self.coef=self.beta/self.scaler.scale_
        self.se=np.sqrt(np.diag(np.linalg.inv(objective(self.beta,True)[2])))/self.scaler.scale_
        eta=z@self.beta;self.times=np.unique(t[e]);self.baseline=np.cumsum([np.sum((t==u)&e)/np.exp(eta[t>=u]).sum() for u in self.times]);return self
    def predict(self,X):return self.scaler.transform(np.asarray(X,float))@self.beta
    def survival(self,X,times):
        return np.exp(-np.exp(self.predict(X))[:,None]*step(self.times,self.baseline,times,0.)[None,:])

def aft(X,t,e,weibull=True):
    X=np.asarray(X,float);t=np.asarray(t,float);e=np.asarray(e,float);sc=StandardScaler().fit(X)
    z=np.c_[np.ones(len(X)),sc.transform(X)];logt=np.log(t);p=z.shape[1]
    def fun(theta):
        b=theta[:p];shape=np.exp(theta[p]) if weibull else 1.;w=logt-z@b;q=np.exp(np.clip(shape*w,-700,700))
        nll=np.sum(q-e*(np.log(shape)-logt+shape*w))
        grad=shape*z.T@(e-q)
        if weibull:grad=np.r_[grad,np.sum((q-e)*shape*w-e)]
        return nll,grad
    init=np.r_[np.log(np.median(t)),np.zeros(p-1),0.] if weibull else np.r_[np.log(np.median(t)),np.zeros(p-1)]
    fit=minimize(fun,init,jac=True,method="BFGS",options={"maxiter":500,"gtol":1e-6})
    if np.linalg.norm(fit.jac)>1e-3:raise RuntimeError("AFT optimization failed")
    # Central finite difference of analytic gradient for observed information.
    cols=[]
    for i in range(len(fit.x)):
        h=1e-4;v=np.zeros(len(fit.x));v[i]=h
        cols.append((fun(fit.x+v)[1]-fun(fit.x-v)[1])/(2*h))
    H=np.column_stack(cols);cov=np.linalg.inv((H+H.T)/2)
    M=np.eye(p);M[0,1:]=-sc.mean_/sc.scale_;M[1:,1:]=np.diag(1/sc.scale_)
    b=M@fit.x[:p];se=np.sqrt(np.diag(M@cov[:p,:p]@M.T));shape=np.exp(fit.x[p]) if weibull else 1.
    return {"coef":b,"se":se,"shape":shape,"loglik":-fit.fun,"aic":2*len(fit.x)+2*fit.fun}
