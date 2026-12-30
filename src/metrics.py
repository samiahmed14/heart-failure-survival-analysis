"""Harrell concordance and right-censoring-aware evaluation."""
import numpy as np
from .methods import km,step
def cindex(t,e,risk):
    t=np.asarray(t);e=np.asarray(e,bool);r=np.asarray(risk)
    pair=e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:]))
    if not pair.any():return float("nan")
    return float(((r[:,None]>r[None,:]+1e-8)*pair+.5*(np.abs(r[:,None]-r[None,:])<=1e-8)*pair).sum()/pair.sum())
def bootstrap_ci(t,e,risk,n=1000,seed=42):
    t=np.asarray(t);e=np.asarray(e);risk=np.asarray(risk)
    rng=np.random.default_rng(seed);scores=[]
    for _ in range(n):
        ii=rng.integers(0,len(t),len(t));s=cindex(t[ii],e[ii],risk[ii])
        if np.isfinite(s):scores.append(s)
    if len(scores)<.9*n:raise ValueError("Insufficient comparable bootstrap samples")
    return np.quantile(scores,[.025,.975])
def scores(train_t,train_e,test_t,test_e,risk,prob,horizons,auc_horizons):
    t=np.asarray(test_t);e=np.asarray(test_e,bool);risk=np.asarray(risk)
    censor=km(train_t,~np.asarray(train_e,bool))
    G=lambda q,left=False:step(censor[:,0],censor[:,1],q,1.,left)
    if np.any(G(horizons)<=0):raise ValueError("Censoring support exhausted")
    w_event=np.zeros(len(t));ev=e&(t<=max(max(horizons),max(auc_horizons)));den=G(t[ev],True)
    if np.any(den<=0):raise ValueError("Event outside censoring support")
    w_event[ev]=1/den
    bs=[]
    for j,h in enumerate(horizons):
        case=(t<=h)&e;ctrl=t>h
        bs.append(np.sum(w_event[case]*prob[case,j]**2)+np.sum((1-prob[ctrl,j])**2)/G(np.array([h]))[0])
    bs=np.array(bs)/len(t);ibs=float(np.trapezoid(bs,horizons)/(horizons[-1]-horizons[0]))
    auc=[]
    for h in auc_horizons:
        a=np.where((t<=h)&e)[0];b=np.where(t>h)[0]
        if not len(a) or not len(b):raise ValueError("No cases or controls at horizon")
        dif=risk[a,None]-risk[b][None,:]
        auc.append(float(np.sum(w_event[a,None]*((dif>1e-8)+.5*(abs(dif)<=1e-8)))/(w_event[a].sum()*len(b))))
    k=km(t,e);s=step(k[:,0],k[:,1],auc_horizons);weights=-np.diff(np.r_[1.,s])
    return np.asarray(auc),bs,float(np.average(auc,weights=weights)),ibs
