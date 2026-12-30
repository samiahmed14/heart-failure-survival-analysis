"""A small neural Cox model: tanh hidden layer, Breslow loss, Adam, early stopping."""
import numpy as np
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from .methods import step
class NeuralCox:
    def __init__(self,seed=42):self.seed=seed
    def fit(self,X,t,e):
        X=np.asarray(X,float);t=np.asarray(t,float);e=np.asarray(e,bool)
        a,b=train_test_split(np.arange(len(t)),test_size=.2,stratify=e,random_state=self.seed)
        self.scaler=StandardScaler().fit(X[a]);x=self.scaler.transform(X[a]);v=self.scaler.transform(X[b])
        rng=np.random.default_rng(self.seed);W=rng.normal(0,np.sqrt(2/(X.shape[1]+12)),(X.shape[1],12));bias=np.zeros(12);w=rng.normal(0,.2,12)
        params=[W,bias,w];m=[np.zeros_like(q) for q in params];s=[np.zeros_like(q) for q in params]
        def prep(tt,ee):
            u=np.unique(tt[ee]);return tt[None,:]>=u[:,None],np.array([(ee&(tt==j)).sum() for j in u]),ee
        def calc(z,info,grad=False):
            mask,n,ev=info;h=np.tanh(z@W+bias);r=h@w;masked=np.where(mask,r[None,:],-np.inf);ld=logsumexp(masked,axis=1);loss=-(r@ev-n@ld)/ev.sum()+.002*np.sum(W**2)
            if not grad:return loss
            dr=((-ev.astype(float))+n@np.exp(masked-ld[:,None]))/ev.sum()
            dh=dr[:,None]*w[None,:]*(1-h*h)
            return loss,[z.T@dh+.004*W,dh.sum(0),h.T@dr]
        tr=prep(t[a],e[a]);va=prep(t[b],e[b]);best=float("inf");stale=0;self.history=[]
        for epoch in range(1,301):
            _,g=calc(x,tr,True)
            for i,p in enumerate(params):
                m[i]=.9*m[i]+.1*g[i];s[i]=.999*s[i]+.001*g[i]**2;p-=.004*(m[i]/(1-.9**epoch))/(np.sqrt(s[i]/(1-.999**epoch))+1e-8)
            l=calc(v,va);self.history.append([float(calc(x,tr)),float(l)])
            if l<best-1e-5:best=l;best_params=[p.copy() for p in params];stale=0
            else:stale+=1
            if stale>=25:break
        self.W,self.bias,self.w=best_params
        r=self.predict(X[a]);tt=t[a];ee=e[a];self.times=np.unique(tt[ee]);self.baseline=np.cumsum([np.sum((tt==u)&ee)/np.exp(r[tt>=u]).sum() for u in self.times]);return self
    def predict(self,X):return np.tanh(self.scaler.transform(np.asarray(X,float))@self.W+self.bias)@self.w
    def survival(self,X,times):
        return np.exp(-np.exp(self.predict(X))[:,None]*step(self.times,self.baseline,times,0.)[None,:])
