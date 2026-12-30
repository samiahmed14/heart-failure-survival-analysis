"""Compact educational random survival forest: bootstrap, log-rank splits, KM leaves.
Not an exact implementation of scikit-survival. Candidate split thresholds are quantiles.
"""
import numpy as np
from .methods import km,step
class SurvivalForest:
    def __init__(self,n_estimators=64,max_depth=4,min_leaf=8,seed=42):
        self.n_estimators=n_estimators;self.max_depth=max_depth;self.min_leaf=min_leaf;self.seed=seed
    def fit(self,X,t,e):
        X=np.asarray(X,float);t=np.asarray(t,float);e=np.asarray(e,bool);rng=np.random.default_rng(self.seed)
        self.times=np.unique(t[e]);self.trees=[]
        def grow(x,tt,ee,depth):
            if depth>=self.max_depth or len(tt)<2*self.min_leaf or ee.sum()<3:
                k=km(tt,ee);return ("leaf",k[:,0],k[:,1])
            u=np.unique(tt[ee]);R=tt[None,:]>=u[:,None];D=(tt[None,:]==u[:,None])&ee[None,:]
            n=R.sum(1);d=D.sum(1);best=None
            for f in rng.choice(x.shape[1],max(1,int(np.sqrt(x.shape[1]))),replace=False):
                vals=np.unique(x[:,f])
                if len(vals)<2:continue
                thresholds=(vals[:-1]+vals[1:])/2
                if len(thresholds)>9:thresholds=thresholds[np.linspace(0,len(thresholds)-1,9).astype(int)]
                left=x[:,f,None]<=thresholds[None,:];eligible=(left.sum(0)>=self.min_leaf)&(left.sum(0)<=len(tt)-self.min_leaf)
                if not eligible.any():continue
                n1=R.astype(float)@left;d1=D.astype(float)@left
                exp=d[:,None]*n1/n[:,None];den=n[:,None]**2*np.maximum(n[:,None]-1,1)
                var=(d*(n-d))[:,None]*n1*(n[:,None]-n1)/den
                v=var.sum(0);score=np.divide((d1-exp).sum(0)**2,v,out=np.zeros_like(v),where=v>0)
                score[~eligible]=-1;j=int(np.argmax(score))
                if score[j]>0 and (best is None or score[j]>best[0]):best=(score[j],f,float(thresholds[j]),left[:,j])
            if best is None:
                k=km(tt,ee);return ("leaf",k[:,0],k[:,1])
            _,f,c,l=best;return ("split",f,c,grow(x[l],tt[l],ee[l],depth+1),grow(x[~l],tt[~l],ee[~l],depth+1))
        for _ in range(self.n_estimators):
            i=rng.integers(0,len(t),len(t));self.trees.append(grow(X[i],t[i],e[i],0))
        return self
    def _leaf(self,tree,row):
        while tree[0]=="split":tree=tree[3] if row[tree[1]]<=tree[2] else tree[4]
        return tree
    def survival(self,X,times):
        X=np.asarray(X,float);out=np.zeros((len(X),len(times)))
        for tree in self.trees:
            for i,row in enumerate(X):
                _,t,s=self._leaf(tree,row);out[i]+=step(t,s,times)
        return out/len(self.trees)
    def predict(self,X):
        return np.sum(1-self.survival(X,self.times),axis=1)
