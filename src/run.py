"""Run a reproducible, lightweight survival analysis and prediction benchmark."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold
from .data import ROOT,DATA,FEATURES,CLINICAL,TIME,EVENT,load_data,split
from .methods import CoxPH,aft,km,logrank
from .forest import SurvivalForest
from .neural import NeuralCox
from .metrics import cindex,bootstrap_ci,scores

def run(path=DATA,out=ROOT/"results"/"reproduced",trees=64):
    d=load_data(path);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    t=d[TIME].to_numpy();e=d[EVENT].to_numpy(bool)
    k=km(t,e);pd.DataFrame(k,columns=["days","survival","ci_low","ci_high","at_risk","events"]).to_csv(out/"kaplan_meier.csv",index=False)
    groups={"Diabetes":d.diabetes,"High blood pressure":d.high_blood_pressure,"Sex":d.sex,"Ejection fraction > 38%":d.ejection_fraction>38}
    pd.DataFrame([{"Group":name,"Chi-square":logrank(t,e,g)[0],"p":logrank(t,e,g)[1]} for name,g in groups.items()]).to_csv(out/"logrank.csv",index=False)
    clin=CoxPH().fit(d[CLINICAL],t,e)
    def ratios(names,b,se,label):
        return pd.DataFrame({"Variable":names,label:np.exp(b),"CI lower":np.exp(b-1.96*se),"CI upper":np.exp(b+1.96*se),"p":2*norm.sf(abs(b/se))})
    ratios(CLINICAL,clin.coef,clin.se,"Hazard ratio").to_csv(out/"clinical_cox.csv",index=False)
    fits={name:aft(d[CLINICAL],t,e,wb) for name,wb in [("Exponential AFT",False),("Weibull AFT",True)]}
    pd.DataFrame([{"Model":name,"Full log likelihood":a["loglik"],"Full AIC":a["aic"],"shape":a["shape"]} for name,a in fits.items()]).to_csv(out/"parametric_aic.csv",index=False)
    a=fits["Weibull AFT"];ratios(["Intercept",*CLINICAL],a["coef"],a["se"],"Time ratio").to_csv(out/"weibull.csv",index=False)
    train,test=split(d);X=train[FEATURES].to_numpy();Y=test[FEATURES].to_numpy();tt=train[TIME].to_numpy();ee=train[EVENT].to_numpy(bool);vt=test[TIME].to_numpy();ve=test[EVENT].to_numpy(bool)
    c=CoxPH(.01).fit(X,tt,ee);print("Cox fitted",flush=True)
    # Training-only CV chooses from two depth/leaf configurations using smaller forests.
    cv=StratifiedKFold(3,shuffle=True,random_state=42);search=[]
    for depth,leaf in [(3,8),(5,5)]:
        vals=[]
        for a,b in cv.split(X,ee):
            m=SurvivalForest(max(16,trees//2),depth,leaf).fit(X[a],tt[a],ee[a]);vals.append(cindex(tt[b],ee[b],m.predict(X[b])))
        search.append({"depth":depth,"leaf":leaf,"cv_cindex":float(np.mean(vals))})
    best=max(search,key=lambda a:a["cv_cindex"]);rf=SurvivalForest(trees,best["depth"],best["leaf"]).fit(X,tt,ee);print("Survival forest fitted",flush=True)
    n=NeuralCox().fit(X,tt,ee);print("Neural Cox fitted",flush=True)
    horizons=np.arange(30.,241.,10.);auc_h=np.array([30.,90.,180.,240.]);rows=[];auc_table={"Days":auc_h};brier_table={"Days":horizons}
    for name,m in [("Cox PH",c),("Survival Forest (educational)",rf),("Neural Cox (NumPy)",n)]:
        p=m.survival(Y,horizons);risk=m.predict(Y)
        assert np.all(np.isfinite(p)) and np.all((p>=0)&(p<=1)) and np.all(np.diff(p,axis=1)<=1e-8)
        lo,hi=bootstrap_ci(vt,ve,risk);auc,bs,mean,ibs=scores(tt,ee,vt,ve,risk,p,horizons,auc_h)
        rows.append({"Model":name,"C-index":cindex(vt,ve,risk),"CI lower":lo,"CI upper":hi,"Mean time-dependent AUC":mean,"Integrated Brier Score":ibs})
        auc_table[name]=auc;brier_table[name]=bs
    pd.DataFrame(rows).to_csv(out/"performance.csv",index=False);pd.DataFrame(auc_table).to_csv(out/"auc.csv",index=False);pd.DataFrame(brier_table).to_csv(out/"brier.csv",index=False);pd.DataFrame(n.history,columns=["training","validation"]).to_csv(out/"neural_training.csv",index=False)
    pd.DataFrame(search).to_csv(out/"forest_cv.csv",index=False)
    # Portable, non-pickle model artifact for the research API.
    artifact={"features":FEATURES,"mean":c.scaler.mean_.tolist(),"scale":c.scaler.scale_.tolist(),"beta":c.beta.tolist(),"times":c.times.tolist(),"baseline":c.baseline.tolist(),"max_training_followup":float(tt.max())}
    (ROOT/"models").mkdir(exist_ok=True);(ROOT/"models"/"cox_model.json").write_text(json.dumps(artifact,indent=2))
    (out/"metadata.json").write_text(json.dumps({"training_patients":len(train),"test_patients":len(test),"training_events":int(ee.sum()),"test_events":int(ve.sum()),"seed":42,"forest_config":best,"forest_trees":trees,"note":"Independent lightweight implementation; not exact lifelines, scikit-survival or TensorFlow reproduction. Original study metrics remain separate."},indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,default=DATA);p.add_argument("--out",type=Path,default=ROOT/"results"/"reproduced");p.add_argument("--trees",type=int,default=64);a=p.parse_args();run(a.data,a.out,a.trees)
