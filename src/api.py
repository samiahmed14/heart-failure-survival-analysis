"""Local-only demonstration of the fitted research model, not a clinical API."""
from pathlib import Path
import json
from functools import lru_cache
import numpy as np
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from .data import ROOT,BINARY
from .methods import step
app=FastAPI(title="Heart failure survival research demo",version="1.0",description="Unvalidated academic demonstration. Do not use for diagnosis, prognosis or treatment decisions.")
@lru_cache(maxsize=1)
def artifact():
    p=ROOT/"models"/"cox_model.json"
    if not p.exists():raise HTTPException(503,"Run python -m src.run first.")
    return json.loads(p.read_text())
class Example(BaseModel):
    features:dict[str,float]
    days:list[float]=[30,90,180,240]
@app.get("/health")
def health():return {"status":"ok","model_available":(ROOT/"models"/"cox_model.json").exists()}
@app.get("/schema")
def schema():return {"features":artifact()["features"],"maximum_days":artifact()["max_training_followup"],"purpose":"research only"}
@app.post("/survival")
def survival(example:Example):
    a=artifact();keys=a["features"]
    if set(example.features)!=set(keys):raise HTTPException(422,"Provide exactly the feature names from /schema")
    x=np.array([example.features[k] for k in keys]);days=np.array(example.days,float)
    if not np.isfinite(x).all() or not len(days) or len(days)>100 or not np.isfinite(days).all() or np.any(days<0) or np.any(days>a["max_training_followup"]):
        raise HTTPException(422,"Invalid values or unsupported follow-up time")
    if any(example.features[k] not in (0,1) for k in BINARY):raise HTTPException(422,"Binary predictors must be 0 or 1")
    z=(x-np.asarray(a["mean"]))/a["scale"]
    log_risk=float(z@np.asarray(a["beta"]))
    if abs(log_risk)>30:raise HTTPException(422,"Input is outside numerical support")
    S=np.exp(-np.exp(log_risk)*step(a["times"],a["baseline"],days,0))
    return {"days":days.tolist(),"model_survival_estimate":S.tolist(),"warning":"Academic research only; not a clinically validated individual prognosis."}
