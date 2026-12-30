"""Make report-ready figures from supplied results and regenerated estimates."""
from .data import ROOT,load_data
from .methods import km,logrank
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","figure.dpi":160,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","text.color":"#17344a","axes.labelcolor":"#17344a","xtick.color":"#40586a","ytick.color":"#40586a"})
OUT=ROOT/"results"/"figures";OUT.mkdir(exist_ok=True)
def save(fig,name):
    fig.tight_layout();fig.savefig(OUT/name,bbox_inches="tight",facecolor="white");plt.close(fig)
def main():
    d=load_data();k=km(d.time,d.DEATH_EVENT)
    fig,ax=plt.subplots(figsize=(8.5,4.5))
    ax.step(np.r_[0,k[:,0]],np.r_[1,k[:,1]],where="post",color="#147d82",lw=2)
    ax.fill_between(np.r_[0,k[:,0]],np.r_[1,k[:,2]],np.r_[1,k[:,3]],step="post",alpha=.15,color="#147d82",label="95% log-log CI")
    ax.axhline(.5,color="#8796a3",ls="--",lw=1);ax.set(xlabel="Follow-up (days)",ylabel="Estimated survival",ylim=(0,1.04),title="Overall Kaplan–Meier survival");ax.legend();save(fig,"overall_km.png")
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,(label,g) in zip(axes.flat,[("Diabetes",d.diabetes),("High blood pressure",d.high_blood_pressure),("Sex",d.sex),("Ejection fraction > 38%",d.ejection_fraction>38)]):
        p=logrank(d.time,d.DEATH_EVENT,g)[1]
        for val,col in [(0,"#355c93"),(1,"#d17b35")]:
            q=d[np.asarray(g)==val];k=km(q.time,q.DEATH_EVENT);ax.step(np.r_[0,k[:,0]],np.r_[1,k[:,1]],where="post",lw=1.8,label=f"Group {val} (n={len(q)})",color=col)
        ax.set(xlabel="Follow-up (days)",ylabel="Survival",ylim=(.35,1.03),title=f"{label} | p = {p:.3g}");ax.legend(fontsize=8);ax.grid(alpha=.1)
    save(fig,"grouped_km.png")
    h=pd.read_csv(ROOT/"results/original/Table_3_clinical_cox.csv").sort_values("Hazard ratio")
    fig,ax=plt.subplots(figsize=(8,4.8));hr=h["Hazard ratio"].to_numpy();y=np.arange(len(h))
    ax.errorbar(hr,y,xerr=np.vstack([hr-h["95% CI lower"],h["95% CI upper"]-hr]),fmt="o",color="#147d82",capsize=4)
    ax.axvline(1,color="#929eaa",ls="--");ax.set_yticks(y,h.Variable.str.replace("_"," "));ax.set(xscale="log",xlabel="Hazard ratio (log scale), 95% CI",title="Adjusted clinical Cox associations");save(fig,"clinical_hazard_ratios.png")
    q=pd.read_csv(ROOT/"results/original/Table_6_final_performance.csv")
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.5),sharey=True)
    for ax,col,title in zip(axes,["C-index","Mean time-dependent AUC","Integrated Brier Score"],["Concordance ↑","Mean dynamic AUC ↑","Integrated Brier ↓"]):
        arr=q[col];ax.barh(q.Model,arr,color=["#a2bdce","#147d82","#a2bdce"])
        for i,v in enumerate(arr):ax.text(v+.009,i,f"{v:.3f}",va="center",fontsize=9)
        ax.set_xlim(0,1.0 if col!="Integrated Brier Score" else .24);ax.set_title(title);ax.grid(axis="x",alpha=.14);ax.set_axisbelow(True)
    axes[0].invert_yaxis();fig.suptitle("Original holdout benchmark • 75 patients / 24 events",fontsize=14);save(fig,"original_model_comparison.png")
    for stem,label in [("auc","Dynamic AUC"),("brier","IPCW Brier score")]:
        f=ROOT/"results"/"reproduced"/(stem+".csv")
        if not f.exists():continue
        q=pd.read_csv(f);fig,ax=plt.subplots(figsize=(8,4.5))
        for col,color in zip(q.columns[1:],["#355c93","#147d82","#d17b35"]):ax.plot(q.Days,q[col],marker="o",ms=3,label=col,color=color)
        ax.set(xlabel="Follow-up (days)",ylabel=label,title=f"New benchmark: {label} over time");ax.legend(fontsize=9);ax.grid(alpha=.15);save(fig,f"reproduced_{stem}.png")
if __name__=="__main__":main()
