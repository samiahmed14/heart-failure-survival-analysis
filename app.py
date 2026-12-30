"""Streamlit cohort and benchmark explorer."""
from pathlib import Path
import pandas as pd
import streamlit as st
R=Path(__file__).resolve().parent
st.set_page_config(page_title="Heart failure | Survival analysis",layout="wide")
st.title("Heart failure survival analysis")
st.caption("Censoring-aware statistics · Survival ML benchmark")
st.warning("Research only. Not a validated clinical tool.")
for col,label,val in zip(st.columns(4),["Patients","Deaths","Censored","Held-out patients"],[299,96,203,75]):col.metric(label,val)
mode=st.radio("Benchmark",["Original study","New independent run"],horizontal=True)
path=R/"results"/("original/Table_6_final_performance.csv" if mode=="Original study" else "reproduced/performance.csv")
q=pd.read_csv(path);metric=st.selectbox("Performance metric",["C-index","Mean time-dependent AUC","Integrated Brier Score"])
st.bar_chart(q.set_index("Model")[[metric]])
st.dataframe(q,hide_index=True);st.download_button("Download benchmark CSV",q.to_csv(index=False),"benchmark.csv")
st.subheader("Kaplan-Meier subgroup analysis")
st.image(str(R/"results/figures/grouped_km.png"))
st.dataframe(pd.read_csv(R/"results/original/Table_2_logrank.csv"),hide_index=True)
st.subheader("Adjusted hazard ratios")
st.image(str(R/"results/figures/clinical_hazard_ratios.png"))
st.caption("Full-cohort associations, not causal effects. Ejection fraction showed evidence of a PH violation in the original analysis.")
