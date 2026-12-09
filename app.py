import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from src.features import prepare_features
from src.train import train_models

st.set_page_config(page_title="PAIMANA AI Early Warning", layout="wide")
st.title("PAIMANA AI Infrastructure Project Early Warning System")
st.caption("Prototype • Open-source predictive analytics • Demo data only")

DATA=Path("data/projects.csv")
MODEL_DIR=Path("models")
df=pd.read_csv(DATA)
if not (MODEL_DIR/"cost_model.pkl").exists():
    train_models(df)

cost_model=joblib.load(MODEL_DIR/"cost_model.pkl")
delay_model=joblib.load(MODEL_DIR/"delay_model.pkl")
feature_cols=joblib.load(MODEL_DIR/"feature_columns.pkl")

st.sidebar.header("Project filters")
sector=st.sidebar.selectbox("Sector",["All"]+sorted(df["sector"].unique().tolist()))
filtered=df if sector=="All" else df[df.sector==sector]
st.sidebar.metric("Projects shown",len(filtered))

X=prepare_features(filtered)
X=X.reindex(columns=feature_cols,fill_value=0)
filtered=filtered.copy()
filtered["Predicted cost overrun (%)"]=cost_model.predict(X).clip(0)
filtered["Predicted delay (months)"]=delay_model.predict(X).clip(0)
filtered["Risk score"]=np.clip(filtered["Predicted cost overrun (%)"]*0.45+filtered["Predicted delay (months)"]*2.5,0,100)
filtered["Risk level"]=pd.cut(filtered["Risk score"],[-1,30,60,100],labels=["Low","Medium","High"])

a,b,c,d=st.columns(4)
a.metric("Projects monitored",len(filtered))
b.metric("High-risk projects",int((filtered["Risk level"]=="High").sum()))
c.metric("Mean predicted cost overrun",f'{filtered["Predicted cost overrun (%)"].mean():.1f}%')
d.metric("Mean predicted delay",f'{filtered["Predicted delay (months)"].mean():.1f} months')

st.subheader("Project risk dashboard")
sorted_projects = filtered.sort_values("Risk score", ascending=False)
table_selection = st.dataframe(
    sorted_projects[["project_id","project_name","ministry","sector","original_cost_crore","progress_pct","Predicted cost overrun (%)","Predicted delay (months)","Risk score","Risk level"]],
    use_container_width=True,
    on_select="rerun",
    selection_mode="single-row",
    key="project_table",
)
st.subheader("Risk distribution")
st.bar_chart(filtered["Risk level"].value_counts())
st.subheader("Project-level assessment")
project_ids = filtered.project_id.tolist()
selected_rows = table_selection.selection.rows
default_project = sorted_projects.iloc[selected_rows[0]].project_id if selected_rows else project_ids[0]
if selected_rows:
    st.session_state["project_selector"] = default_project
elif st.session_state.get("project_selector") not in project_ids:
    st.session_state["project_selector"] = default_project
selected=st.selectbox("Choose project",project_ids,key="project_selector")
row=filtered[filtered.project_id==selected].iloc[0]
st.write(f"**{row.project_name}** — {row.ministry} / {row.sector}")
st.write(f"Risk: **{row['Risk level']}** (score {row['Risk score']:.1f}/100)")
st.write(f"Forecast: cost overrun **{row['Predicted cost overrun (%)']:.1f}%**, schedule delay **{row['Predicted delay (months)']:.1f} months**")
st.info("Prototype predictions are trained on synthetic illustrative data. Replace with validated PAIMANA/CUF records before operational use.")
