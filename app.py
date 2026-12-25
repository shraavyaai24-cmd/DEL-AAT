"""Results dashboard. Run: streamlit run app.py"""
import pandas as pd, plotly.express as px, streamlit as st

st.set_page_config(page_title="Essay Scoring Fairness", layout="wide")
st.title("Automated Essay Scoring: Accuracy and Fairness")
st.caption("PERSUADE 2.0, mean of 3 seeds. CPU baselines only; neural results are pending.")
r = pd.read_csv("results/runs.csv")
s = r.groupby("model", as_index=False)[["QWK", "MAE", "macro_F1"]].mean()
st.dataframe(s.round(3), hide_index=True)
st.plotly_chart(px.bar(s, x="model", y="QWK", color_discrete_sequence=["#0F766E"]))
g = pd.read_csv("results/groups.csv")
model = st.selectbox("Model", g.model.unique(), index=1)
attr = st.selectbox("Demographic attribute", g.attribute.unique())
view = g[(g.model == model) & (g.attribute == attr)]
for col, title in [("QWK", "QWK by group"), ("mean_error", "Mean error (predicted minus human)")]:
    st.plotly_chart(px.bar(view, x="group", y=col, title=title, color_discrete_sequence=["#1E3A5F"]))
st.dataframe(view, hide_index=True)
f = pd.read_csv("results/fairness.csv")
st.subheader("OSA, OSD, CSD (lower is fairer)")
st.dataframe(f[f.model == model], hide_index=True)
