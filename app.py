"""
app.py — Multi-Omics Toxicity Prediction Pipeline Dashboard
MRC Toxicology Unit Cambridge — Bioinformatician POC

Interactive Streamlit dashboard visualising ML toxicity prediction results
from simulated nucleic acid therapeutic compound screens.
"""

import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sample_data import setup_demo, DB_PATH

# --- Page Config ---
st.set_page_config(
    page_title="Multi-Omics Toxicity Prediction — MRC Toxicology Unit",
    page_icon="🧬",
    layout="wide",
)

# --- Header ---
st.title("Multi-Omics Toxicity Prediction Pipeline")
st.markdown("**MRC Toxicology Unit POC** — Computational algorithms for nucleic acid therapeutic toxicity prediction")
st.markdown("*Simulated compound screen data | Random Forest ML classifier | Multi-omics integration (transcriptomics + imaging + cell viability)*")
st.divider()

# --- Load / Initialise Data ---
@st.cache_data(show_spinner="Running pipeline...")
def load_pipeline_data():
    compounds, imaging, qc, model_results = setup_demo()
    return compounds, imaging, qc, model_results


compounds_df, imaging_df, qc_df, model_results_df = load_pipeline_data()

# Load DB for SQL explorer
@st.cache_resource
def get_db_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

conn = get_db_connection()


# --- KPI Row ---
st.subheader("Pipeline Summary")

total_compounds = len(compounds_df)
toxicity_rate = compounds_df["toxicity_label"].mean() * 100
model_accuracy = model_results_df.loc[model_results_df["metric_name"] == "accuracy", "value"].values[0] * 100

# Top predictive gene from feature importances
from sample_data import train_toxicity_model, generate_imaging_features
results = train_toxicity_model(compounds_df, imaging_df)
top_feature = results["feature_importances"].iloc[0]["feature"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Compounds Screened", f"{total_compounds:,}")
col2.metric("Toxicity Rate", f"{toxicity_rate:.1f}%")
col3.metric("RF Model Accuracy", f"{model_accuracy:.1f}%")
col4.metric("Top Predictive Feature", top_feature)

st.divider()


# --- Charts Row ---
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Compound Class Distribution")
    class_counts = compounds_df["compound_class"].value_counts().reset_index()
    class_counts.columns = ["Compound Class", "Count"]
    fig_class = px.bar(
        class_counts,
        x="Compound Class",
        y="Count",
        color="Compound Class",
        color_discrete_map={"siRNA": "#0D7377", "ASO": "#14BDAC", "mRNA": "#66E0DA", "control": "#B0BEC5"},
        title="Compound Class Distribution (siRNA / ASO / mRNA / Control)",
    )
    fig_class.update_layout(showlegend=False, height=380)
    st.plotly_chart(fig_class, use_container_width=True)

with right_col:
    st.subheader("Top 10 Predictive Features (Random Forest)")
    top10 = results["feature_importances"].head(10).copy()
    fig_imp = px.bar(
        top10.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Teal",
        title="Feature Importance — RF Toxicity Classifier",
    )
    fig_imp.update_layout(showlegend=False, height=380, coloraxis_showscale=False)
    st.plotly_chart(fig_imp, use_container_width=True)


# --- Model Performance Metrics ---
st.subheader("ML Model Performance Metrics")
perf_cols = st.columns(4)
for i, row in model_results_df.iterrows():
    perf_cols[i % 4].metric(row["metric_name"].capitalize(), f"{row['value']:.3f}")

st.divider()


# --- QC Panel ---
st.subheader("Quality Control Panel")
qc_display = qc_df.copy()
qc_display["Status"] = qc_display["result"].apply(lambda r: "✅ PASS" if r == "PASS" else "❌ FAIL")
qc_display = qc_display.rename(columns={"check_name": "QC Check", "count": "Count"})

for _, row in qc_display.iterrows():
    if row["result"] == "PASS":
        st.success(f"**{row['QC Check']}** — {row['Status']} (count: {row['Count']})")
    else:
        st.error(f"**{row['QC Check']}** — {row['Status']} (count: {row['Count']})")

st.divider()


# --- Toxicity Distribution by Class ---
st.subheader("Toxicity Profile by Compound Class")
tox_by_class = compounds_df.groupby("compound_class")["toxicity_label"].agg(["sum", "count"]).reset_index()
tox_by_class.columns = ["Compound Class", "Toxic Count", "Total Count"]
tox_by_class["Toxicity Rate (%)"] = (tox_by_class["Toxic Count"] / tox_by_class["Total Count"] * 100).round(1)

fig_tox = px.bar(
    tox_by_class,
    x="Compound Class",
    y="Toxicity Rate (%)",
    color="Compound Class",
    color_discrete_map={"siRNA": "#0D7377", "ASO": "#14BDAC", "mRNA": "#66E0DA", "control": "#B0BEC5"},
    title="Toxicity Rate by Nucleic Acid Therapeutic Class",
    text="Toxicity Rate (%)",
)
fig_tox.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
fig_tox.update_layout(showlegend=False, height=380)
st.plotly_chart(fig_tox, use_container_width=True)

st.divider()


# --- SQL Explorer ---
st.subheader("SQL Analytics Explorer")
st.markdown("*Pre-built queries for multi-omics database exploration — or enter custom SQL below.*")

PREBUILT_QUERIES = {
    "Toxic compound count by class": "SELECT compound_class, COUNT(*) AS total, SUM(toxicity_label) AS toxic_count FROM compounds GROUP BY compound_class ORDER BY toxic_count DESC;",
    "Top 10 most toxic compounds by viability": "SELECT compound_id, compound_class, viability_score, toxicity_label FROM compounds WHERE toxicity_label = 1 ORDER BY viability_score ASC LIMIT 10;",
    "Imaging features for toxic compounds (top 10 by fragmentation)": "SELECT i.compound_id, c.compound_class, i.cell_count, i.organelle_fragmentation_score FROM imaging_features i JOIN compounds c ON i.compound_id = c.compound_id WHERE c.toxicity_label = 1 ORDER BY i.organelle_fragmentation_score DESC LIMIT 10;",
    "QC log summary": "SELECT check_name, result, count FROM qc_log ORDER BY check_name;",
    "Model performance metrics": "SELECT metric_name, ROUND(value, 4) AS value FROM model_results ORDER BY metric_name;",
}

query_choice = st.selectbox("Pre-built query", list(PREBUILT_QUERIES.keys()) + ["Custom SQL"])

if query_choice == "Custom SQL":
    sql_input = st.text_area("Enter SQL query:", height=100, placeholder="SELECT * FROM compounds LIMIT 10;")
else:
    sql_input = PREBUILT_QUERIES[query_choice]
    st.code(sql_input, language="sql")

if st.button("Run Query"):
    try:
        result_df = pd.read_sql_query(sql_input, conn)
        st.dataframe(result_df, use_container_width=True)
        st.caption(f"Returned {len(result_df)} rows.")
    except Exception as e:
        st.error(f"Query error: {e}")

st.divider()
st.caption("MRC Toxicology Unit Cambridge | Bioinformatician POC | Pallavi Dasaraju | pallavidasaraju | github.com/pallavidasaraju/nucleic-acid-toxicity-poc")
