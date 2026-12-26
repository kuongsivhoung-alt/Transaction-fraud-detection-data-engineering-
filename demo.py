"""Live fraud detection dashboard: streamlit run demo.py

Replays held-out PaySim transactions in batches and scores them with the saved model.
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.data_processing.preprocessing import prepare_features, read_transactions, select_high_risk

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "best_fraud_detection_model.pkl"
SCALER_PATH = ROOT / "artifacts" / "preprocessing_scaler.pkl"

# PaySim transactions held out from model training.
DATA_PATH = ROOT / "data" / "processed" / "stream_simulation_data.csv"
REFRESHES = 20  # number of batches in a full replay
PAUSE = 1.0  # seconds between refreshes

# Layout based on the project's original Tableau dashboard.
FONT = "Times New Roman"
TEAL, RED = "#10515b", "#ef464c"
TYPE_COLORS = {"TRANSFER": "#007a39", "CASH_OUT": TEAL, "CASH_IN": "#6fa3ab", "DEBIT": "#bac2cc", "PAYMENT": "#d9a441"}

st.set_page_config(page_title="Transaction Fraud Detection", page_icon="🛡️", layout="wide")
st.markdown(f"""<style>
h1, h3 {{ font-family: '{FONT}', serif !important; }}
h1 {{ text-align: center; font-size: 2.1rem !important; color: #595959 !important; }}
h3 {{ font-size: 1.4rem !important; }}
[class*="st-key-kpi_"] [data-testid="stMetric"] * {{ font-family: '{FONT}', serif !important; font-weight: bold; justify-content: center; }}
[class*="st-key-kpi_"] [data-testid="stMetricLabel"] {{ display: flex; width: 100%; }}
[class*="st-key-kpi_"] [data-testid="stMetricLabel"] p {{ font-size: 1.9rem; }}
[class*="st-key-kpi_"] [data-testid="stMetricValue"] {{ background: {TEAL}; padding: 1.2rem 0; margin-top: 0.6rem; text-align: center; }}
[class*="st-key-kpi_"] [data-testid="stMetricValue"] * {{ color: #fff !important; }}
.st-key-kpi_fraud [data-testid="stMetricValue"] {{ background: {RED}; }}
</style>""", unsafe_allow_html=True)
st.title("Transaction Fraud Detection")

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def format_amount(value):
    return f"{value / 1e6:,.2f}M" if abs(value) >= 1e6 else f"{value:,.2f}"


def style(fig, height):
    return fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), font_family=FONT,
                             legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", title_text=""))


@st.cache_data
def load_transactions():
    """Shuffle the held-out transactions and give them arrival times, as the original stream simulator does."""
    data = select_high_risk(read_transactions(DATA_PATH))  # the types the model was trained on
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)
    # PaySim times are hourly, so arrival times within one day are simulated.
    seconds = np.sort(np.random.default_rng(42).integers(0, 24 * 3600, len(data)))
    data["transaction_timestamp"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(seconds, unit="s")
    return data


if not DATA_PATH.exists():
    st.error(f"Demo data not found: {DATA_PATH.relative_to(ROOT)}. See the README for how to create it.")
    st.stop()

TOTAL = len(load_transactions())
BATCH = -(-TOTAL // REFRESHES)


def restart():
    st.session_state.shown = BATCH
    st.session_state.live = True


st.session_state.setdefault("shown", BATCH)
st.session_state.setdefault("live", True)
shown = min(st.session_state.shown, TOTAL)

with st.sidebar:
    st.header("Data source")
    st.caption("Demo mode: PaySim transactions the model was not trained on, replayed with simulated arrival times.")
    st.toggle("Live simulation", key="live")
    st.button("Restart simulation", on_click=restart)
    st.progress(shown / TOTAL, text=f"{shown:,} of {TOTAL:,} transactions")
    threshold = st.slider("Fraud alert threshold", 0.0, 1.0, 0.50, 0.05)

model, scaler = load_artifacts()
result = load_transactions().head(shown).copy()
probabilities = model.predict_proba(scaler.transform(prepare_features(result)))[:, 1]
predictions = (probabilities >= threshold).astype(int)
result["fraud_probability"] = probabilities
result["screening_result"] = np.where(predictions == 1, "Potential fraud", "Normal")
result["prediction"] = predictions
fraud = result[result["prediction"] == 1]

st.subheader("KPIs")
kpis = [("transaction", "Total Transaction", f"{len(result):,}"),
        ("amount", "Total Amount Saved", format_amount(fraud["amount"].sum())),
        ("fraud", "Total Detected Fraud", f"{len(fraud):,}")]
for col, (key, label, value) in zip(st.columns(3, gap="large"), kpis):
    with col.container(key=f"kpi_{key}"):
        st.metric(label, value)

st.subheader("Real-Time Risk Trend Line")
# Transactions are grouped by second of the minute (0-59).
trend = result.groupby(result["transaction_timestamp"].dt.second)["prediction"].agg(Transaction="size", Fraud="sum")
x = trend.index.astype(str)
peak = max(int(trend["Fraud"].max()), 1)
fig = go.Figure([
    go.Scatter(x=x, y=trend["Transaction"], name="Total Transaction", mode="lines", fill="tozeroy",
               line=dict(color="#5f9aa3", width=1), fillcolor="rgba(16,81,91,0.5)"),
    go.Scatter(x=x, y=trend["Fraud"], name="Total Detected Fraud", mode="lines", yaxis="y2",
               line=dict(color=RED, width=2.5)),
])
style(fig, 340)
fig.update_layout(
    hovermode="x unified", margin=dict(t=60), legend=dict(traceorder="reversed", y=1.18),
    # Fraud counts are far smaller, so they get their own axis; its zero line sits a third of the way up.
    yaxis2=dict(overlaying="y", side="right", title="Total Detected Fraud", showgrid=False, zeroline=False,
                range=[-peak, 2 * peak], tick0=0, dtick=peak))
fig.update_xaxes(type="category", nticks=60, tickangle=0, showline=True, mirror=True, linecolor="#bbb")
fig.update_yaxes(rangemode="tozero", title="Total Transaction", selector=dict(side=None))
fig.add_annotation(text="Transaction Timestamp", x=0.5, y=1, yshift=14, xref="paper", yref="paper", yanchor="bottom", showarrow=False)
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns([70, 30])
with left:
    st.subheader("TOP 5 High Risk Account")
    if fraud.empty:
        st.info("No transactions were flagged at this threshold.")
    else:
        # Total amount per destination account, limited to accounts with at least one flagged transaction.
        accounts = result.groupby("nameDest").agg(Amount=("amount", "sum"), Fraud=("prediction", "sum")).reset_index()
        top = accounts[accounts["Fraud"] > 0].nlargest(5, "Amount").sort_values("nameDest")
        top["Thousands"] = top["Amount"] / 1000
        top["Label"] = top["Amount"].map(format_amount)
        fig = px.bar(top, x="Thousands", y="nameDest", orientation="h",
                     labels={"nameDest": "Name Dest", "Label": "Total amount"}, hover_data={"Fraud": True, "Label": True, "Thousands": False})
        fig.update_traces(marker_color=RED)
        fig.update_layout(bargap=0.25)
        fig.update_xaxes(title="Amount", showgrid=True, tickformat=",.0f", ticksuffix="K")
        fig.update_yaxes(type="category", autorange="reversed")
        st.plotly_chart(style(fig, 300), use_container_width=True)
with right:
    st.subheader("Risk Distribution")
    if fraud.empty:
        st.info("No transactions were flagged at this threshold.")
    else:
        by_type = fraud["type"].value_counts().rename_axis("Type").reset_index(name="Fraud")
        fig = px.pie(by_type, names="Type", values="Fraud", color="Type", color_discrete_map=TYPE_COLORS,
                     category_orders={"Type": list(TYPE_COLORS)})
        fig.update_traces(texttemplate="<b>%{label}<br>%{percent:.0%}</b>", textposition="inside", sort=False,
                          domain=dict(x=[0, 0.75], y=[0.1, 1]),
                          direction="clockwise")
        style(fig, 300)
        fig.update_layout(legend=dict(orientation="v", x=1, y=0, yanchor="bottom", title_text="Type"))
        st.plotly_chart(fig, use_container_width=True)

st.caption("Total Amount Saved is the total amount of flagged transactions. Predictions are model-based risk flags, not confirmed fraud. Review flagged transactions before taking action.")

with st.expander("Potential fraud alerts"):
    st.dataframe(fraud.sort_values("fraud_probability", ascending=False).head(500), use_container_width=True, hide_index=True)
with st.expander("All screened transactions"):
    st.dataframe(result, use_container_width=True, hide_index=True)
with st.expander("Fraud probability distribution"):
    fig = px.histogram(result, x="fraud_probability", nbins=30, labels={"fraud_probability": "Fraud probability"},
                       color_discrete_sequence=[TEAL])
    st.plotly_chart(style(fig, 300), use_container_width=True)
output = result.to_csv(index=False).encode("utf-8")
st.download_button("Download screening results CSV", data=output, file_name="fraud_screening_results.csv", mime="text/csv")

st.subheader("Evaluation against PaySim labels")
y = result["isFraud"]
st.write("The model was not trained on these transactions.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{accuracy_score(y, predictions):.3f}")
m2.metric("Precision", f"{precision_score(y, predictions, zero_division=0):.3f}")
m3.metric("Recall", f"{recall_score(y, predictions, zero_division=0):.3f}")
m4.metric("F1-score", f"{f1_score(y, predictions, zero_division=0):.3f}")
cm = confusion_matrix(y, predictions, labels=[0,1])
st.plotly_chart(px.imshow(cm, text_auto=True, x=["Predicted normal", "Predicted fraud"], y=["Actual normal", "Actual fraud"], labels=dict(x="Prediction", y="Ground truth", color="Count")), use_container_width=True)

if st.session_state.live and st.session_state.shown < TOTAL:
    time.sleep(PAUSE)
    st.session_state.shown += BATCH
    st.rerun()
