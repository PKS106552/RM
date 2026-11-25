"""Streamlit UI for the water leakage detection demonstration."""
from pathlib import Path
import json
import subprocess
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "synthetic_pipeline_telemetry.csv"
PREDICTIONS_PATH = ROOT / "outputs" / "test_predictions.csv"
METRICS_PATH = ROOT / "outputs" / "metrics.json"


st.set_page_config(
    page_title="Water Leakage Detection",
    page_icon="💧",
    layout="wide",
)

st.title("Water Leakage Detection Dashboard")
st.info(
    "Academic prototype using synthetic demonstration data. "
    "This is event detection, not physical leak localization."
)


def run_command(script):
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout)
    return result.stdout


with st.sidebar:
    st.header("Controls")
    regenerate = st.button("Regenerate data and run model")
    st.caption("Fixed random seed: 81")
    st.caption("Chronological split: 70% train / 30% test")

if regenerate:
    with st.spinner("Generating synthetic telemetry and training the model..."):
        try:
            run_command(ROOT / "src" / "generate_dataset.py")
            run_command(ROOT / "src" / "analyze.py")
            st.success("Pipeline completed.")
        except RuntimeError as error:
            st.error(str(error))

missing_artifacts = not all(
    path.exists()
    for path in (DATA_PATH, PREDICTIONS_PATH, METRICS_PATH)
)
if missing_artifacts:
    st.warning("Run the pipeline to generate the dashboard data.")
    st.stop()

data = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["timestamp"])
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

st.subheader("Saved run summary")
metric_columns = st.columns(5)
summary_metrics = [
    ("Accuracy", f"{metrics['accuracy']:.1%}"),
    ("Balanced accuracy", f"{metrics['balanced_accuracy']:.1%}"),
    ("Precision", f"{metrics['precision']:.1%}"),
    ("Recall", f"{metrics['recall']:.1%}"),
    ("F1 score", f"{metrics['f1_score']:.1%}"),
]
for column, (label, value) in zip(metric_columns, summary_metrics):
    column.metric(label, value)

tab_overview, tab_predictions, tab_features = st.tabs(
    ["Telemetry", "Test predictions", "Feature importance"]
)

with tab_overview:
    st.caption(
        "Red shading shows simulated leak windows. "
        "Orange points in the test period are model predictions."
    )
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    axes[0].plot(data["timestamp"], data["flow_lps"], color="tab:blue", linewidth=0.8)
    axes[1].plot(data["timestamp"], data["pressure_m"], color="tab:green", linewidth=0.8)

    leak = data["leak_label"].to_numpy()
    starts = pd.Series(leak).ne(pd.Series(leak).shift(fill_value=0)).loc[lambda s: s]
    for index in data.index:
        if leak[index] == 1 and (index == 0 or leak[index - 1] == 0):
            end = index
            while end + 1 < len(leak) and leak[end + 1] == 1:
                end += 1
            for axis in axes:
                axis.axvspan(
                    data["timestamp"].iloc[index],
                    data["timestamp"].iloc[end],
                    color="tab:red",
                    alpha=0.12,
                )

    predicted = predictions[predictions["predicted_leak"] == 1]
    axes[0].scatter(predicted["timestamp"], predicted["flow_lps"], s=12, color="tab:orange")
    axes[1].scatter(predicted["timestamp"], predicted["pressure_m"], s=12, color="tab:orange")
    axes[0].set_ylabel("Flow (L/s)")
    axes[1].set_ylabel("Pressure (m)")
    axes[1].set_xlabel("Time")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab_predictions:
    st.subheader("Chronological test predictions")
    show_only_predictions = st.checkbox("Show predicted leak minutes only")
    table = predictions[predictions["predicted_leak"] == 1] if show_only_predictions else predictions
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button(
        "Download test predictions",
        PREDICTIONS_PATH.read_bytes(),
        file_name="test_predictions.csv",
        mime="text/csv",
    )

with tab_features:
    importance = pd.Series(metrics["feature_importance"]).sort_values(ascending=True)
    fig, axis = plt.subplots(figsize=(9, 5))
    importance.plot(kind="barh", ax=axis, color="tab:blue")
    axis.set_xlabel("Importance")
    axis.set_ylabel("Feature")
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(metrics["feature_importance_note"])
