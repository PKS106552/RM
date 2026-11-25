"""Run a chronological baseline leak detector on the project telemetry CSV."""
from pathlib import Path
import json
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthetic_pipeline_telemetry.csv"
OUT = ROOT / "outputs"
REQUIRED_COLUMNS = {"timestamp", "sensor_id", "flow_lps", "pressure_m", "leak_label"}
FEATURES = [
    "flow_lps",
    "pressure_m",
    "flow_change",
    "pressure_change",
    "pressure_rolling_std",
    "flow_deviation",
    "pressure_deviation",
]
TRAIN_PERCENT = 70
RANDOM_SEED = 81


def chronological_split_index(row_count, train_percent=TRAIN_PERCENT):
    """Return the train boundary without floating-point truncation errors."""
    if row_count < 2:
        raise ValueError("At least two rows are required for a train/test split.")
    if not 1 <= train_percent <= 99:
        raise ValueError("train_percent must be between 1 and 99.")
    return row_count * train_percent // 100


def load_dataset():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset missing: {DATA}. Run: python src\\generate_dataset.py")

    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    if df.empty:
        raise ValueError("Dataset is empty.")
    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Required dataset columns must not contain missing values.")
    if not df["timestamp"].is_monotonic_increasing or df["timestamp"].duplicated().any():
        raise ValueError("Timestamps must be strictly increasing with no duplicates.")
    if not df["leak_label"].isin([0, 1]).all():
        raise ValueError("leak_label must contain only binary values 0 and 1.")
    for column in ("flow_lps", "pressure_m"):
        if not np.isfinite(df[column]).all():
            raise ValueError(f"{column} must contain only finite numeric values.")
    df["leak_label"] = df["leak_label"].astype(int)
    return df


def add_features(df):
    """Add trailing-window features using only current and prior observations."""
    featured = df.copy()
    featured["flow_change"] = featured["flow_lps"].diff().fillna(0)
    featured["pressure_change"] = featured["pressure_m"].diff().fillna(0)
    featured["pressure_rolling_std"] = (
        featured["pressure_m"].rolling(10, min_periods=1).std().fillna(0)
    )
    featured["flow_rolling_mean"] = featured["flow_lps"].rolling(10, min_periods=1).mean()
    featured["pressure_rolling_mean"] = (
        featured["pressure_m"].rolling(10, min_periods=1).mean()
    )
    featured["flow_deviation"] = featured["flow_lps"] - featured["flow_rolling_mean"]
    featured["pressure_deviation"] = (
        featured["pressure_m"] - featured["pressure_rolling_mean"]
    )
    return featured


def count_detected_events(actual, predicted):
    """Count contiguous labelled leak periods with at least one positive prediction."""
    actual = np.asarray(actual, dtype=int)
    predicted = np.asarray(predicted, dtype=int)
    starts = np.flatnonzero((actual == 1) & np.r_[True, actual[:-1] == 0])
    ends = np.flatnonzero((actual == 1) & np.r_[actual[1:] == 0, True])
    detected = sum(
        int(predicted[start : end + 1].any()) for start, end in zip(starts, ends)
    )
    return len(starts), detected


def save_timeline(df, test, predictions):
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(df["timestamp"], df["flow_lps"], linewidth=0.8, color="tab:blue")
    axes[1].plot(df["timestamp"], df["pressure_m"], linewidth=0.8, color="tab:green")

    leak_starts = np.flatnonzero(
        (df["leak_label"].to_numpy() == 1)
        & np.r_[True, df["leak_label"].to_numpy()[:-1] == 0]
    )
    leak_ends = np.flatnonzero(
        (df["leak_label"].to_numpy() == 1)
        & np.r_[df["leak_label"].to_numpy()[1:] == 0, True]
    )
    for start, end in zip(leak_starts, leak_ends):
        for axis in axes:
            axis.axvspan(
                df["timestamp"].iloc[start],
                df["timestamp"].iloc[end],
                color="tab:red",
                alpha=0.12,
                label="Simulated leak window" if start == leak_starts[0] else None,
            )

    predicted_rows = test.loc[predictions == 1]
    axes[0].scatter(
        predicted_rows["timestamp"],
        predicted_rows["flow_lps"],
        s=14,
        color="tab:orange",
        label="Predicted leak (test period)",
        zorder=3,
    )
    axes[1].scatter(
        predicted_rows["timestamp"],
        predicted_rows["pressure_m"],
        s=14,
        color="tab:orange",
        label="Predicted leak (test period)",
        zorder=3,
    )
    axes[0].set_ylabel("Flow (L/s)")
    axes[1].set_ylabel("Pressure (m)")
    axes[1].set_xlabel("Time")
    axes[0].set_title("Synthetic flow and pressure with labelled and predicted leak periods")
    for axis in axes:
        axis.legend(loc="best")
        axis.grid(alpha=0.2)
    fig.suptitle("Synthetic demonstration data - not real municipal telemetry", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "pressure_timeline.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Predicted normal", "Predicted leak"])
    ax.set_yticks([0, 1], labels=["Actual normal", "Actual leak"])
    ax.set_title("Chronological test-set confusion matrix")
    for row in range(2):
        for column in range(2):
            ax.text(column, row, str(cm[row, column]), ha="center", va="center")
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Reference label")
    fig.colorbar(image, ax=ax, label="Minute-level observations")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = add_features(load_dataset())

    split = chronological_split_index(len(df))
    train, test = df.iloc[:split], df.iloc[split:]
    if train["leak_label"].nunique() < 2:
        raise ValueError("Training portion needs both normal and leak examples.")
    if test["leak_label"].nunique() < 2:
        raise ValueError("Test portion needs both normal and leak examples.")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_SEED,
        class_weight="balanced",
        min_samples_leaf=2,
    )
    model.fit(train[FEATURES], train["leak_label"])
    predictions = model.predict(test[FEATURES])
    actual = test["leak_label"].to_numpy()
    cm = confusion_matrix(actual, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = cm.ravel()
    event_count, detected_events = count_detected_events(actual, predictions)

    metrics = {
        "dataset_note": (
            "Synthetic demonstration data; results are not evidence of real-world performance."
        ),
        "evaluation_scope": (
            "One chronological holdout from one simulated day; adjacent minutes and "
            "leak events are not independent evaluation samples."
        ),
        "train_fraction_percent": TRAIN_PERCENT,
        "random_seed": RANDOM_SEED,
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "rows_total": int(len(df)),
        "train_rows_chronological": int(len(train)),
        "test_rows_chronological": int(len(test)),
        "train_start": train["timestamp"].iloc[0].isoformat(),
        "train_end": train["timestamp"].iloc[-1].isoformat(),
        "test_start": test["timestamp"].iloc[0].isoformat(),
        "test_end": test["timestamp"].iloc[-1].isoformat(),
        "test_leak_rows": int(actual.sum()),
        "test_leak_events": int(event_count),
        "detected_test_leak_events": int(detected_events),
        "event_recall": (
            float(detected_events / event_count) if event_count else None
        ),
        "accuracy": float(accuracy_score(actual, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predictions)),
        "precision": float(precision_score(actual, predictions, zero_division=0)),
        "recall": float(recall_score(actual, predictions, zero_division=0)),
        "specificity": float(true_negative / (true_negative + false_positive)),
        "f1_score": float(f1_score(actual, predictions, zero_division=0)),
        "confusion_matrix_labels_order": ["normal", "leak"],
        "confusion_matrix": cm.tolist(),
        "feature_importance": {
            name: float(value)
            for name, value in sorted(
                zip(FEATURES, model.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )
        },
        "feature_importance_note": (
            "Random Forest impurity-based importance is descriptive, not causal."
        ),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(
        {
            "timestamp": test["timestamp"],
            "actual_leak": actual,
            "predicted_leak": predictions,
            "flow_lps": test["flow_lps"],
            "pressure_m": test["pressure_m"],
        }
    ).to_csv(OUT / "test_predictions.csv", index=False)

    save_timeline(df, test, predictions)
    save_confusion_matrix(cm)
    print("Analysis complete. Outputs saved in outputs/.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
