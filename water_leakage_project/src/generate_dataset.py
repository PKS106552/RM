"""Generate a clearly labelled synthetic dataset for the water leakage project.
This is a demonstration dataset, not real municipal telemetry or a hydraulic simulation.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthetic_pipeline_telemetry.csv"


def main():
    rng = np.random.default_rng(81)
    n = 24 * 60  # one minute intervals for 24 hours
    timestamps = pd.date_range("2026-10-01 00:00:00", periods=n, freq="min")
    minute = np.arange(n)
    daily = np.sin(2 * np.pi * (minute / 1440 - 0.25))
    demand_cycle = 1.0 + 0.20 * np.sin(2 * np.pi * (minute - 360) / 1440) + 0.08 * np.sin(4 * np.pi * minute / 1440)
    flow = 42 + 7 * demand_cycle + rng.normal(0, 1.1, n)
    pressure = 52 - 4.0 * daily - 0.10 * (flow - 42) + rng.normal(0, 0.65, n)
    leak = np.zeros(n, dtype=int)
    # Two illustrative leak windows with different severities.
    windows = [(420, 535, 8.0, 5.8), (1010, 1100, 5.5, 4.0)]
    for start, end, flow_add, pressure_drop in windows:
        leak[start:end] = 1
        flow[start:end] += flow_add + rng.normal(0, 1.0, end - start)
        pressure[start:end] -= pressure_drop + rng.normal(0, 0.6, end - start)
    # Add a short pressure transient to show why abrupt changes can be useful signals.
    pressure[760:765] -= np.array([1.5, 3.0, 4.5, 2.7, 1.0])
    df = pd.DataFrame({
        "timestamp": timestamps,
        "sensor_id": "SENSOR_A",
        "flow_lps": np.round(flow, 3),
        "pressure_m": np.round(pressure, 3),
        "leak_label": leak,
    })
    DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA, index=False)
    print(f"Created {DATA} with {len(df):,} rows.")
    print("IMPORTANT: Synthetic demonstration data; not real sensor measurements.")

if __name__ == "__main__":
    main()
