from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
DATA_DIR = ROOT_DIR / "data"


@st.cache_resource
def load_assets():
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    kmeans_model = joblib.load(MODELS_DIR / "kmeans_driver_clustering.joblib")
    with open(MODELS_DIR / "feature_columns.json", "r", encoding="utf-8") as file:
        feature_columns = json.load(file)
    with open(MODELS_DIR / "cluster_metadata.json", "r", encoding="utf-8") as file:
        cluster_metadata = json.load(file)
    return preprocessor, kmeans_model, feature_columns, cluster_metadata


def infer_metrics(input_df: pd.DataFrame) -> pd.DataFrame:
    enriched = input_df.copy()
    enriched["accel_to_brake_ratio"] = enriched["avg_acceleration"] / (enriched["avg_deceleration"] + 1e-6)
    enriched["speed_change_rate"] = enriched["speed_std"] / (enriched["time_interval_sec"] + 1e-6)
    enriched["trip_efficiency"] = enriched["distance_km"] / (enriched["time_interval_sec"] / 60)
    enriched["harsh_brake_rate"] = enriched["harsh_braking_count"] / (enriched["distance_km"] + 1e-6)
    enriched["aggression_index"] = (
        0.30 * enriched["avg_acceleration"]
        + 0.25 * enriched["avg_deceleration"]
        + 0.20 * enriched["jerk_mean"]
        + 0.15 * enriched["speed_std"]
        + 0.10 * enriched["harsh_braking_count"]
    )
    return enriched


def simulate_trip(profile: dict, model_input: pd.DataFrame, steps: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    base_speed = float(model_input.iloc[0]["avg_speed"])
    base_acceleration = float(model_input.iloc[0]["avg_acceleration"])
    base_jerk = float(model_input.iloc[0]["jerk_mean"])
    speed_variability = float(profile["speed_variability"])
    braking_anchor = float(model_input.iloc[0]["avg_deceleration"])

    rows = []
    for second in range(steps):
        phase = second / 10
        speed = max(
            0.0,
            base_speed + speed_variability * np.sin(phase * 0.75) + rng.normal(0, 1.0 + profile["premium_multiplier"]),
        )
        acceleration = max(
            0.0,
            base_acceleration + 0.4 * np.sin(phase) + rng.normal(0, 0.08 + 0.04 * profile["premium_multiplier"]),
        )
        jerk = max(
            0.0,
            base_jerk + 0.25 * np.cos(phase * 1.15) + rng.normal(0, 0.05 + 0.03 * profile["premium_multiplier"]),
        )
        braking = max(
            0.0,
            braking_anchor * max(0, np.sin(phase * 0.9 - 0.4)) + rng.normal(0, 0.06),
        )
        harsh_event = int(braking > braking_anchor * 0.85)
        rows.append(
            {
                "time_sec": second,
                "speed_kmh": speed,
                "acceleration_ms2": acceleration,
                "jerk": jerk,
                "braking_force_ms2": braking,
                "harsh_event": harsh_event,
            }
        )
    return pd.DataFrame(rows)


def build_behavior_gauge(label: str, risk_score: int) -> go.Figure:
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            title={"text": f"Risk Gauge: {label}"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#264653"},
                "steps": [
                    {"range": [0, 35], "color": "#95d5b2"},
                    {"range": [35, 70], "color": "#ffe066"},
                    {"range": [70, 100], "color": "#ff8c69"},
                ],
            },
        )
    )
    figure.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=10))
    return figure


def premium_breakdown(base_premium: float, profile: dict, simulation_df: pd.DataFrame) -> dict:
    harsh_events = int(simulation_df["harsh_event"].sum())
    behavior_loading = 1 + (profile["risk_score"] / 100) * 0.35
    event_loading = 1 + min(harsh_events, 12) * 0.01
    monthly_premium = round(base_premium * profile["premium_multiplier"] * behavior_loading * event_loading, 2)
    return {
        "harsh_events": harsh_events,
        "behavior_loading": round(behavior_loading, 3),
        "event_loading": round(event_loading, 3),
        "monthly_premium": monthly_premium,
    }


def main() -> None:
    st.set_page_config(page_title="Driving Style Clustering", page_icon="🚗", layout="wide")
    st.title("Driving Style Clustering (Aggressive vs Eco)")
    st.caption("Unsupervised behavioral segmentation, trip simulation, and insurance pricing support.")

    preprocessor, kmeans_model, feature_columns, cluster_metadata = load_assets()

    with st.sidebar:
        st.header("Driving Inputs")
        avg_acceleration = st.slider("Average Acceleration (m/s²)", 0.1, 6.0, 1.8, 0.1)
        max_acceleration = st.slider("Peak Acceleration (m/s²)", 0.5, 8.0, 2.8, 0.1)
        avg_deceleration = st.slider("Average Braking Force (m/s²)", 0.1, 6.0, 1.7, 0.1)
        harsh_braking_count = st.slider("Harsh Braking Count", 0, 15, 3, 1)
        avg_speed = st.slider("Average Speed (km/h)", 10, 120, 55, 1)
        speed_std = st.slider("Speed Variation (km/h)", 1.0, 35.0, 9.0, 0.5)
        jerk_mean = st.slider("Average Jerk", 0.1, 5.0, 1.3, 0.1)
        jerk_std = st.slider("Jerk Variability", 0.1, 4.0, 1.0, 0.1)
        time_interval_sec = st.slider("Observation Interval (sec)", 5, 40, 20, 1)
        distance_km = st.slider("Distance Traveled (km)", 1.0, 40.0, 14.0, 0.5)
        base_premium = st.slider("Base Monthly Premium (INR)", 4000, 40000, 12000, 500)


    base_input = pd.DataFrame(
        [
            {
                "avg_acceleration": avg_acceleration,
                "max_acceleration": max_acceleration,
                "avg_deceleration": avg_deceleration,
                "harsh_braking_count": harsh_braking_count,
                "avg_speed": avg_speed,
                "speed_std": speed_std,
                "jerk_mean": jerk_mean,
                "jerk_std": jerk_std,
                "time_interval_sec": time_interval_sec,
                "distance_km": distance_km,
            }
        ]
    )
    model_input = infer_metrics(base_input)[feature_columns]
    cluster = int(kmeans_model.predict(preprocessor.transform(model_input))[0])
    summary = cluster_metadata[str(cluster)]
    simulation_df = simulate_trip(summary, model_input)
    premium_details = premium_breakdown(base_premium, summary, simulation_df)

    overview_tab, simulation_tab, insurance_tab, assets_tab = st.tabs(
        ["Behavior Profile", "Trip Simulation", "Insurance Pricing", "Project Assets"]
    )

    with overview_tab:
        metric_col, explanation_col = st.columns([0.9, 1.1])
        with metric_col:
            st.subheader("Predicted Driver Category")
            st.metric("Driver Type", summary["driver_label"])
            st.metric("Risk Score", f'{summary["risk_score"]}/100')
            st.metric("Premium Multiplier", f'{summary["premium_multiplier"]:.2f}x')
            st.plotly_chart(
                build_behavior_gauge(summary["driver_label"], summary["risk_score"]),
                use_container_width=True,
            )

        with explanation_col:
            st.subheader("Cluster Interpretation")
            st.write(
                f"""
                This driver maps to **{summary["driver_label"]}** based on the learned telemetry pattern.
                The learned cluster center indicates:
                - Harsh braking ratio: **{summary["harsh_braking_ratio"]:.3f}**
                - Acceleration intensity: **{summary["acceleration_intensity"]:.3f}**
                - Jerk intensity: **{summary["jerk_intensity"]:.3f}**
                - Speed variability: **{summary["speed_variability"]:.3f}**
                """
            )
            st.dataframe(model_input.T.rename(columns={0: "Current Driver Input"}), use_container_width=True)

    with simulation_tab:
        st.subheader("Second-by-Second Driving Simulation")
        st.caption("A synthetic trip trace generated from the current driver metrics and the predicted behavior cluster.")
        line_df = simulation_df.melt(
            id_vars="time_sec",
            value_vars=["speed_kmh", "acceleration_ms2", "jerk", "braking_force_ms2"],
            var_name="metric",
            value_name="value",
        )
        line_fig = px.line(line_df, x="time_sec", y="value", color="metric")
        line_fig.update_layout(height=460, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(line_fig, use_container_width=True)

        sim_col1, sim_col2, sim_col3 = st.columns(3)
        sim_col1.metric("Simulated Harsh Events", premium_details["harsh_events"])
        sim_col2.metric("Peak Speed", f'{simulation_df["speed_kmh"].max():.1f} km/h')
        sim_col3.metric("Mean Jerk", f'{simulation_df["jerk"].mean():.2f}')
        st.dataframe(simulation_df.head(15), use_container_width=True)

    with insurance_tab:
        st.subheader("Dynamic Insurance Pricing View")
        price_col, breakdown_col = st.columns([0.9, 1.1])
        with price_col:
            st.metric("Projected Monthly Premium", f'Rs. {premium_details["monthly_premium"]}')
            st.metric("Behavior Loading", f'{premium_details["behavior_loading"]:.2f}x')
            st.metric("Event Loading", f'{premium_details["event_loading"]:.2f}x')
        with breakdown_col:
            st.write(
                """
                The pricing estimate combines:
                - Cluster-based risk intensity
                - Premium multiplier assigned to the cluster archetype
                - Simulated harsh-event load from the generated trip trace
                """
            )
            bar_fig = px.bar(
                x=["Base Premium", "Behavior Adjusted", "Final Premium"],
                y=[
                    base_premium,
                    round(base_premium * summary["premium_multiplier"] * premium_details["behavior_loading"], 2),
                    premium_details["monthly_premium"],
                ],
                color=["Base Premium", "Behavior Adjusted", "Final Premium"],
            )
            bar_fig.update_layout(showlegend=False, height=350, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(bar_fig, use_container_width=True)

    with assets_tab:
        st.subheader("Saved Project Visualizations")
        image_files = [
            "cluster_pca_2d.png",
            "cluster_tsne_2d.png",
            "kmeans_model_selection.png",
            "simulated_trip_dashboard.png",
        ]
        for image_name in image_files:
            image_path = OUTPUTS_DIR / image_name
            if image_path.exists():
                st.image(str(image_path), use_container_width=True)

        sample_trip_path = DATA_DIR / "simulated_trip_sequences.csv"
        if sample_trip_path.exists():
            st.subheader("Reference Archetype Simulations")
            st.dataframe(pd.read_csv(sample_trip_path).head(18), use_container_width=True)


if __name__ == "__main__":
    main()
