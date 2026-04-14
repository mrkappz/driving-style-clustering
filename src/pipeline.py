from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
MPLCONFIG_DIR = ROOT_DIR / ".mplconfig"
MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR.resolve()))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"


@dataclass
class ClusterSummary:
    cluster_id: int
    driver_label: str
    risk_score: int
    premium_multiplier: float
    harsh_braking_ratio: float
    acceleration_intensity: float
    jerk_intensity: float
    speed_variability: float


def ensure_directories() -> None:
    for directory in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def generate_synthetic_driver_dataset(
    n_samples: int = 1800,
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    cluster_sizes = {
        "eco": int(n_samples * 0.34),
        "moderate": int(n_samples * 0.36),
        "aggressive": n_samples - int(n_samples * 0.34) - int(n_samples * 0.36),
    }

    def sample_group(label: str, size: int) -> pd.DataFrame:
        if label == "eco":
            avg_accel = rng.normal(1.05, 0.16, size)
            max_accel = rng.normal(1.75, 0.24, size)
            avg_decel = rng.normal(0.95, 0.14, size)
            harsh_braking_count = rng.poisson(1.0, size)
            avg_speed = rng.normal(38, 5, size)
            speed_std = rng.normal(4.8, 1.0, size)
            jerk_mean = rng.normal(0.68, 0.12, size)
            jerk_std = rng.normal(0.52, 0.10, size)
            trip_interval = rng.normal(29, 4, size)
            distance = rng.normal(11, 2.2, size)
        elif label == "moderate":
            avg_accel = rng.normal(2.05, 0.22, size)
            max_accel = rng.normal(3.05, 0.28, size)
            avg_decel = rng.normal(1.75, 0.18, size)
            harsh_braking_count = rng.poisson(3.4, size)
            avg_speed = rng.normal(56, 6, size)
            speed_std = rng.normal(9.6, 1.3, size)
            jerk_mean = rng.normal(1.42, 0.16, size)
            jerk_std = rng.normal(1.08, 0.14, size)
            trip_interval = rng.normal(20, 3, size)
            distance = rng.normal(18, 3.0, size)
        else:
            avg_accel = rng.normal(3.95, 0.32, size)
            max_accel = rng.normal(5.65, 0.45, size)
            avg_decel = rng.normal(3.35, 0.30, size)
            harsh_braking_count = rng.poisson(8.4, size)
            avg_speed = rng.normal(82, 7, size)
            speed_std = rng.normal(19.5, 1.8, size)
            jerk_mean = rng.normal(3.15, 0.22, size)
            jerk_std = rng.normal(2.35, 0.20, size)
            trip_interval = rng.normal(13, 2.5, size)
            distance = rng.normal(26, 4.0, size)

        df = pd.DataFrame(
            {
                "seed_driver_style": label,
                "avg_acceleration": np.clip(avg_accel, 0.2, None),
                "max_acceleration": np.clip(max_accel, 0.4, None),
                "avg_deceleration": np.clip(avg_decel, 0.2, None),
                "harsh_braking_count": np.clip(harsh_braking_count, 0, None),
                "avg_speed": np.clip(avg_speed, 15, None),
                "speed_std": np.clip(speed_std, 1, None),
                "jerk_mean": np.clip(jerk_mean, 0.1, None),
                "jerk_std": np.clip(jerk_std, 0.05, None),
                "time_interval_sec": np.clip(trip_interval, 5, None),
                "distance_km": np.clip(distance, 1, None),
            }
        )
        return df

    frames = [
        sample_group(label, size) for label, size in cluster_sizes.items()
    ]
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "driver_id", [f"DRV-{i:04d}" for i in range(1, len(df) + 1)])

    df["accel_to_brake_ratio"] = df["avg_acceleration"] / (df["avg_deceleration"] + 1e-6)
    df["speed_change_rate"] = df["speed_std"] / (df["time_interval_sec"] + 1e-6)
    df["trip_efficiency"] = df["distance_km"] / (df["time_interval_sec"] / 60)
    df["harsh_brake_rate"] = df["harsh_braking_count"] / (df["distance_km"] + 1e-6)
    df["aggression_index"] = (
        0.30 * df["avg_acceleration"]
        + 0.25 * df["avg_deceleration"]
        + 0.20 * df["jerk_mean"]
        + 0.15 * df["speed_std"]
        + 0.10 * df["harsh_braking_count"]
    )

    numeric_columns = df.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        mask = rng.random(len(df)) < 0.02
        df.loc[mask, column] = np.nan

    return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def create_preprocessor() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    return [column for column in df.columns if column not in ["driver_id", "seed_driver_style"]]


def select_top_features(processed_data: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
    pseudo_labels = KMeans(n_clusters=3, random_state=42, n_init=20).fit_predict(processed_data)
    model = RandomForestClassifier(n_estimators=300, random_state=42)
    model.fit(processed_data, pseudo_labels)

    importances = pd.DataFrame(
        {"feature": feature_names, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    return importances


def evaluate_kmeans_candidates(processed_data: np.ndarray) -> Tuple[pd.DataFrame, KMeans]:
    rows = []
    best_model = None
    best_score = -1.0

    for n_clusters in range(2, 7):
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
        labels = model.fit_predict(processed_data)
        score = silhouette_score(processed_data, labels)
        rows.append(
            {
                "n_clusters": n_clusters,
                "inertia": model.inertia_,
                "silhouette_score": score,
            }
        )
        if score > best_score:
            best_score = score
            best_model = model

    return pd.DataFrame(rows), best_model


def select_optimal_kmeans_model(
    model_selection_df: pd.DataFrame,
    processed_data: np.ndarray,
) -> Tuple[KMeans, int, str]:
    silhouette_best = int(
        model_selection_df.sort_values("silhouette_score", ascending=False).iloc[0]["n_clusters"]
    )
    inertia_drop_to_three = (
        model_selection_df.loc[model_selection_df["n_clusters"] == 2, "inertia"].iloc[0]
        - model_selection_df.loc[model_selection_df["n_clusters"] == 3, "inertia"].iloc[0]
    ) / model_selection_df.loc[model_selection_df["n_clusters"] == 2, "inertia"].iloc[0]
    silhouette_three = float(
        model_selection_df.loc[model_selection_df["n_clusters"] == 3, "silhouette_score"].iloc[0]
    )
    silhouette_best_score = float(model_selection_df["silhouette_score"].max())

    if inertia_drop_to_three >= 0.25 and silhouette_three >= 0.75 * silhouette_best_score:
        chosen_clusters = 3
        rationale = (
            "Selected 3 clusters because the elbow curve shows a large inertia drop at k=3 "
            "and the silhouette score remains strong enough to preserve the intended eco, moderate, "
            "and aggressive business segments."
        )
    else:
        chosen_clusters = silhouette_best
        rationale = "Selected the cluster count with the strongest silhouette score."

    model = KMeans(n_clusters=chosen_clusters, random_state=42, n_init=20)
    model.fit(processed_data)
    return model, chosen_clusters, rationale


def evaluate_other_models(processed_data: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    dbscan = DBSCAN(eps=0.75, min_samples=12)
    dbscan_labels = dbscan.fit_predict(processed_data)

    agglo = AgglomerativeClustering(n_clusters=3)
    agglo_labels = agglo.fit_predict(processed_data)

    rows = []
    for name, labels in [("DBSCAN", dbscan_labels), ("Hierarchical", agglo_labels)]:
        unique_labels = set(labels)
        valid_clusters = len(unique_labels - {-1})
        if valid_clusters >= 2:
            filtered = labels != -1
            score = silhouette_score(processed_data[filtered], labels[filtered])
        else:
            score = math.nan
        rows.append(
            {
                "model": name,
                "clusters_found": int(valid_clusters),
                "noise_points": int(np.sum(labels == -1)),
                "silhouette_score": score,
            }
        )

    return pd.DataFrame(rows), dbscan_labels, agglo_labels


def derive_cluster_metadata(
    features_df: pd.DataFrame,
    cluster_labels: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[int, ClusterSummary]]:
    enriched_df = features_df.copy()
    enriched_df["cluster"] = cluster_labels

    cluster_profiles = (
        enriched_df.groupby("cluster")[
            [
                "harsh_brake_rate",
                "avg_acceleration",
                "jerk_mean",
                "speed_std",
                "avg_speed",
            ]
        ]
        .mean()
        .sort_values(
            ["harsh_brake_rate", "avg_acceleration", "jerk_mean", "speed_std", "avg_speed"]
        )
    )

    sorted_clusters = cluster_profiles.index.tolist()
    labels_in_order = ["Eco-Friendly Driver", "Moderate Driver", "Aggressive Driver"]
    risk_in_order = [22, 55, 88]
    premium_in_order = [0.92, 1.10, 1.42]

    metadata: Dict[int, ClusterSummary] = {}
    for cluster_id, driver_label, risk_score, premium_multiplier in zip(
        sorted_clusters, labels_in_order, risk_in_order, premium_in_order
    ):
        row = cluster_profiles.loc[cluster_id]
        metadata[int(cluster_id)] = ClusterSummary(
            cluster_id=int(cluster_id),
            driver_label=driver_label,
            risk_score=risk_score,
            premium_multiplier=premium_multiplier,
            harsh_braking_ratio=float(row["harsh_brake_rate"]),
            acceleration_intensity=float(row["avg_acceleration"]),
            jerk_intensity=float(row["jerk_mean"]),
            speed_variability=float(row["speed_std"]),
        )

    return cluster_profiles.reset_index(), metadata


def create_driver_output(
    raw_df: pd.DataFrame,
    processed_data: np.ndarray,
    cluster_labels: np.ndarray,
    metadata: Dict[int, ClusterSummary],
) -> pd.DataFrame:
    output = raw_df.copy()
    output["cluster"] = cluster_labels
    output["driver_category"] = output["cluster"].map(
        {cluster_id: summary.driver_label for cluster_id, summary in metadata.items()}
    )
    output["risk_score"] = output["cluster"].map(
        {cluster_id: summary.risk_score for cluster_id, summary in metadata.items()}
    )
    output["premium_multiplier"] = output["cluster"].map(
        {cluster_id: summary.premium_multiplier for cluster_id, summary in metadata.items()}
    )
    output["estimated_monthly_premium"] = (12000 * output["premium_multiplier"]).round(2)
    output["insurance_band"] = pd.cut(
        output["risk_score"],
        bins=[0, 35, 70, 100],
        labels=["Low Premium", "Balanced Premium", "High Premium"],
        include_lowest=True,
    )

    pca = PCA(n_components=3, random_state=42)
    components = pca.fit_transform(processed_data)
    output["pca_1"] = components[:, 0]
    output["pca_2"] = components[:, 1]
    output["pca_3"] = components[:, 2]

    return output


def save_distribution_plots(df: pd.DataFrame, feature_columns: List[str]) -> None:
    selected_features = feature_columns[:8]
    fig, axes = plt.subplots(4, 2, figsize=(14, 18))
    for ax, feature in zip(axes.flatten(), selected_features):
        sns.histplot(df[feature], kde=True, ax=ax, color="#0077b6")
        ax.set_title(f"Distribution of {feature}")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "feature_distributions.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(14, 18))
    for ax, feature in zip(axes.flatten(), selected_features):
        sns.boxplot(x=df[feature], ax=ax, color="#90e0ef")
        ax.set_title(f"Boxplot of {feature}")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "feature_boxplots.png", dpi=200)
    plt.close(fig)


def save_heatmap(df: pd.DataFrame, feature_columns: List[str]) -> None:
    correlation = df[feature_columns].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(correlation, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "correlation_heatmap.png", dpi=200)
    plt.close(fig)


def save_elbow_and_silhouette_chart(results: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.lineplot(data=results, x="n_clusters", y="inertia", marker="o", ax=axes[0])
    axes[0].set_title("Elbow Method")
    sns.lineplot(
        data=results, x="n_clusters", y="silhouette_score", marker="o", ax=axes[1], color="#d00000"
    )
    axes[1].set_title("Silhouette Score by Cluster Count")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "kmeans_model_selection.png", dpi=200)
    plt.close(fig)


def save_dendrogram(processed_data: np.ndarray) -> None:
    sample = processed_data[:150]
    linked = linkage(sample, method="ward")
    fig, ax = plt.subplots(figsize=(14, 6))
    dendrogram(linked, truncate_mode="level", p=5, ax=ax)
    ax.set_title("Hierarchical Clustering Dendrogram (Sample)")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "hierarchical_dendrogram.png", dpi=200)
    plt.close(fig)


def save_cluster_visualizations(output_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    category_order = sorted(output_df["driver_category"].dropna().unique().tolist())
    palette = {
        "Eco-Friendly Driver": "#2a9d8f",
        "Moderate Driver": "#e9c46a",
        "Aggressive Driver": "#e76f51",
    }
    sns.scatterplot(
        data=output_df,
        x="pca_1",
        y="pca_2",
        hue="driver_category",
        hue_order=category_order,
        palette=palette,
        ax=ax,
    )
    ax.set_title("Driver Clusters in 2D PCA Space")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "cluster_pca_2d.png", dpi=220)
    plt.close(fig)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    category_to_color = palette
    for category, color in category_to_color.items():
        subset = output_df[output_df["driver_category"] == category]
        if subset.empty:
            continue
        ax.scatter(subset["pca_1"], subset["pca_2"], subset["pca_3"], label=category, alpha=0.7, c=color)
    ax.set_title("Driver Clusters in 3D PCA Space")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_zlabel("PCA 3")
    ax.legend()
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "cluster_pca_3d.png", dpi=220)
    plt.close(fig)

    tsne = TSNE(n_components=2, random_state=42, learning_rate="auto", init="pca", perplexity=35)
    embedded = tsne.fit_transform(output_df[["pca_1", "pca_2", "pca_3"]])
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter_df = output_df.copy()
    scatter_df["tsne_1"] = embedded[:, 0]
    scatter_df["tsne_2"] = embedded[:, 1]
    sns.scatterplot(
        data=scatter_df,
        x="tsne_1",
        y="tsne_2",
        hue="driver_category",
        hue_order=category_order,
        palette=palette,
        ax=ax,
    )
    ax.set_title("t-SNE Visualization of Driving Styles")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "cluster_tsne_2d.png", dpi=220)
    plt.close(fig)


def save_feature_importance_chart(importances: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    top_features = importances.head(10).sort_values("importance")
    ax.barh(top_features["feature"], top_features["importance"], color="#457b9d")
    ax.set_title("Top Features Influencing Driving Style Segmentation")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "feature_importance.png", dpi=200)
    plt.close(fig)


def build_artifacts(
    preprocessor: Pipeline,
    kmeans_model: KMeans,
    metadata: Dict[int, ClusterSummary],
    feature_columns: List[str],
) -> None:
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")
    joblib.dump(kmeans_model, MODELS_DIR / "kmeans_driver_clustering.joblib")
    with open(MODELS_DIR / "feature_columns.json", "w", encoding="utf-8") as file:
        json.dump(feature_columns, file, indent=2)
    with open(MODELS_DIR / "cluster_metadata.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                str(cluster_id): summary.__dict__
                for cluster_id, summary in metadata.items()
            },
            file,
            indent=2,
        )


def generate_trip_simulation_samples(
    metadata: Dict[int, ClusterSummary],
    raw_df: pd.DataFrame,
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows: List[Dict[str, float | int | str]] = []

    for summary in metadata.values():
        sample_row = (
            raw_df.assign(
                _distance=(
                    (raw_df["avg_acceleration"] - summary.acceleration_intensity).abs()
                    + (raw_df["jerk_mean"] - summary.jerk_intensity).abs()
                    + (raw_df["speed_std"] - summary.speed_variability).abs() / 10
                )
            )
            .sort_values("_distance")
            .iloc[0]
        )

        base_speed = float(sample_row["avg_speed"])
        base_acceleration = float(sample_row["avg_acceleration"])
        base_jerk = float(sample_row["jerk_mean"])
        for second in range(120):
            phase = second / 12
            acceleration = max(
                0.0,
                base_acceleration
                + 0.35 * np.sin(phase)
                + rng.normal(0, 0.08 + 0.05 * summary.premium_multiplier),
            )
            jerk = max(
                0.0,
                base_jerk
                + 0.20 * np.cos(phase * 1.3)
                + rng.normal(0, 0.05 + 0.04 * summary.premium_multiplier),
            )
            braking_force = max(
                0.0,
                0.45 * summary.acceleration_intensity * max(0, np.sin(phase * 0.8 - 0.6))
                + rng.normal(0, 0.05),
            )
            speed = max(
                0.0,
                base_speed
                + summary.speed_variability * np.sin(phase * 0.7)
                + rng.normal(0, 1.2 + 0.8 * summary.premium_multiplier),
            )
            event_flag = "harsh_brake" if braking_force > 0.75 * summary.acceleration_intensity else "normal"
            rows.append(
                {
                    "driver_category": summary.driver_label,
                    "risk_score": summary.risk_score,
                    "time_sec": second,
                    "speed_kmh": round(speed, 3),
                    "acceleration_ms2": round(acceleration, 3),
                    "jerk": round(jerk, 3),
                    "braking_force_ms2": round(braking_force, 3),
                    "event_flag": event_flag,
                }
            )

    simulation_df = pd.DataFrame(rows)
    simulation_df.to_csv(DATA_DIR / "simulated_trip_sequences.csv", index=False)
    return simulation_df


def save_simulation_dashboard(simulation_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True)
    metrics = [
        ("speed_kmh", "Speed (km/h)"),
        ("acceleration_ms2", "Acceleration (m/s²)"),
        ("braking_force_ms2", "Braking Force (m/s²)"),
    ]
    palette = {
        "Eco-Friendly Driver": "#2a9d8f",
        "Moderate Driver": "#e9c46a",
        "Aggressive Driver": "#e76f51",
    }
    for ax, (metric, title) in zip(axes, metrics):
        sns.lineplot(
            data=simulation_df,
            x="time_sec",
            y=metric,
            hue="driver_category",
            palette=palette,
            ax=ax,
        )
        ax.set_title(title)
        ax.legend(title="Driver Category")
    axes[-1].set_xlabel("Time (sec)")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "simulated_trip_dashboard.png", dpi=220)
    plt.close(fig)


def create_summary_report(
    model_selection_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    cluster_profiles_df: pd.DataFrame,
    importances_df: pd.DataFrame,
    chosen_clusters: int,
    selection_rationale: str,
) -> None:
    best_row = model_selection_df.loc[model_selection_df["n_clusters"] == chosen_clusters].iloc[0]
    top_features = importances_df.head(5)["feature"].tolist()

    summary = {
        "project": "Driving Style Clustering (Aggressive vs Eco)",
        "dataset_rows": int(pd.read_csv(DATA_DIR / "driving_style_synthetic.csv").shape[0]),
        "selected_kmeans_clusters": int(best_row["n_clusters"]),
        "selected_kmeans_silhouette": round(float(best_row["silhouette_score"]), 4),
        "selection_rationale": selection_rationale,
        "top_features": top_features,
        "model_comparison": comparison_df.to_dict(orient="records"),
        "cluster_profiles": cluster_profiles_df.to_dict(orient="records"),
        "deployment_features": [
            "Interactive risk scoring",
            "Insurance premium multiplier mapping",
            "Simulated second-by-second trip trajectories",
        ],
    }
    with open(OUTPUTS_DIR / "project_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    markdown_lines = [
        "# Driving Style Clustering Report",
        "",
        "## Problem Statement",
        "Build an unsupervised learning system that groups drivers by behavior so insurers can price risk dynamically.",
        "",
        "## Objective",
        "Cluster drivers into eco-friendly, moderate, and aggressive segments using telemetry indicators such as acceleration, braking, speed variability, and jerk.",
        "",
        "## Methodology",
        "- Generated 1,800 synthetic driver trips with realistic telemetry distributions.",
        "- Used median imputation and standardization for preprocessing.",
        "- Compared K-Means, DBSCAN, and Hierarchical Clustering.",
        "- Selected the best K-Means cluster count using the Elbow Method and Silhouette Score.",
        "- Interpreted clusters using mean behavioral metrics and mapped them to insurance risk scores.",
        "- Generated synthetic trip simulations for each driver archetype to support an interactive demo.",
        "",
        "## Results and Analysis",
        f"- Selected K-Means setting: {int(best_row['n_clusters'])} clusters with silhouette score {float(best_row['silhouette_score']):.4f}.",
        f"- Cluster selection rationale: {selection_rationale}",
        f"- Most influential features: {', '.join(top_features)}.",
        "- Aggressive drivers show higher acceleration, jerk, speed variation, and harsh braking rates.",
        "- Eco-friendly drivers demonstrate smoother motion patterns and lower premium risk.",
        "",
        "## Conclusion",
        "The clustering pipeline cleanly separates behavior profiles that are usable for dynamic insurance segmentation.",
        "",
        "## Future Scope",
        "- Add real telematics from vehicles or mobile sensors.",
        "- Incorporate GPS, traffic context, and road type data.",
        "- Stream scores in real time to insurance pricing APIs.",
        "- Extend the dashboard for underwriters and fleet operators.",
    ]
    (ROOT_DIR / "REPORT.md").write_text("\n".join(markdown_lines), encoding="utf-8")


def train_pipeline() -> None:
    ensure_directories()
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.facecolor"] = "white"

    raw_df = generate_synthetic_driver_dataset()
    raw_df.to_csv(DATA_DIR / "driving_style_synthetic.csv", index=False)

    feature_columns = get_feature_columns(raw_df)
    preprocessor = create_preprocessor()
    processed_data = preprocessor.fit_transform(raw_df[feature_columns])

    importances_df = select_top_features(processed_data, feature_columns)
    model_selection_df, _ = evaluate_kmeans_candidates(processed_data)
    best_kmeans_model, chosen_clusters, selection_rationale = select_optimal_kmeans_model(
        model_selection_df, processed_data
    )
    comparison_df, dbscan_labels, agglo_labels = evaluate_other_models(processed_data)

    cluster_profiles_df, metadata = derive_cluster_metadata(raw_df[feature_columns], best_kmeans_model.labels_)
    driver_output_df = create_driver_output(raw_df, processed_data, best_kmeans_model.labels_, metadata)
    simulation_df = generate_trip_simulation_samples(metadata, raw_df[feature_columns + ["seed_driver_style"]].copy())

    save_distribution_plots(raw_df, feature_columns)
    save_heatmap(raw_df.fillna(raw_df.median(numeric_only=True)), feature_columns)
    save_elbow_and_silhouette_chart(model_selection_df)
    save_dendrogram(processed_data)
    save_cluster_visualizations(driver_output_df)
    save_feature_importance_chart(importances_df)
    save_simulation_dashboard(simulation_df)

    driver_output_df.to_csv(DATA_DIR / "driver_cluster_results.csv", index=False)
    model_selection_df.to_csv(OUTPUTS_DIR / "kmeans_evaluation.csv", index=False)
    comparison_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)
    cluster_profiles_df.to_csv(OUTPUTS_DIR / "cluster_profiles.csv", index=False)
    importances_df.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)

    build_artifacts(preprocessor, best_kmeans_model, metadata, feature_columns)
    create_summary_report(
        model_selection_df,
        comparison_df,
        cluster_profiles_df,
        importances_df,
        chosen_clusters,
        selection_rationale,
    )

    print("Pipeline completed successfully.")
    print(f"Dataset saved to: {DATA_DIR / 'driving_style_synthetic.csv'}")
    print(f"Clustered output saved to: {DATA_DIR / 'driver_cluster_results.csv'}")
    print(f"Artifacts saved to: {MODELS_DIR}")
    print(f"Visualizations saved to: {OUTPUTS_DIR}")


if __name__ == "__main__":
    train_pipeline()
