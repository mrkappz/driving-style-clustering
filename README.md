# Driving Style Clustering (Aggressive vs Eco)

This project builds a complete unsupervised machine learning workflow to segment drivers into behavior-based categories such as eco-friendly, moderate, and aggressive. The resulting clusters are translated into risk scores that can support dynamic motor insurance pricing.

## Problem Statement

Insurance pricing often depends on historical claims rather than live behavior. This project uses driving telemetry patterns to discover hidden driver segments without supervised labels, enabling data-driven pricing and risk profiling.

## Objective

- Cluster drivers using telemetry data such as acceleration, braking, speed variation, jerk, time intervals, and distance traveled.
- Compare multiple clustering methods.
- Interpret clusters as business-friendly driver categories.
- Assign a 0-100 risk score for pricing decisions.
- Provide a simple app for interactive predictions.
- Simulate second-by-second trip behavior for a more intuitive business demo.

## Project Structure

```text
F:\ev-project
|-- data
|   |-- driving_style_synthetic.csv
|   `-- driver_cluster_results.csv
|-- models
|   |-- cluster_metadata.json
|   |-- feature_columns.json
|   |-- kmeans_driver_clustering.joblib
|   `-- preprocessor.joblib
|-- outputs
|   |-- cluster_pca_2d.png
|   |-- cluster_pca_3d.png
|   |-- cluster_profiles.csv
|   |-- cluster_tsne_2d.png
|   |-- correlation_heatmap.png
|   |-- feature_boxplots.png
|   |-- feature_distributions.png
|   |-- feature_importance.csv
|   |-- feature_importance.png
|   |-- hierarchical_dendrogram.png
|   |-- kmeans_evaluation.csv
|   |-- kmeans_model_selection.png
|   |-- model_comparison.csv
|   |-- simulated_trip_dashboard.png
|   `-- project_summary.json
|-- src
|   `-- pipeline.py
|-- REPORT.md
|-- README.md
|-- requirements.txt
`-- streamlit_app.py
```

## Dataset

The project generates a synthetic dataset of 1,800 driver sessions with these features:

- `avg_acceleration`
- `max_acceleration`
- `avg_deceleration`
- `harsh_braking_count`
- `avg_speed`
- `speed_std`
- `jerk_mean`
- `jerk_std`
- `time_interval_sec`
- `distance_km`

Feature engineering adds:

- `accel_to_brake_ratio`
- `speed_change_rate`
- `trip_efficiency`
- `harsh_brake_rate`
- `aggression_index`

The generator also injects a small amount of missing data so preprocessing is realistic.
It also produces simulated trip sequences for each archetype so the project can demonstrate driver behavior over time, not just static clustering.

## Methodology

1. Generate synthetic telemetry data for eco, moderate, and aggressive patterns.
2. Handle missing values with median imputation.
3. Standardize features.
4. Use pseudo-label feature importance to rank useful inputs.
5. Compare K-Means, DBSCAN, and Hierarchical Clustering.
6. Select the optimal K-Means cluster count using elbow and silhouette analysis.
7. Interpret clusters and map them to risk scores and insurance pricing bands.
8. Visualize the segments with PCA and t-SNE.
9. Simulate time-series driving traces and premium adjustments for the deployment demo.

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the training pipeline:

```bash
python src/pipeline.py
```

Launch the app:

```bash
streamlit run streamlit_app.py
```

## Outputs

- Synthetic dataset with 1,800+ rows
- Final driver cluster assignments
- Model comparison tables
- Feature importance analysis
- EDA plots and cluster visualizations
- Risk score mapping for insurance pricing
- Interactive Streamlit demo with trip simulation and pricing scenario analysis

## Risk Score Logic

- Eco-Friendly Driver: score around 22, lower premium
- Moderate Driver: score around 55, balanced premium
- Aggressive Driver: score around 88, higher premium

## Advanced Demo Features

- Live behavior gauge for risk profile interpretation
- Synthetic trip playback showing speed, acceleration, jerk, and braking trends
- Premium simulation using both cluster risk and harsh-event loading
- Saved archetype trip sequences for presentations and dashboards

## Future Scope

- Real-time IoT telemetry ingestion
- GPS and road-context enrichment
- Mobile sensor integration
- API integration with insurance pricing engines
- Underwriter dashboard with live portfolio segmentation
