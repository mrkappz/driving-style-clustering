# Driving Style Clustering Report

## Problem Statement
Build an unsupervised learning system that groups drivers by behavior so insurers can price risk dynamically.

## Objective
Cluster drivers into eco-friendly, moderate, and aggressive segments using telemetry indicators such as acceleration, braking, speed variability, and jerk.

## Methodology
- Generated 1,800 synthetic driver trips with realistic telemetry distributions.
- Used median imputation and standardization for preprocessing.
- Compared K-Means, DBSCAN, and Hierarchical Clustering.
- Selected the best K-Means cluster count using the Elbow Method and Silhouette Score.
- Interpreted clusters using mean behavioral metrics and mapped them to insurance risk scores.
- Generated synthetic trip simulations for each driver archetype to support an interactive demo.

## Results and Analysis
- Selected K-Means setting: 3 clusters with silhouette score 0.4631.
- Cluster selection rationale: Selected 3 clusters because the elbow curve shows a large inertia drop at k=3 and the silhouette score remains strong enough to preserve the intended eco, moderate, and aggressive business segments.
- Most influential features: aggression_index, max_acceleration, avg_acceleration, speed_std, jerk_std.
- Aggressive drivers show higher acceleration, jerk, speed variation, and harsh braking rates.
- Eco-friendly drivers demonstrate smoother motion patterns and lower premium risk.

## Conclusion
The clustering pipeline cleanly separates behavior profiles that are usable for dynamic insurance segmentation.

## Future Scope
- Add real telematics from vehicles or mobile sensors.
- Incorporate GPS, traffic context, and road type data.
- Stream scores in real time to insurance pricing APIs.
- Extend the dashboard for underwriters and fleet operators.