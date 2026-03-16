# Monitoring and Observability

The pipeline includes a comprehensive monitoring system to track execution metrics, detect data drift, and alert on failures.

## Metrics Tracking

The `MetricsTracker` records timing, data volume, and success rates for pipeline runs. Metrics can be output to standard logging or integrated with external monitoring systems like Prometheus or Datadog.

## Data Drift Detection

The `DriftDetector` component analyzes incoming datasets against baseline distributions to identify statistically significant shifts in feature distributions.

Key statistical tests used:
- **Kolmogorov-Smirnov (KS) test**: For continuous features.
- **Chi-Square test**: For categorical features.

## Alerts and Health Checks

The pipeline supports configurable alerts to notify teams when:
- Data quality validation fails (schema mismatches, missing values).
- Significant data drift is detected.
- Pipeline execution errors occur.

Health checks ensure external dependencies (like S3 buckets, model registries) are reachable and properly configured before initiating expensive pipeline runs.
