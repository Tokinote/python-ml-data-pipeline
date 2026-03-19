# Python ML Data Pipeline

A robust and scalable machine learning data pipeline project designed to handle extraction, validation, feature engineering, and loading.

## Features
- **Data Extraction & Loading**: Support for local and S3 storage.
- **Feature Engineering**: Imputation, scaling, encoding, and selection.
- **Data Validation**: Schema validation and data quality checks.
- **Monitoring**: Health checks, alerts, and data drift detection.
- **Orchestration**: Manage end-to-end pipeline execution.

## Documentation
- [Architecture Overview](docs/architecture.md)
- [Feature Engineering](docs/features.md)
- [Storage Configuration](docs/storage.md)
- [Data Validation](docs/validation.md)
- [Monitoring & Alerts](docs/monitoring.md)

## Quickstart
```bash
# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python -m src.pipeline.orchestrator.pipeline_manager
```
