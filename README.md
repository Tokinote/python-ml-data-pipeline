# Python ML Data Pipeline 291

A robust, scalable machine learning data pipeline written in Python.

## Features
- **Data Extraction & Loading**: Modular extractors and loaders for various data sources.
- **Feature Engineering**: Comprehensive feature transformations, scaling, imputation, and selection.
- **Data Validation**: Strict schema enforcement and anomaly detection.
- **Monitoring**: Health checks, metrics tracking, and drift detection.
- **Storage**: Pluggable storage backends including Local and AWS S3.

## Installation

```bash
pip install -r requirements.txt
```

Alternatively, you can install the project as a package:

```bash
pip install -e .
```

## Documentation

For detailed information about specific pipeline components, please refer to the following guides:

- [Features & Engineering](docs/features.md)
- [Storage Backends](docs/storage.md)
- [Monitoring & Alerts](docs/monitoring.md)
- [Data Validation](docs/validation.md)

## Quick Start

Run the pipeline using the orchestrator:

```python
from pipeline.orchestrator.pipeline_manager import PipelineManager
from pipeline.config import load_config

config = load_config("config.yaml")
manager = PipelineManager(config=config)
manager.run()
```

## Development

This project uses `pre-commit` to ensure code quality. Before committing, please install the pre-commit hooks:

```bash
pre-commit install
```