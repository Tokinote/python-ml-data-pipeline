# Python ML Data Pipeline

A robust machine learning data pipeline built with Python, designed for scalable data extraction, processing, feature engineering, and monitoring.

## Features

- **Data Extraction**: Load data from various sources including local files and AWS S3.
- **Processing**: Clean, transform, and validate datasets using extensible processors.
- **Feature Engineering**: Modular components for scaling, encoding, imputation, and feature selection.
- **Validation**: Schema enforcement and data quality checks.
- **Monitoring**: Built-in metrics tracking, health checks, and data drift detection.
- **Storage**: Pluggable storage backends (Local, S3).

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from pipeline.orchestrator.pipeline_manager import PipelineManager
from pipeline.config import PipelineConfig

config = PipelineConfig()
manager = PipelineManager(config=config)
manager.run()
```

## Documentation

Detailed documentation is available in the `docs/` directory:
- [Monitoring & Observability](docs/monitoring.md)

## Development

Use pre-commit hooks to ensure code quality:

```bash
pre-commit install
```
