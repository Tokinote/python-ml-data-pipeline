# System Architecture

The ML Data Pipeline is designed with modularity and extensibility in mind to support varying machine learning workflows.

## Core Components

1. **Orchestrator (`src/pipeline/orchestrator/`)**
   - Manages the entire lifecycle of data processing tasks.
   - Coordinates extraction, validation, feature engineering, and storage steps asynchronously.

2. **Extract & Load (`src/pipeline/extractor.py`, `src/pipeline/loader.py`)**
   - Pulls raw data from configured sources (Local filesystem, AWS S3).
   - Converts incoming streams into Pandas DataFrames and passes them to the validation layer.

3. **Validation (`src/pipeline/validation/`)**
   - Enforces data schemas using Pydantic.
   - Filters out anomalous records, drops missing essential fields, and prevents bad data from entering the feature generation phase.

4. **Feature Engineering (`src/pipeline/features/`)**
   - Transforms raw features into ML-ready inputs.
   - Includes specific modules for `imputation` (handling missing values), `encoding` (categorical transformation), `scaling` (normalization/standardization), and `selection` (dimensionality reduction).

5. **Monitoring (`src/pipeline/monitoring/`)**
   - Emits metrics on pipeline execution duration.
   - Tracks data drift over time to notify data scientists when models might need retraining.

## High-Level Data Flow

`Source -> Extractor -> Validator -> Processor (Feature Eng) -> Loader -> Destination (S3/Local)`
