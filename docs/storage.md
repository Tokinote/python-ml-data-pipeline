# Storage Integration

The data pipeline supports multiple storage backends to read raw data and persist processed datasets, models, and artifacts. The storage modules are located in `src/pipeline/storage/`.

## Base Storage (`base.py`)
Defines the `BaseStorage` abstract class, which standardizes the interface for all storage implementations.

**Core Methods:**
- `read(path: str) -> Any`
- `write(data: Any, path: str) -> bool`
- `exists(path: str) -> bool`
- `delete(path: str) -> bool`

## Local Storage (`local.py`)
Handles reading and writing files to the local filesystem. Useful for development and local testing.
- Supports CSV, JSON, Parquet, and Pickle formats.
- Manages directory creation and file permissions automatically.

## S3 Storage (`s3.py`)
Provides integration with Amazon S3 for cloud-based distributed storage.
- Requires `boto3` library and appropriate AWS credentials.
- Handles multipart uploads for large files.
- Supports transparent serialization and deserialization of DataFrames directly to/from S3.

## Usage Example

```python
from pipeline.storage.s3 import S3Storage

# Initialize S3 storage
storage = S3Storage(bucket_name="my-ml-pipeline-bucket")

# Write a dataset to S3
storage.write(dataframe, "processed/dataset.parquet")

# Read a dataset from S3
loaded_df = storage.read("processed/dataset.parquet")
```
