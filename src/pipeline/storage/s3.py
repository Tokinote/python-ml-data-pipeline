import json
import pickle
import logging
from typing import Any, Optional

try:
    import boto3
    from botocore.exceptions import ClientError
except ImportError:
    boto3 = None
    ClientError = Exception

from src.pipeline.storage.base import BaseStorage

logger = logging.getLogger(__name__)


class S3Storage(BaseStorage):
    """AWS S3 storage backend for pipeline artifacts and data."""

    def __init__(self, bucket_name: str, region_name: Optional[str] = None):
        if boto3 is None:
            raise ImportError("boto3 is required for S3Storage. Install it with 'pip install boto3'")
        
        self.bucket_name = bucket_name
        self.s3_client = boto3.client('s3', region_name=region_name)
        logger.info(f"Initialized S3Storage with bucket: {bucket_name}")

    def save(self, data: Any, path: str, format: str = 'json', **kwargs) -> str:
        """Save data to S3 bucket."""
        try:
            if format == 'json':
                body = json.dumps(data).encode('utf-8')
            elif format == 'pickle':
                body = pickle.dumps(data)
            elif format == 'csv':
                body = data.encode('utf-8') if isinstance(data, str) else data
            else:
                raise ValueError(f"Unsupported format: {format}")

            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=path,
                Body=body
            )
            s3_uri = f"s3://{self.bucket_name}/{path}"
            logger.info(f"Successfully saved data to {s3_uri}")
            return s3_uri
        except ClientError as e:
            logger.error(f"Failed to save data to S3: {e}")
            raise

    def load(self, path: str, format: str = 'json', **kwargs) -> Any:
        """Load data from S3 bucket."""
        try:
            response = self.s3_client.get_object(
                Bucket=self.bucket_name,
                Key=path
            )
            body = response['Body'].read()

            if format == 'json':
                return json.loads(body.decode('utf-8'))
            elif format == 'pickle':
                return pickle.loads(body)
            elif format == 'csv':
                return body.decode('utf-8')
            else:
                raise ValueError(f"Unsupported format: {format}")
        except ClientError as e:
            logger.error(f"Failed to load data from S3 key {path}: {e}")
            raise

    def exists(self, path: str) -> bool:
        """Check if an object exists in S3."""
        try:
            self.s3_client.head_object(Bucket=self.bucket_name, Key=path)
            return True
        except ClientError as e:
            if getattr(e, 'response', {}).get('Error', {}).get('Code') == '404':
                return False
            raise

    def delete(self, path: str) -> bool:
        """Delete an object from S3."""
        try:
            self.s3_client.delete_object(Bucket=self.bucket_name, Key=path)
            logger.info(f"Deleted {path} from {self.bucket_name}")
            return True
        except ClientError as e:
            logger.error(f"Failed to delete {path} from S3: {e}")
            return False
