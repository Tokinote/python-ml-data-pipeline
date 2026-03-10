from src.pipeline.storage.base import BaseStorage
from src.pipeline.storage.local import LocalStorage
from src.pipeline.storage.s3 import S3Storage

__all__ = [
    "BaseStorage",
    "LocalStorage",
    "S3Storage"
]
