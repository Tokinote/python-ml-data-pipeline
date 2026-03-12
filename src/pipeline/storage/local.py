import json
from pathlib import Path
from typing import Any, Dict, Union
import pandas as pd

from src.pipeline.storage.base import StorageBackend
from src.pipeline.utils.logger import get_logger

logger = get_logger(__name__)

class LocalStorage(StorageBackend):
    """Local file system storage backend."""

    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Initialized LocalStorage at {self.base_dir}")

    def _get_full_path(self, path: str) -> Path:
        """Resolve the full path and ensure parent directories exist."""
        full_path = self.base_dir / path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        return full_path

    def save_data(self, data: Union[pd.DataFrame, Dict[str, Any]], path: str, **kwargs) -> str:
        full_path = self._get_full_path(path)
        logger.info(f"Saving data to {full_path}")

        if isinstance(data, pd.DataFrame):
            if full_path.suffix == '.csv':
                data.to_csv(full_path, index=kwargs.get('index', False))
            elif full_path.suffix == '.parquet':
                data.to_parquet(full_path, index=kwargs.get('index', False))
            else:
                raise ValueError(f"Unsupported DataFrame format: {full_path.suffix}")
        else:
            with open(full_path, 'w') as f:
                json.dump(data, f, indent=kwargs.get('indent', 4))

        return str(full_path)

    def load_data(self, path: str, **kwargs) -> Union[pd.DataFrame, Dict[str, Any]]:
        full_path = self.base_dir / path
        logger.info(f"Loading data from {full_path}")

        if not self.exists(path):
            raise FileNotFoundError(f"File not found: {full_path}")

        if full_path.suffix == '.csv':
            return pd.read_csv(full_path, **kwargs)
        elif full_path.suffix == '.parquet':
            return pd.read_parquet(full_path, **kwargs)
        elif full_path.suffix == '.json':
            with open(full_path, 'r') as f:
                return json.load(f)
        else:
            raise ValueError(f"Unsupported file format: {full_path.suffix}")

    def exists(self, path: str) -> bool:
        return (self.base_dir / path).exists()
