import json
import os
import pandas as pd
from pathlib import Path
from typing import Any

from src.pipeline.storage.base import BaseStorage
from src.pipeline.utils.logger import get_logger

logger = get_logger(__name__)


class LocalStorage(BaseStorage):
    """Local file system implementation of the BaseStorage interface."""

    def __init__(self, base_dir: str = "."):
        self.base_dir = Path(base_dir).resolve()
        logger.debug(f"Initialized LocalStorage with base_dir={self.base_dir}")

    def _get_full_path(self, path: str) -> Path:
        """Helper to resolve the full absolute path safely."""
        return self.base_dir / path

    def save(self, data: Any, path: str, **kwargs) -> None:
        """Save data to the local file system."""
        full_path = self._get_full_path(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)

        if isinstance(data, pd.DataFrame):
            data.to_csv(full_path, index=False, **kwargs)
        elif isinstance(data, dict):
            with open(full_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, **kwargs)
        else:
            with open(full_path, 'w', encoding='utf-8') as f:
                f.write(str(data))

        logger.info(f"Successfully saved data to {full_path}")

    def load(self, path: str, **kwargs) -> Any:
        """Load data from the local file system based on file extension."""
        full_path = self._get_full_path(path)
        
        if not self.exists(path):
            logger.error(f"File not found: {full_path}")
            raise FileNotFoundError(f"File not found: {full_path}")

        if full_path.suffix == '.csv':
            return pd.read_csv(full_path, **kwargs)
        elif full_path.suffix == '.json':
            with open(full_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            with open(full_path, 'r', encoding='utf-8') as f:
                return f.read()

    def exists(self, path: str) -> bool:
        """Check if file exists in the local file system."""
        return self._get_full_path(path).is_file()

    def delete(self, path: str) -> bool:
        """Delete a file from the local file system."""
        full_path = self._get_full_path(path)
        if self.exists(path):
            os.remove(full_path)
            logger.info(f"Deleted file {full_path}")
            return True
            
        logger.warning(f"File does not exist, cannot delete: {full_path}")
        return False
