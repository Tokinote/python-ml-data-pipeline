"""Local file system storage implementation."""
from pathlib import Path
from typing import List

from src.pipeline.exceptions import PipelineError
from .base import BaseStorage


class LocalStorage(BaseStorage):
    """Local filesystem storage backend."""

    def __init__(self, base_dir: str = ""):
        """Initialize with an optional base directory.

        Args:
            base_dir (str): Base path for all local storage operations.
        """
        self.base_dir = Path(base_dir)

    def _get_full_path(self, path: str) -> Path:
        """Resolve the full path against the base directory."""
        return self.base_dir / path

    def read(self, path: str) -> bytes:
        """Read data from local filesystem."""
        full_path = self._get_full_path(path)
        if not full_path.exists():
            raise PipelineError(f"File not found: {full_path}")
        return full_path.read_bytes()

    def write(self, path: str, data: bytes) -> None:
        """Write data to local filesystem."""
        full_path = self._get_full_path(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_bytes(data)

    def exists(self, path: str) -> bool:
        """Check if file exists locally."""
        return self._get_full_path(path).exists()

    def list_files(self, prefix: str) -> List[str]:
        """List files recursively in directory."""
        full_path = self._get_full_path(prefix)
        if not full_path.exists() or not full_path.is_dir():
            return []
        return [str(p.relative_to(self.base_dir)) for p in full_path.rglob('*') if p.is_file()]
