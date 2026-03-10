"""Storage interfaces and implementations for the ML data pipeline."""
from .base import BaseStorage
from .local import LocalStorage

__all__ = ["BaseStorage", "LocalStorage"]
