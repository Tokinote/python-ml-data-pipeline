"""Core exception classes for the ML data pipeline."""


class PipelineError(Exception):
    """Base exception for all pipeline-related errors."""
    pass


class ConfigurationError(PipelineError):
    """Raised when pipeline configuration is invalid or missing."""
    pass


class DataExtractionError(PipelineError):
    """Raised when data cannot be extracted from the source."""
    pass


class ProcessingError(PipelineError):
    """Raised when an error occurs during data processing."""
    pass


class StorageError(PipelineError):
    """Raised when data cannot be saved to the destination storage."""
    pass
