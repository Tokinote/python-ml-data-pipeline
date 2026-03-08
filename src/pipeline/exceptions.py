class PipelineError(Exception):
    """Base exception for pipeline errors."""
    pass

class ExtractionError(PipelineError):
    """Raised when data extraction fails."""
    pass

class ProcessingError(PipelineError):
    """Raised when data processing fails."""
    pass

class ValidationError(PipelineError):
    """Raised when data validation fails."""
    pass
