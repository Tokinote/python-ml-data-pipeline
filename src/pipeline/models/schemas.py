"""Pydantic schemas for data pipeline records."""
from datetime import datetime
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field


class PipelineRecord(BaseModel):
    """Base schema for a single record flowing through the pipeline."""
    
    id: str = Field(..., description="Unique identifier for the record")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow, 
        description="Record creation/extraction time"
    )
    features: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Extracted and processed features"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default_factory=dict, 
        description="Additional record metadata"
    )


class BatchMetadata(BaseModel):
    """Metadata schema for a batch of records."""
    
    batch_id: str = Field(..., description="Unique identifier for the batch")
    source: str = Field(..., description="Data source identifier")
    record_count: int = Field(..., description="Number of records in the batch")
    processing_time_ms: Optional[float] = Field(
        None, 
        description="Total processing time in milliseconds"
    )
    status: str = Field(
        default="pending", 
        description="Current status of the batch (e.g., pending, success, failed)"
    )
