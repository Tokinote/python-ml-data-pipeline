import os
from dataclasses import dataclass, field


@dataclass
class PipelineConfig:
    """Configuration settings for the ML data pipeline."""
    source_dir: str = field(default_factory=lambda: os.getenv("PIPELINE_SOURCE_DIR", "./data/raw"))
    output_dir: str = field(default_factory=lambda: os.getenv("PIPELINE_OUTPUT_DIR", "./data/processed"))
    batch_size: int = field(default_factory=lambda: int(os.getenv("PIPELINE_BATCH_SIZE", "1000")))
    log_level: str = field(default_factory=lambda: os.getenv("PIPELINE_LOG_LEVEL", "INFO"))


def get_config() -> PipelineConfig:
    """
    Retrieve the current pipeline configuration.
    
    Returns:
        PipelineConfig: Instantiated configuration object.
    """
    return PipelineConfig()
