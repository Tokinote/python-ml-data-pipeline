import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class PipelineConfig:
    """
    Configuration settings for the ML Data Pipeline.
    Uses environment variables with fallback defaults.
    """
    environment: str = os.getenv("PIPELINE_ENV", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    
    # File paths
    data_dir: str = os.getenv("DATA_DIR", "./data")
    model_dir: str = os.getenv("MODEL_DIR", "./models")
    
    # AWS Settings
    s3_bucket: Optional[str] = os.getenv("S3_BUCKET_NAME")
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")

    @property
    def is_production(self) -> bool:
        """
        Check if the pipeline is running in a production environment.
        
        Returns:
            bool: True if environment is 'production', False otherwise.
        """
        return self.environment.lower() == "production"


# Global configuration singleton
config = PipelineConfig()
