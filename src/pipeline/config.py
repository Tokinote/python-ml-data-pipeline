import os
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

@dataclass
class StorageConfig:
    type: str = "local"
    local_path: str = "./data"
    s3_bucket: Optional[str] = None
    s3_prefix: str = "data/"

@dataclass
class FeaturesConfig:
    target_column: str = "target"
    categorical: List[str] = field(default_factory=list)
    numerical: List[str] = field(default_factory=list)
    datetime: List[str] = field(default_factory=list)
    drop_columns: List[str] = field(default_factory=list)

@dataclass
class MonitoringConfig:
    enable_health_checks: bool = True
    enable_drift_detection: bool = True
    alert_emails: List[str] = field(default_factory=list)

@dataclass
class PipelineConfig:
    env: str = "dev"
    log_level: str = "INFO"
    storage: StorageConfig = field(default_factory=StorageConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PipelineConfig":
        storage_data = data.get("storage", {})
        features_data = data.get("features", {})
        monitoring_data = data.get("monitoring", {})

        storage = StorageConfig(**storage_data)
        features = FeaturesConfig(**features_data)
        monitoring = MonitoringConfig(**monitoring_data)

        return cls(
            env=data.get("env", "dev"),
            log_level=data.get("log_level", "INFO"),
            storage=storage,
            features=features,
            monitoring=monitoring
        )
        
    @classmethod
    def from_json(cls, filepath: str) -> "PipelineConfig":
        if not os.path.exists(filepath):
            logger.warning(f"Config file {filepath} not found. Using defaults.")
            return cls()
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

def load_config(config_path: Optional[str] = None) -> PipelineConfig:
    path = config_path or os.getenv("PIPELINE_CONFIG_PATH", "config.json")
    return PipelineConfig.from_json(path)
