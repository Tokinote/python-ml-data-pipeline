from typing import Dict, Any
from src.pipeline.utils.logger import get_logger
from src.pipeline.extractor import DataExtractor
from src.pipeline.processor import DataProcessor
from src.pipeline.loader import DataLoader
from src.pipeline.validation.validator import DataValidator
from src.pipeline.monitoring.metrics import MetricsCollector

logger = get_logger(__name__)

class PipelineManager:
    """
    Orchestrates the execution of the entire ML data pipeline.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.metrics = MetricsCollector()
        self._initialize_components()

    def _initialize_components(self) -> None:
        """Extracted component initialization into a dedicated method."""
        logger.info("Initializing pipeline components")
        self.extractor = DataExtractor(self.config.get("extraction", {}))
        self.processor = DataProcessor(self.config.get("processing", {}))
        self.validator = DataValidator(self.config.get("validation", {}))
        self.loader = DataLoader(self.config.get("loading", {}))

    def run(self) -> bool:
        """Execute the pipeline steps sequentially."""
        logger.info("Starting ML data pipeline execution")
        self.metrics.start_run()
        try:
            raw_data = self._extract_data()
            processed_data = self._process_data(raw_data)
            self._validate_data(processed_data)
            self._load_data(processed_data)
            
            self.metrics.end_run(status="success")
            logger.info("Pipeline execution completed successfully")
            return True
        except Exception as e:
            self.metrics.end_run(status="failed", error=str(e))
            logger.error(f"Pipeline execution failed: {str(e)}")
            return False

    def _extract_data(self) -> Any:
        logger.info("Step 1: Extracting data")
        return self.extractor.extract()

    def _process_data(self, data: Any) -> Any:
        logger.info("Step 2: Processing data")
        return self.processor.process(data)

    def _validate_data(self, data: Any) -> None:
        logger.info("Step 3: Validating data")
        self.validator.validate(data)

    def _load_data(self, data: Any) -> None:
        logger.info("Step 4: Loading data")
        self.loader.load(data)
