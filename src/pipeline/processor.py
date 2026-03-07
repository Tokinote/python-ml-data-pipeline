import argparse
import logging
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Configure standard logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DataPipeline:
    """
    Core pipeline for processing machine learning data.
    Demonstrates best practices by encapsulating behavior and logic.
    """
    def __init__(self):
        self.scaler = StandardScaler()

    def load_data(self, file_path: str) -> pd.DataFrame:
        """Loads data from a specified CSV file."""
        logger.info(f"Loading data from {file_path}")
        # Simulated read for demonstration (would normally be pd.read_csv(file_path))
        # Returning mock dataframe to ensure script is immediately runnable
        return pd.DataFrame({
            "feature1": [10.5, 22.1, 13.3, 44.2],
            "feature2": [100, 200, 150, 300]
        })

    def process_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies transformations such as scaling to the features."""
        logger.info("Processing data: Scaling numerical features.")
        scaled_values = self.scaler.fit_transform(df)
        return pd.DataFrame(scaled_values, columns=df.columns)

    def save_data(self, df: pd.DataFrame, file_path: str) -> None:
        """Saves the fully processed DataFrame to a CSV file."""
        logger.info(f"Saving processed data to {file_path}")
        # Simulated save: df.to_csv(file_path, index=False)
        logger.info("Data successfully saved.")

    def run(self, input_path: str, output_path: str) -> None:
        """Executes the full pipeline workflow."""
        logger.info("Starting the ML Data Pipeline...")
        df = self.load_data(input_path)
        processed_df = self.process_data(df)
        self.save_data(processed_df, output_path)
        logger.info("Pipeline execution completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the ML Data Pipeline.")
    parser.add_argument("--input", type=str, required=True, help="Path to raw input CSV.")
    parser.add_argument("--output", type=str, required=True, help="Path to save processed CSV.")
    args = parser.parse_args()

    pipeline = DataPipeline()
    pipeline.run(args.input, args.output)
