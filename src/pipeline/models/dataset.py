from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import pandas as pd


@dataclass
class MLDataset:
    """Data structure representing a split ML dataset ready for modeling."""
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    X_val: Optional[pd.DataFrame] = None
    y_val: Optional[pd.Series] = None
    
    @property
    def has_validation(self) -> bool:
        """Check if validation set is present."""
        return self.X_val is not None and self.y_val is not None
        
    def get_train_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Return training features and target."""
        return self.X_train, self.y_train
        
    def get_test_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Return testing features and target."""
        return self.X_test, self.y_test
        
    def get_val_data(self) -> Tuple[Optional[pd.DataFrame], Optional[pd.Series]]:
        """Return validation features and target if they exist."""
        return self.X_val, self.y_val
        
    def summary(self) -> Dict[str, int]:
        """Provide a summary of the dataset splits and shapes."""
        return {
            "train_samples": len(self.X_train),
            "test_samples": len(self.X_test),
            "val_samples": len(self.X_val) if self.has_validation else 0,
            "feature_count": len(self.X_train.columns)
        }
