import logging
from typing import Tuple, Optional
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit

logger = logging.getLogger(__name__)


class DataSplitter:
    """Base class for data splitting operations."""
    
    def split(self, df: pd.DataFrame, **kwargs) -> Tuple[pd.DataFrame, ...]:
        raise NotImplementedError("Subclasses must implement the split method.")


class RandomSplitter(DataSplitter):
    """Randomly splits data into train, test, and optional validation sets."""
    
    def __init__(self, test_size: float = 0.2, val_size: float = 0.0, random_state: int = 42):
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state

    def split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, ...]:
        logger.info(f"Performing random split with test_size={self.test_size}, val_size={self.val_size}")
        
        if self.val_size > 0:
            # First split out test set
            train_val_df, test_df = train_test_split(
                df, test_size=self.test_size, random_state=self.random_state
            )
            # Then split out validation set from remaining
            adjusted_val_size = self.val_size / (1.0 - self.test_size)
            train_df, val_df = train_test_split(
                train_val_df, test_size=adjusted_val_size, random_state=self.random_state
            )
            return train_df, val_df, test_df
        
        train_df, test_df = train_test_split(
            df, test_size=self.test_size, random_state=self.random_state
        )
        return train_df, test_df


class StratifiedSplitter(DataSplitter):
    """Splits data preserving the percentage of samples for each class."""
    
    def __init__(self, target_col: str, test_size: float = 0.2, random_state: int = 42):
        self.target_col = target_col
        self.test_size = test_size
        self.random_state = random_state

    def split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        logger.info(f"Performing stratified split on '{self.target_col}'")
        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in dataframe")
            
        splitter = StratifiedShuffleSplit(
            n_splits=1, 
            test_size=self.test_size, 
            random_state=self.random_state
        )
        
        train_idx, test_idx = next(splitter.split(df, df[self.target_col]))
        
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()
            
        return train_df, test_df


class TimeSeriesSplitter(DataSplitter):
    """Splits time series data temporally."""
    
    def __init__(self, date_col: str, test_size: float = 0.2):
        self.date_col = date_col
        self.test_size = test_size

    def split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        logger.info(f"Performing time series split on '{self.date_col}'")
        if self.date_col not in df.columns:
            raise ValueError(f"Date column '{self.date_col}' not found in dataframe")

        df_sorted = df.sort_values(by=self.date_col)
        split_idx = int(len(df_sorted) * (1 - self.test_size))
        
        train_df = df_sorted.iloc[:split_idx].copy()
        test_df = df_sorted.iloc[split_idx:].copy()
        
        return train_df, test_df
