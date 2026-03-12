import pandas as pd
import numpy as np
from typing import List, Optional
from sklearn.impute import SimpleImputer, KNNImputer
from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

class MissingValueImputer:
    """Handles missing value imputation for numerical and categorical features."""

    def __init__(
        self, 
        numeric_strategy: str = "mean", 
        categorical_strategy: str = "most_frequent", 
        n_neighbors: int = 5
    ):
        """
        Initialize the imputer with specified strategies.
        
        Args:
            numeric_strategy: Strategy for numeric data ('mean', 'median', 'most_frequent', 'knn', 'constant')
            categorical_strategy: Strategy for categorical data ('most_frequent', 'constant')
            n_neighbors: Number of neighbors to use if numeric_strategy is 'knn'
        """
        self.numeric_strategy = numeric_strategy
        self.categorical_strategy = categorical_strategy
        self.n_neighbors = n_neighbors
        
        self._numeric_imputer = None
        self._categorical_imputer = None
        self._knn_imputer = None

    def fit(
        self, 
        df: pd.DataFrame, 
        numeric_cols: Optional[List[str]] = None, 
        categorical_cols: Optional[List[str]] = None
    ) -> 'MissingValueImputer':
        """Fit the imputation models on the provided dataframe."""
        logger.info("Fitting MissingValueImputer...")
        
        if numeric_cols:
            if self.numeric_strategy == "knn":
                self._knn_imputer = KNNImputer(n_neighbors=self.n_neighbors)
                self._knn_imputer.fit(df[numeric_cols])
                logger.debug(f"Fitted KNN imputer for {len(numeric_cols)} numeric columns.")
            else:
                self._numeric_imputer = SimpleImputer(strategy=self.numeric_strategy)
                self._numeric_imputer.fit(df[numeric_cols])
                logger.debug(f"Fitted SimpleImputer ({self.numeric_strategy}) for {len(numeric_cols)} numeric columns.")

        if categorical_cols:
            self._categorical_imputer = SimpleImputer(strategy=self.categorical_strategy)
            self._categorical_imputer.fit(df[categorical_cols])
            logger.debug(f"Fitted SimpleImputer ({self.categorical_strategy}) for {len(categorical_cols)} categorical columns.")

        return self

    def transform(
        self, 
        df: pd.DataFrame, 
        numeric_cols: Optional[List[str]] = None, 
        categorical_cols: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Apply the fitted imputation models to a dataframe."""
        logger.info("Transforming data with MissingValueImputer...")
        df_out = df.copy()

        if numeric_cols:
            if self.numeric_strategy == "knn" and self._knn_imputer is not None:
                df_out[numeric_cols] = self._knn_imputer.transform(df_out[numeric_cols])
            elif self._numeric_imputer is not None:
                df_out[numeric_cols] = self._numeric_imputer.transform(df_out[numeric_cols])

        if categorical_cols and self._categorical_imputer is not None:
            df_out[categorical_cols] = self._categorical_imputer.transform(df_out[categorical_cols])

        return df_out

    def fit_transform(
        self, 
        df: pd.DataFrame, 
        numeric_cols: Optional[List[str]] = None, 
        categorical_cols: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Fit and transform the dataframe in a single step."""
        return self.fit(df, numeric_cols, categorical_cols).transform(df, numeric_cols, categorical_cols)
