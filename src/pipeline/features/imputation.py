import pandas as pd
from typing import List, Optional
from sklearn.impute import SimpleImputer
from pipeline.utils.logger import get_logger
from pipeline.exceptions import PipelineError

logger = get_logger(__name__)

class DataImputer:
    """
    Stateful imputer for handling missing values in both numeric 
    and categorical columns independently.
    """
    def __init__(self, numeric_strategy: str = 'mean', categorical_strategy: str = 'most_frequent'):
        self.numeric_strategy = numeric_strategy
        self.categorical_strategy = categorical_strategy
        self.numeric_imputer = SimpleImputer(strategy=numeric_strategy)
        self.categorical_imputer = SimpleImputer(strategy=categorical_strategy)
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self._is_fitted = False

    def fit(self, df: pd.DataFrame) -> 'DataImputer':
        """Learns imputation values from the dataset."""
        self.numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        self.categorical_cols = df.select_dtypes(exclude=['number']).columns.tolist()

        if self.numeric_cols:
            self.numeric_imputer.fit(df[self.numeric_cols])
        if self.categorical_cols:
            self.categorical_imputer.fit(df[self.categorical_cols])

        self._is_fitted = True
        logger.info("DataImputer fitted successfully.")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies the learned imputation values to the dataset."""
        if not self._is_fitted:
            raise PipelineError("Imputer must be fitted before calling transform.")

        df_imputed = df.copy()

        if self.numeric_cols:
            # Ensure columns exist in the dataframe before transforming
            missing_cols = [c for c in self.numeric_cols if c not in df.columns]
            if missing_cols:
                raise PipelineError(f"Missing numeric columns for imputation: {missing_cols}")
            df_imputed[self.numeric_cols] = self.numeric_imputer.transform(df[self.numeric_cols])
            logger.debug(f"Imputed {len(self.numeric_cols)} numeric columns with '{self.numeric_strategy}'.")

        if self.categorical_cols:
            missing_cols = [c for c in self.categorical_cols if c not in df.columns]
            if missing_cols:
                raise PipelineError(f"Missing categorical columns for imputation: {missing_cols}")
            df_imputed[self.categorical_cols] = self.categorical_imputer.transform(df[self.categorical_cols])
            logger.debug(f"Imputed {len(self.categorical_cols)} categorical columns with '{self.categorical_strategy}'.")

        return df_imputed

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fits and transforms the dataset in a single operation."""
        return self.fit(df).transform(df)
