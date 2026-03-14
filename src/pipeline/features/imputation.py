import pandas as pd
from sklearn.impute import SimpleImputer
import logging

logger = logging.getLogger(__name__)

class DataImputer:
    """
    Handles missing value imputation for dataset features.
    """
    def __init__(self, strategy: str = 'mean', fill_value=None):
        self.strategy = strategy
        self.fill_value = fill_value
        self.imputer = SimpleImputer(strategy=self.strategy, fill_value=self.fill_value)

    def fit(self, df: pd.DataFrame) -> 'DataImputer':
        logger.info(f"Fitting imputer with strategy: {self.strategy}")
        self.imputer.fit(df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Transforming data with fitted imputer")
        # Fix: ensure we return a DataFrame with original columns and index rather than a numpy array
        imputed_array = self.imputer.transform(df)
        return pd.DataFrame(imputed_array, columns=df.columns, index=df.index)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)
