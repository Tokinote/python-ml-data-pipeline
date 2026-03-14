import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import logging

logger = logging.getLogger(__name__)

class FeatureScaler:
    """
    Scales numeric features using standard, minmax, or robust scaling.
    """
    def __init__(self, method: str = 'standard'):
        self.method = method
        self.scaler = self._get_scaler()

    def _get_scaler(self):
        if self.method == 'standard':
            return StandardScaler()
        elif self.method == 'minmax':
            return MinMaxScaler()
        elif self.method == 'robust':
            return RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {self.method}")

    def fit(self, df: pd.DataFrame) -> 'FeatureScaler':
        logger.info(f"Fitting scaler using {self.method} method")
        self.scaler.fit(df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Transforming data with fitted scaler")
        # Fix: ensure we return a DataFrame with original columns and index rather than a numpy array
        scaled_array = self.scaler.transform(df)
        return pd.DataFrame(scaled_array, columns=df.columns, index=df.index)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)
