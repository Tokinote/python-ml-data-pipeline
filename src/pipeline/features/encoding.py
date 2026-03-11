import pandas as pd
import numpy as np
from typing import List, Dict, Union
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

from pipeline.utils.logger import get_logger
from pipeline.exceptions import PipelineError

logger = get_logger(__name__)


class CategoricalEncoder:
    """Handles categorical data encoding for the pipeline."""

    def __init__(self, method: str = "onehot", handle_unknown: str = "ignore"):
        """
        Initialize the encoder.
        
        Args:
            method (str): Encoding method ('onehot' or 'label')
            handle_unknown (str): How to handle unknown categories in transform ('ignore' or 'error')
        """
        self.method = method
        self.handle_unknown = handle_unknown
        self.encoders: Dict[str, Union[OneHotEncoder, LabelEncoder]] = {}
        self.columns: List[str] = []
        
    def fit(self, df: pd.DataFrame, columns: List[str]) -> 'CategoricalEncoder':
        """Fit encoders to the specified columns."""
        self.columns = columns
        logger.info(f"Fitting {self.method} encoder on {len(columns)} columns")
        
        try:
            if self.method == "onehot":
                self._fit_onehot(df[columns])
            elif self.method == "label":
                self._fit_label(df[columns])
            else:
                raise ValueError(f"Unknown encoding method: {self.method}")
            return self
        except Exception as e:
            logger.error(f"Failed to fit categorical encoder: {str(e)}")
            raise PipelineError(f"Encoding fit error: {str(e)}") from e

    def _fit_onehot(self, df: pd.DataFrame) -> None:
        self.encoders['onehot'] = OneHotEncoder(
            sparse_output=False,
            handle_unknown=self.handle_unknown
        )
        self.encoders['onehot'].fit(df)

    def _fit_label(self, df: pd.DataFrame) -> None:
        for col in df.columns:
            le = LabelEncoder()
            le.fit(df[col].astype(str))
            self.encoders[col] = le

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform the dataframe using fitted encoders."""
        if not self.columns:
            logger.warning("No columns were fitted for encoding.")
            return df

        logger.info(f"Transforming columns with {self.method} encoder")
        result_df = df.copy()
        
        try:
            if self.method == "onehot":
                return self._transform_onehot(result_df)
            elif self.method == "label":
                return self._transform_label(result_df)
            return result_df
        except Exception as e:
            logger.error(f"Failed to transform categorical columns: {str(e)}")
            raise PipelineError(f"Encoding transform error: {str(e)}") from e

    def _transform_onehot(self, df: pd.DataFrame) -> pd.DataFrame:
        encoder = self.encoders['onehot']
        encoded_data = encoder.transform(df[self.columns])
        feature_names = encoder.get_feature_names_out(self.columns)
        
        encoded_df = pd.DataFrame(
            encoded_data,
            columns=feature_names,
            index=df.index
        )
        
        df = df.drop(columns=self.columns)
        return pd.concat([df, encoded_df], axis=1)

    def _transform_label(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.columns:
            if col in self.encoders:
                le = self.encoders[col]
                series = df[col].astype(str)
                known_classes = set(le.classes_)
                
                is_unknown = ~series.isin(known_classes)
                if is_unknown.any():
                    if self.handle_unknown == 'error':
                        raise ValueError(f"Found unknown categories in column {col}")
                    
                    logger.warning(f"Unknown categories encountered in column '{col}'")
                    # Fallback to the first known class to prevent LabelEncoder from crashing
                    fallback_val = le.classes_[0]
                    series[is_unknown] = fallback_val
                    
                df[col] = le.transform(series)
        return df

    def fit_transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Fit to data, then transform it."""
        return self.fit(df, columns).transform(df)
