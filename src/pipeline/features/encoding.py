import logging
from typing import Dict, List, Optional

import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

logger = logging.getLogger(__name__)


class CategoricalEncoder:
    """
    Refactored CategoricalEncoder to maintain state across training and inference,
    and to handle unseen categories gracefully.
    """
    
    def __init__(self, handle_unknown: str = 'ignore'):
        self.handle_unknown = handle_unknown
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.one_hot_encoder: Optional[OneHotEncoder] = None
        self.encoded_columns: List[str] = []
        
    def fit_transform_label(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Fit label encoders and transform specified columns."""
        logger.info(f"Applying label encoding to {len(columns)} columns.")
        result = df.copy()
        
        for col in columns:
            if col not in result.columns:
                logger.warning(f"Column '{col}' not found in DataFrame. Skipping.")
                continue
            
            le = LabelEncoder()
            result[col] = le.fit_transform(result[col].astype(str))
            self.label_encoders[col] = le
            
        return result

    def transform_label(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Transform specified columns using fitted label encoders."""
        logger.info(f"Transforming {len(columns)} columns using fitted label encoders.")
        result = df.copy()
        
        for col in columns:
            if col not in self.label_encoders:
                logger.warning(f"No fitted label encoder found for column '{col}'. Skipping.")
                continue
            if col not in result.columns:
                continue
                
            le = self.label_encoders[col]
            try:
                result[col] = le.transform(result[col].astype(str))
            except ValueError as e:
                logger.warning(f"Unseen labels encountered in column '{col}': {e}. Replacing with -1.")
                # Fallback for completely unseen values in label encoding
                result[col] = -1
                
        return result
        
    def fit_transform_onehot(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Fit one-hot encoder and transform specified columns."""
        logger.info(f"Applying one-hot encoding to {len(columns)} columns.")
        result = df.copy()
        
        self.one_hot_encoder = OneHotEncoder(
            handle_unknown=self.handle_unknown, 
            sparse_output=False
        )
        
        encoded_data = self.one_hot_encoder.fit_transform(result[columns].astype(str))
        feature_names = self.one_hot_encoder.get_feature_names_out(columns)
        self.encoded_columns = list(feature_names)
        
        encoded_df = pd.DataFrame(encoded_data, columns=feature_names, index=result.index)
        result = pd.concat([result.drop(columns=columns), encoded_df], axis=1)
        
        return result

    def transform_onehot(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Transform columns using fitted one-hot encoder."""
        logger.info("Transforming using fitted one-hot encoder.")
        if not self.one_hot_encoder:
            logger.error("OneHotEncoder has not been fitted yet.")
            return df
            
        result = df.copy()
        encoded_data = self.one_hot_encoder.transform(result[columns].astype(str))
        encoded_df = pd.DataFrame(encoded_data, columns=self.encoded_columns, index=result.index)
        
        result = pd.concat([result.drop(columns=columns), encoded_df], axis=1)
        return result
