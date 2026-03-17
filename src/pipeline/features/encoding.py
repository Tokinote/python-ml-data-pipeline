import pandas as pd
from typing import Union, List, Optional
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, OrdinalEncoder

class CategoricalEncoder:
    """Encodes categorical features using various strategies."""
    
    def __init__(self, method: str = 'onehot', handle_unknown: str = 'ignore'):
        self.method = method
        self.handle_unknown = handle_unknown
        self.encoder = self._get_encoder()
        self.categorical_columns = None

    def _get_encoder(self):
        if self.method == 'onehot':
            return OneHotEncoder(sparse_output=False, handle_unknown=self.handle_unknown)
        elif self.method == 'ordinal':
            kwargs = {}
            if self.handle_unknown == 'use_encoded_value':
                kwargs['handle_unknown'] = 'use_encoded_value'
                kwargs['unknown_value'] = -1
            return OrdinalEncoder(**kwargs)
        elif self.method == 'label':
            return LabelEncoder()
        else:
            raise ValueError(f"Unknown encoding method: {self.method}")

    def fit(self, X: pd.DataFrame, columns: Optional[List[str]] = None):
        self.categorical_columns = columns if columns else X.select_dtypes(include=['object', 'category']).columns.tolist()
        if not self.categorical_columns:
            return self

        if self.method == 'label':
            if len(self.categorical_columns) > 1:
                raise ValueError("LabelEncoder only supports single column. Use OrdinalEncoder instead.")
            self.encoder.fit(X[self.categorical_columns[0]])
        else:
            self.encoder.fit(X[self.categorical_columns])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.categorical_columns:
            return X.copy()

        X_encoded = X.copy()
        
        if self.method == 'label':
            X_encoded[self.categorical_columns[0]] = self.encoder.transform(X[self.categorical_columns[0]])
            return X_encoded

        encoded_data = self.encoder.transform(X[self.categorical_columns])
        
        if self.method == 'onehot':
            feature_names = self.encoder.get_feature_names_out(self.categorical_columns)
            encoded_df = pd.DataFrame(encoded_data, columns=feature_names, index=X.index)
            X_encoded = pd.concat([X_encoded.drop(columns=self.categorical_columns), encoded_df], axis=1)
        elif self.method == 'ordinal':
            X_encoded[self.categorical_columns] = encoded_data

        return X_encoded

    def fit_transform(self, X: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        return self.fit(X, columns).transform(X)
