# Feature Engineering

The `python-ml data pipeline` provides a comprehensive suite of feature engineering modules located in `src/pipeline/features/`. These modules are designed to preprocess and transform raw data into a format suitable for machine learning models.

## Available Modules

### Imputation (`imputation.py`)
Handles missing values in the dataset.
- **Numerical Imputation:** Mean, median, or constant value strategies.
- **Categorical Imputation:** Most frequent or constant value strategies.

### Scaling (`scaling.py`)
Standardizes or normalizes numerical features.
- **StandardScaler:** Removes the mean and scales to unit variance.
- **MinMaxScaler:** Scales features to a given range, typically [0, 1].

### Encoding (`encoding.py`)
Transforms categorical features into numerical formats.
- **One-Hot Encoding:** Creates binary columns for each category.
- **Label Encoding:** Assigns a unique integer to each category.

### Selection (`selection.py`)
Reduces dimensionality by selecting the most relevant features.
- Variance thresholding.
- Correlation-based filtering.
- Statistical tests (e.g., ANOVA, Chi-Square).

### Split (`split.py`)
Divides the dataset into training, validation, and testing sets.
- Random splitting.
- Stratified splitting for imbalanced datasets.
- Time-series splitting.

## Usage Example

```python
from pipeline.features.imputation import Imputer
from pipeline.features.scaling import Scaler

# Initialize components
imputer = Imputer(strategy='mean')
scaler = Scaler(method='standard')

# Apply transformations
df_imputed = imputer.fit_transform(df)
df_scaled = scaler.fit_transform(df_imputed)
```
