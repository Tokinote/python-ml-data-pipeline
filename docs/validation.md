# Data Validation

The validation module ensures data integrity and schema compliance throughout the pipeline.

## Overview
Data validation is a critical step in the ML pipeline. It prevents corrupted, malformed, or unexpected data from progressing downstream, which could otherwise lead to model degradation or runtime failures.

## Features
- **Schema Validation**: Define and enforce schemas for input data, features, and model outputs.
- **Custom Rules**: Implement custom validation logic such as range checks, bounds, and null value thresholds.
- **Type Checking**: Strict type checking for all pipeline inputs.

## Usage

```python
from pipeline.validation.validator import DataValidator
from pipeline.models.schemas import InputSchema
from pipeline.validation.exceptions import ValidationException

validator = DataValidator(schema=InputSchema)

try:
    validated_data = validator.validate(raw_data)
except ValidationException as e:
    # Handle validation errors
    print(f"Validation failed: {e}")
```

## Error Handling
Validation errors are raised as `ValidationException` instances. These exceptions contain detailed information about the validation failures (e.g., specific columns or rows that failed), making it easier to debug and trace data issues.