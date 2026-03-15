import logging
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp, chisquare

logger = logging.getLogger(__name__)

class DriftDetector:
    """Detects statistical drift between reference and current datasets."""

    def __init__(self, p_value_threshold: float = 0.05):
        """
        Initialize the drift detector.
        
        Args:
            p_value_threshold: Threshold below which drift is considered significant.
        """
        self.p_value_threshold = p_value_threshold

    def detect_numerical_drift(self, reference: pd.Series, current: pd.Series) -> Dict[str, Any]:
        """Detect drift in numerical features using Kolmogorov-Smirnov test."""
        ref_clean = reference.dropna()
        cur_clean = current.dropna()

        if len(ref_clean) == 0 or len(cur_clean) == 0:
            return {"drift_detected": False, "p_value": None, "error": "Insufficient data"}

        stat, p_value = ks_2samp(ref_clean, cur_clean)
        is_drifted = bool(p_value < self.p_value_threshold)

        return {
            "drift_detected": is_drifted,
            "p_value": float(p_value),
            "statistic": float(stat),
            "test_used": "Kolmogorov-Smirnov"
        }

    def detect_categorical_drift(self, reference: pd.Series, current: pd.Series) -> Dict[str, Any]:
        """Detect drift in categorical features using Chi-Square test."""
        ref_counts = reference.value_counts(normalize=True)
        cur_counts = current.value_counts(normalize=True)

        # Align indices to ensure same categories are compared
        all_cats = list(set(ref_counts.index).union(set(cur_counts.index)))
        ref_freqs = np.array([ref_counts.get(c, 0.0) for c in all_cats])
        cur_freqs = np.array([cur_counts.get(c, 0.0) for c in all_cats])

        # Add small epsilon to avoid division by zero and zero frequencies
        ref_freqs = ref_freqs + 1e-8
        cur_freqs = cur_freqs + 1e-8

        # Normalize again after adding epsilon
        ref_freqs /= ref_freqs.sum()
        cur_freqs /= cur_freqs.sum()

        # Scale by length of current dataset for expected frequencies
        n_obs = len(current.dropna())
        if n_obs == 0:
             return {"drift_detected": False, "p_value": None, "error": "Insufficient data"}
             
        f_obs = cur_freqs * n_obs
        f_exp = ref_freqs * n_obs

        stat, p_value = chisquare(f_obs=f_obs, f_exp=f_exp)
        is_drifted = bool(p_value < self.p_value_threshold)

        return {
            "drift_detected": is_drifted,
            "p_value": float(p_value),
            "statistic": float(stat),
            "test_used": "Chi-Square"
        }

    def check_drift(self, reference_df: pd.DataFrame, current_df: pd.DataFrame,
                    numerical_cols: List[str] = None, 
                    categorical_cols: List[str] = None) -> Dict[str, Any]:
        """
        Run drift detection on multiple columns in a DataFrame.
        
        Args:
            reference_df: Baseline/training dataset.
            current_df: New/inference dataset to evaluate.
            numerical_cols: List of numerical columns to check.
            categorical_cols: List of categorical columns to check.
            
        Returns:
            Dict summarizing the drift detection results per feature.
        """
        numerical_cols = numerical_cols or []
        categorical_cols = categorical_cols or []
        
        results = {}
        has_drift = False

        for col in numerical_cols:
            if col in reference_df and col in current_df:
                res = self.detect_numerical_drift(reference_df[col], current_df[col])
                results[col] = res
                if res.get("drift_detected", False):
                    has_drift = True
                    logger.warning(f"Numerical drift detected in column: {col}")

        for col in categorical_cols:
            if col in reference_df and col in current_df:
                res = self.detect_categorical_drift(reference_df[col], current_df[col])
                results[col] = res
                if res.get("drift_detected", False):
                    has_drift = True
                    logger.warning(f"Categorical drift detected in column: {col}")

        return {
            "dataset_drift": has_drift,
            "features": results
        }
