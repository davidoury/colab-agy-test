"""Custom leak-free scikit-learn transformers for heavy-tailed financial features."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class QuantileWinsorizer(TransformerMixin, BaseEstimator):
    """Clip numeric features to empirical quantiles learned strictly on training data."""

    def __init__(
        self,
        lower_quantile: float = 0.005,
        upper_quantile: float = 0.995,
    ) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):  # noqa: N803
        if not (0.0 <= self.lower_quantile < self.upper_quantile <= 1.0):
            raise ValueError(
                f"Expected 0 <= lower_quantile < upper_quantile <= 1, got "
                f"({self.lower_quantile}, {self.upper_quantile})."
            )
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}.")

        self.n_features_in_ = arr.shape[1]
        self.lower_bounds_ = np.nanquantile(arr, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_quantile, axis=0)
        return self

    def transform(self, X):  # noqa: N803
        check_is_fitted(self, ["lower_bounds_", "upper_bounds_", "n_features_in_"])
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2D array with {self.n_features_in_} features, got shape {arr.shape}."
            )
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)
