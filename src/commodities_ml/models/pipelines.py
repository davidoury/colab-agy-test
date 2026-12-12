"""Scikit-learn Pipeline and ColumnTransformer factory for commodities regression."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from commodities_ml.config import ModelConfig
from commodities_ml.models.transformers import QuantileWinsorizer


def _build_linear_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    cfg: ModelConfig,
) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "winsorizer",
                QuantileWinsorizer(
                    lower_quantile=cfg.winsor_lower_quantile,
                    upper_quantile=cfg.winsor_upper_quantile,
                ),
            ),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, list(numeric_cols)),
            ("cat", categorical_pipe, list(categorical_cols)),
        ],
        remainder="drop",
    )


def _build_tree_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            # HistGradientBoostingRegressor natively handles NaNs and is scale-invariant
            ("num", "passthrough", list(numeric_cols)),
            ("cat", categorical_pipe, list(categorical_cols)),
        ],
        remainder="drop",
    )


def build_model_pipelines(
    numeric_cols: list[str],
    categorical_cols: list[str],
    config: ModelConfig | None = None,
) -> dict[str, Pipeline]:
    """Build benchmark scikit-learn regression pipelines.

    Models:
      - dummy_zero: Zero-return baseline (DummyRegressor)
      - ridge: Imputed, winsorized, robustly scaled L2-regularized linear regression
      - hist_gbm: Regularized HistGradientBoostingRegressor with native NaN handling
    """
    cfg = config or ModelConfig()

    dummy_pipe = Pipeline(
        steps=[
            ("model", DummyRegressor(strategy="constant", constant=0.0)),
        ]
    )

    ridge_pipe = Pipeline(
        steps=[
            ("preprocessor", _build_linear_preprocessor(numeric_cols, categorical_cols, cfg)),
            ("model", Ridge(alpha=cfg.ridge.alpha)),
        ]
    )

    hgbm_pipe = Pipeline(
        steps=[
            ("preprocessor", _build_tree_preprocessor(numeric_cols, categorical_cols)),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=cfg.hist_gbm.max_iter,
                    learning_rate=cfg.hist_gbm.learning_rate,
                    max_depth=cfg.hist_gbm.max_depth,
                    min_samples_leaf=cfg.hist_gbm.min_samples_leaf,
                    l2_regularization=cfg.hist_gbm.l2_regularization,
                    early_stopping=False,
                    random_state=cfg.hist_gbm.random_state,
                ),
            ),
        ]
    )

    return {
        "dummy_zero": dummy_pipe,
        "ridge": ridge_pipe,
        "hist_gbm": hgbm_pipe,
    }
