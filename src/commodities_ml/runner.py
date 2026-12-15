"""End-to-end orchestration for the EIA commodities panel ML pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from commodities_ml.config import PipelineConfig
from commodities_ml.data.eia import EIADataLoader
from commodities_ml.evaluation.metrics import compute_regression_metrics, evaluate_predictions_by_slice
from commodities_ml.features.panel import build_panel_features
from commodities_ml.features.targets import add_forward_log_return_target
from commodities_ml.models.pipelines import build_model_pipelines
from commodities_ml.validation.splits import PurgedPanelTimeSeriesSplit, temporal_train_test_split

logger = logging.getLogger(__name__)


@dataclass
class PipelineRunResult:
    """Container for dataset metadata, CV results, optional out-of-time test metrics, and fitted models."""

    metadata: dict[str, Any]
    cv_metrics: dict[str, dict[str, Any]]
    test_metrics: dict[str, dict[str, Any]] | None
    fitted_models: dict[str, Pipeline]
    test_predictions: pd.DataFrame | None


def _select_ridge_alpha(
    base_pipe: Pipeline,
    X: pd.DataFrame,  # noqa: N803
    y: pd.Series,
    dates: pd.Series,
    alpha_grid: tuple[float, ...],
    purge_gap: int,
    n_splits: int = 3,
) -> float:
    """Select Ridge L2 alpha using strictly temporal purged CV."""
    unique_dates = len(pd.to_datetime(dates).unique())
    effective_splits = min(n_splits, max(2, (unique_dates - purge_gap) // 20))
    if unique_dates < (effective_splits + 1) * 5 + purge_gap:
        return float(alpha_grid[0])

    splitter = PurgedPanelTimeSeriesSplit(n_splits=effective_splits, purge_gap=purge_gap)
    best_alpha = float(alpha_grid[0])
    best_rmse = float("inf")

    for alpha in alpha_grid:
        fold_rmses: list[float] = []
        for tr_idx, va_idx in splitter.split(X, y, groups=dates):
            pipe = clone(base_pipe)
            pipe.set_params(model__alpha=float(alpha))
            pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            preds = pipe.predict(X.iloc[va_idx])
            metrics = compute_regression_metrics(y.iloc[va_idx], preds)
            fold_rmses.append(metrics["rmse"])
        mean_rmse = float(np.mean(fold_rmses))
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_alpha = float(alpha)

    return best_alpha


CORE_METRIC_KEYS: tuple[str, ...] = (
    "rmse",
    "mae",
    "r2",
    "directional_accuracy",
    "spearman_ic",
    "diagnostic_gross_sharpe",
)


def _compute_metric_gap(
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
) -> dict[str, float]:
    """Compute Train - Validation generalization gap for each core metric."""
    gap: dict[str, float] = {}
    for key in CORE_METRIC_KEYS:
        tr_val = train_metrics.get(key, float("nan"))
        va_val = val_metrics.get(key, float("nan"))
        if np.isfinite(tr_val) and np.isfinite(va_val):
            gap[key] = float(tr_val - va_val)
        else:
            gap[key] = float("nan")
    return gap


def _mean_metrics(metric_dicts: list[dict[str, float]], include_n: bool = False) -> dict[str, float]:
    """Compute unweighted fold-mean across a list of metric dictionaries."""
    keys = (("n_samples",) if include_n else ()) + CORE_METRIC_KEYS
    averaged: dict[str, float] = {}
    for key in keys:
        vals = [d.get(key, float("nan")) for d in metric_dicts]
        averaged[key] = float(np.mean(vals)) if all(np.isfinite(v) for v in vals) else float("nan")
    return averaged


def _serialize_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Convert NaN floats to None for standards-compliant JSON output."""
    def _clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj

    return _clean(summary)


def run_pipeline(
    config: PipelineConfig,
    base_dir: str | Path | None = None,
    panel_df: pd.DataFrame | None = None,
    evaluate_test: bool = False,
) -> PipelineRunResult:
    """Execute ingestion, feature engineering, purged CV, optional test evaluation, and artifact saving."""
    root_dir = Path(base_dir) if base_dir is not None else Path.cwd()
    reports_dir = (
        Path(config.output.reports_dir)
        if Path(config.output.reports_dir).is_absolute()
        else root_dir / config.output.reports_dir
    )
    output_dir = (
        Path(config.output.output_dir)
        if Path(config.output.output_dir).is_absolute()
        else root_dir / config.output.output_dir
    )

    if panel_df is None:
        loader = EIADataLoader(config.data, base_dir=root_dir)
        raw_panel = loader.load_panel()
    else:
        raw_panel = panel_df.copy()

    # Compute targets before trimming warm-up rows so forward alignment uses the full raw history
    panel_with_target = add_forward_log_return_target(raw_panel, config.target)
    featured, numeric_cols, categorical_cols = build_panel_features(panel_with_target, config.features)

    target_col = config.target.column_name
    dataset = featured.dropna(subset=[target_col]).reset_index(drop=True)
    if dataset.empty:
        raise ValueError("Modeling dataset is empty after feature/target construction.")

    feature_cols = numeric_cols + categorical_cols

    dev_df, test_df = temporal_train_test_split(
        dataset,
        test_dates=config.validation.test_dates,
        purge_gap=config.validation.purge_gap_days,
    )

    metadata: dict[str, Any] = {
        "n_raw_rows": int(len(raw_panel)),
        "n_model_rows": int(len(dataset)),
        "n_dev_rows": int(len(dev_df)),
        "n_test_rows": int(len(test_df)),
        "commodities": sorted(dataset["commodity"].unique().tolist()),
        "contract_ranks": sorted(dataset["contract_rank"].unique().tolist()),
        "dev_date_range": [
            str(dev_df["date"].min().date()),
            str(dev_df["date"].max().date()),
        ],
        "test_date_range": [
            str(test_df["date"].min().date()),
            str(test_df["date"].max().date()),
        ],
        "target_column": target_col,
        "horizon_days": config.target.horizon_days,
        "purge_gap_days": config.validation.purge_gap_days,
        "evaluate_test": bool(evaluate_test),
        "n_numeric_features": len(numeric_cols),
        "n_categorical_features": len(categorical_cols),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
    }
    logger.info(
        "Prepared panel dataset: dev=%d rows (%s..%s), test=%d rows (%s..%s), features=%d",
        len(dev_df),
        metadata["dev_date_range"][0],
        metadata["dev_date_range"][1],
        len(test_df),
        metadata["test_date_range"][0],
        metadata["test_date_range"][1],
        len(feature_cols),
    )

    base_pipelines = build_model_pipelines(numeric_cols, categorical_cols, config.models)
    cv = PurgedPanelTimeSeriesSplit(
        n_splits=config.validation.n_splits,
        purge_gap=config.validation.purge_gap_days,
    )

    X_dev = dev_df[feature_cols]
    y_dev = dev_df[target_col]
    dates_dev = dev_df["date"]

    X_test = test_df[feature_cols] if evaluate_test else None

    cv_metrics: dict[str, dict[str, Any]] = {}
    test_metrics: dict[str, dict[str, Any]] | None = {} if evaluate_test else None
    fitted_models: dict[str, Pipeline] = {}
    test_predictions: pd.DataFrame | None = (
        test_df[["date", "commodity", "contract_rank", "price", target_col]].copy()
        if evaluate_test
        else None
    )

    if not evaluate_test:
        logger.info(
            "Running in CV-only mode; skipping final refit and test holdout evaluation "
            "(pass --evaluate-test to evaluate on test_df)."
        )

    for model_name, base_pipe in base_pipelines.items():
        logger.info("Running purged walk-forward CV for model '%s'...", model_name)
        fold_records: list[dict[str, Any]] = []
        fold_train_metrics: list[dict[str, float]] = []
        fold_val_metrics: list[dict[str, float]] = []
        fold_gap_metrics: list[dict[str, float]] = []
        train_y_parts: list[np.ndarray] = []
        train_pred_parts: list[np.ndarray] = []
        oof_frames: list[pd.DataFrame] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X_dev, y_dev, groups=dates_dev), start=1):
            pipe = clone(base_pipe)
            chosen_alpha: float | None = None
            if (
                model_name == "ridge"
                and config.models.ridge.tune_alpha
                and len(config.models.ridge.alpha_grid) > 1
            ):
                chosen_alpha = _select_ridge_alpha(
                    base_pipe=base_pipe,
                    X=X_dev.iloc[tr_idx],
                    y=y_dev.iloc[tr_idx],
                    dates=dates_dev.iloc[tr_idx],
                    alpha_grid=config.models.ridge.alpha_grid,
                    purge_gap=config.validation.purge_gap_days,
                    n_splits=3,
                )
                pipe.set_params(model__alpha=chosen_alpha)

            pipe.fit(X_dev.iloc[tr_idx], y_dev.iloc[tr_idx])
            tr_preds = pipe.predict(X_dev.iloc[tr_idx])
            va_preds = pipe.predict(X_dev.iloc[va_idx])

            train_m = compute_regression_metrics(
                y_dev.iloc[tr_idx],
                tr_preds,
                horizon_days=config.target.horizon_days,
            )
            fold_m = compute_regression_metrics(
                y_dev.iloc[va_idx],
                va_preds,
                horizon_days=config.target.horizon_days,
            )
            gap_m = _compute_metric_gap(train_m, fold_m)

            fold_train_metrics.append(train_m)
            fold_val_metrics.append(fold_m)
            fold_gap_metrics.append(gap_m)
            train_y_parts.append(y_dev.iloc[tr_idx].to_numpy())
            train_pred_parts.append(np.asarray(tr_preds, dtype=float))

            record: dict[str, Any] = {
                "fold": fold_idx,
                "train_start_date": str(dates_dev.iloc[tr_idx].min().date()),
                "train_end_date": str(dates_dev.iloc[tr_idx].max().date()),
                "val_start_date": str(dates_dev.iloc[va_idx].min().date()),
                "val_end_date": str(dates_dev.iloc[va_idx].max().date()),
                **fold_m,
                "train_metrics": train_m,
                "gap_metrics": gap_m,
            }
            if chosen_alpha is not None:
                record["selected_alpha"] = chosen_alpha
            fold_records.append(record)

            oof_part = dev_df.iloc[va_idx][["date", "commodity", "contract_rank", target_col]].copy()
            oof_part["pred"] = va_preds
            oof_frames.append(oof_part)

        oof_df = pd.concat(oof_frames, ignore_index=True)
        cv_sliced = evaluate_predictions_by_slice(
            oof_df,
            y_col=target_col,
            pred_col="pred",
            horizon_days=config.target.horizon_days,
        )
        pooled_train_m = compute_regression_metrics(
            np.concatenate(train_y_parts),
            np.concatenate(train_pred_parts),
            horizon_days=config.target.horizon_days,
        )
        pooled_val_m = cv_sliced["overall"]["all"]
        train_val_gap_summary = {
            "fold_mean": {
                "train": _mean_metrics(fold_train_metrics, include_n=True),
                "val": _mean_metrics(fold_val_metrics, include_n=True),
                "gap": _mean_metrics(fold_gap_metrics, include_n=False),
            },
            "pooled": {
                "train": pooled_train_m,
                "val": pooled_val_m,
                "gap": _compute_metric_gap(pooled_train_m, pooled_val_m),
            },
        }
        cv_metrics[model_name] = {
            "folds": fold_records,
            "oof_metrics": cv_sliced,
            "train_val_gap_summary": train_val_gap_summary,
        }

        if evaluate_test:
            assert X_test is not None and test_metrics is not None and test_predictions is not None
            # Refit on full development set and evaluate once on untouched out-of-time test holdout
            final_pipe = clone(base_pipe)
            final_alpha: float | None = None
            if (
                model_name == "ridge"
                and config.models.ridge.tune_alpha
                and len(config.models.ridge.alpha_grid) > 1
            ):
                final_alpha = _select_ridge_alpha(
                    base_pipe=base_pipe,
                    X=X_dev,
                    y=y_dev,
                    dates=dates_dev,
                    alpha_grid=config.models.ridge.alpha_grid,
                    purge_gap=config.validation.purge_gap_days,
                    n_splits=config.validation.n_splits,
                )
                final_pipe.set_params(model__alpha=final_alpha)

            final_pipe.fit(X_dev, y_dev)
            preds_test = final_pipe.predict(X_test)
            pred_col = f"pred_{model_name}"
            test_predictions[pred_col] = preds_test

            test_sliced = evaluate_predictions_by_slice(
                test_predictions,
                y_col=target_col,
                pred_col=pred_col,
                horizon_days=config.target.horizon_days,
            )
            if final_alpha is not None:
                test_sliced["selected_alpha"] = final_alpha  # type: ignore[assignment]
            test_metrics[model_name] = test_sliced
            fitted_models[model_name] = final_pipe

    # Persist lightweight summary reports (git-trackable)
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = _serialize_summary(
        {
            "metadata": metadata,
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
        }
    )
    (reports_dir / "metrics_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )

    cv_rows = []
    test_rows = []
    gap_rows = []
    for model_name in base_pipelines:
        cv_overall = cv_metrics[model_name]["oof_metrics"]["overall"]["all"]
        cv_rows.append({"model": model_name, **cv_overall})
        if evaluate_test and test_metrics is not None:
            test_overall = test_metrics[model_name]["overall"]["all"]
            test_rows.append({"model": model_name, **test_overall})

        for fold_rec in cv_metrics[model_name]["folds"]:
            scope = f"fold_{fold_rec['fold']}"
            val_part = {"n_samples": fold_rec["n_samples"], **{k: fold_rec[k] for k in CORE_METRIC_KEYS}}
            gap_rows.append({"model": model_name, "scope": scope, "split": "train", **fold_rec["train_metrics"]})
            gap_rows.append({"model": model_name, "scope": scope, "split": "val", **val_part})
            gap_rows.append(
                {
                    "model": model_name,
                    "scope": scope,
                    "split": "gap",
                    "n_samples": float("nan"),
                    **fold_rec["gap_metrics"],
                }
            )

        gap_summary = cv_metrics[model_name]["train_val_gap_summary"]
        for scope in ("fold_mean", "pooled"):
            for split_name in ("train", "val", "gap"):
                metrics_part = gap_summary[scope][split_name]
                gap_rows.append(
                    {
                        "model": model_name,
                        "scope": scope,
                        "split": split_name,
                        "n_samples": metrics_part.get("n_samples", float("nan")),
                        **{k: metrics_part[k] for k in CORE_METRIC_KEYS},
                    }
                )

    pd.DataFrame(cv_rows).to_csv(reports_dir / "cv_summary.csv", index=False)
    if evaluate_test:
        pd.DataFrame(test_rows).to_csv(reports_dir / "test_summary.csv", index=False)
    pd.DataFrame(gap_rows).to_csv(reports_dir / "cv_train_val_gap.csv", index=False)

    # Persist binary predictions and serialized models (gitignored) only when final refit/test ran
    if evaluate_test and (config.output.save_predictions or config.output.save_models):
        output_dir.mkdir(parents=True, exist_ok=True)

    if evaluate_test and config.output.save_predictions and test_predictions is not None:
        test_predictions.to_parquet(output_dir / "test_predictions.parquet", index=False)

    if evaluate_test and config.output.save_models:
        models_dir = output_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        for model_name, pipe in fitted_models.items():
            joblib.dump(pipe, models_dir / f"{model_name}.joblib")

    return PipelineRunResult(
        metadata=metadata,
        cv_metrics=cv_metrics,
        test_metrics=test_metrics,
        fitted_models=fitted_models,
        test_predictions=test_predictions,
    )
