"""End-to-end smoke tests for transformers, model pipelines, config checks, and runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from commodities_ml.cli import _format_summary_table, build_parser
from commodities_ml.config import (
    DataConfig,
    FeatureConfig,
    HistGBMConfig,
    ModelConfig,
    OutputConfig,
    PipelineConfig,
    RidgeConfig,
    TargetConfig,
    ValidationConfig,
)
from commodities_ml.models.transformers import QuantileWinsorizer
from commodities_ml.runner import run_pipeline


def test_quantile_winsorizer_clips_unseen_extremes() -> None:
    X_train = np.arange(100, dtype=float).reshape(50, 2)
    winsor = QuantileWinsorizer(lower_quantile=0.1, upper_quantile=0.9).fit(X_train)

    X_test = np.array([[-1000.0, 1000.0], [20.0, 21.0]])
    clipped = winsor.transform(X_test)
    assert np.allclose(clipped[0], [winsor.lower_bounds_[0], winsor.upper_bounds_[1]])
    assert np.allclose(clipped[1], [20.0, 21.0])


def test_config_rejects_purge_gap_smaller_than_horizon() -> None:
    with pytest.raises(ValueError, match="purge_gap_days"):
        PipelineConfig(
            data=DataConfig(),
            target=TargetConfig(horizon_days=5),
            validation=ValidationConfig(n_splits=3, purge_gap_days=2, test_dates=20),
        )


def _make_smoke_config(tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(
        data=DataConfig(),
        target=TargetConfig(horizon_days=5, max_calendar_gap_days=14),
        features=FeatureConfig(min_history_rows=65),
        validation=ValidationConfig(n_splits=3, purge_gap_days=5, test_dates=30),
        models=ModelConfig(
            ridge=RidgeConfig(alpha=10.0, alpha_grid=(1.0, 10.0), tune_alpha=True),
            hist_gbm=HistGBMConfig(max_iter=20, max_depth=3, min_samples_leaf=10, random_state=7),
        ),
        output=OutputConfig(
            reports_dir=str(tmp_path / "reports"),
            output_dir=str(tmp_path / "outputs"),
            save_models=True,
            save_predictions=True,
        ),
    )


def test_cli_evaluate_test_flag_defaults_false() -> None:
    parser = build_parser()
    assert parser.parse_args([]).evaluate_test is False
    assert parser.parse_args(["--evaluate-test"]).evaluate_test is True


def test_pipeline_defaults_to_cv_only_without_touching_test_artifacts(
    synthetic_panel: pd.DataFrame,
    tmp_path: Path,
) -> None:
    cfg = _make_smoke_config(tmp_path)

    result = run_pipeline(cfg, base_dir=tmp_path, panel_df=synthetic_panel)

    assert result.metadata["evaluate_test"] is False
    assert result.test_metrics is None
    assert result.test_predictions is None
    assert result.fitted_models == {}
    assert set(result.cv_metrics.keys()) == {"dummy_zero", "ridge", "hist_gbm"}

    reports_dir = tmp_path / "reports"
    out_dir = tmp_path / "outputs"
    assert (reports_dir / "metrics_summary.json").exists()
    assert (reports_dir / "cv_summary.csv").exists()
    assert (reports_dir / "cv_train_val_gap.csv").exists()
    assert not (reports_dir / "test_summary.csv").exists()
    assert not (out_dir / "test_predictions.parquet").exists()
    assert not (out_dir / "models").exists()

    summary_json = json.loads((reports_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    assert summary_json["metadata"]["evaluate_test"] is False
    assert summary_json["test_metrics"] is None

    table = _format_summary_table(result)
    assert "--evaluate-test" in table


def test_end_to_end_pipeline_smoke_on_synthetic_panel(
    synthetic_panel: pd.DataFrame,
    tmp_path: Path,
) -> None:
    cfg = _make_smoke_config(tmp_path)

    result = run_pipeline(cfg, base_dir=tmp_path, panel_df=synthetic_panel, evaluate_test=True)

    assert result.metadata["evaluate_test"] is True
    assert result.test_metrics is not None
    assert result.test_predictions is not None
    assert set(result.fitted_models.keys()) == {"dummy_zero", "ridge", "hist_gbm"}
    assert set(result.metadata["commodities"]) == {"henry_hub_ng", "wti_crude"}
    assert set(result.metadata["contract_ranks"]) == {"C1", "C2", "C3", "C4"}

    for model_name in ("dummy_zero", "ridge", "hist_gbm"):
        overall_test = result.test_metrics[model_name]["overall"]["all"]
        assert np.isfinite(overall_test["rmse"])
        assert np.isfinite(overall_test["mae"])
        assert set(result.test_metrics[model_name]["by_commodity"].keys()) == {
            "henry_hub_ng",
            "wti_crude",
        }
        assert set(result.test_metrics[model_name]["by_contract_rank"].keys()) == {
            "C1",
            "C2",
            "C3",
            "C4",
        }
        cv_model = result.cv_metrics[model_name]
        assert len(cv_model["folds"]) == 3
        for fold_rec in cv_model["folds"]:
            assert "train_metrics" in fold_rec
            assert "gap_metrics" in fold_rec
            assert np.isfinite(fold_rec["train_metrics"]["rmse"])
            assert np.isclose(
                fold_rec["gap_metrics"]["rmse"],
                fold_rec["train_metrics"]["rmse"] - fold_rec["rmse"],
            )
        gap_summary = cv_model["train_val_gap_summary"]
        assert set(gap_summary.keys()) == {"fold_mean", "pooled"}
        assert np.isfinite(gap_summary["fold_mean"]["gap"]["rmse"])
        assert np.isfinite(gap_summary["pooled"]["gap"]["rmse"])

    reports_dir = tmp_path / "reports"
    out_dir = tmp_path / "outputs"
    assert (reports_dir / "metrics_summary.json").exists()
    assert (reports_dir / "cv_summary.csv").exists()
    assert (reports_dir / "cv_train_val_gap.csv").exists()
    assert (reports_dir / "test_summary.csv").exists()
    gap_csv = pd.read_csv(reports_dir / "cv_train_val_gap.csv")
    assert set(gap_csv["split"].unique()) == {"train", "val", "gap"}
    assert {"fold_1", "fold_2", "fold_3", "fold_mean", "pooled"}.issubset(set(gap_csv["scope"].unique()))
    assert (out_dir / "test_predictions.parquet").exists()
    assert (out_dir / "models" / "ridge.joblib").exists()
    assert (out_dir / "models" / "hist_gbm.joblib").exists()
    table = _format_summary_table(result)
    assert "Untouched Out-of-Time Test Holdout (Overall)" in table
