"""Typed configuration schema and YAML loader for the commodities ML pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CommoditySourceConfig:
    """Configuration for a single EIA commodity futures workbook."""

    url: str
    sheet_name: str
    filename: str
    contracts: dict[str, str]


@dataclass(frozen=True)
class DataConfig:
    """Data ingestion and caching configuration."""

    cache_dir: str = "data/raw"
    start_date: str | None = "1995-01-01"
    end_date: str | None = None
    timeout_seconds: int = 30
    force_refresh: bool = False
    commodities: dict[str, CommoditySourceConfig] = field(default_factory=dict)


@dataclass(frozen=True)
class TargetConfig:
    """Forward return target definition."""

    horizon_days: int = 5
    max_calendar_gap_days: int = 14
    column_name: str = "target_fwd_log_return_5d"


@dataclass(frozen=True)
class FeatureConfig:
    """Causal feature engineering parameters."""

    return_lags: tuple[int, ...] = (1, 2, 5, 10, 21, 63)
    volatility_windows: tuple[int, ...] = (5, 21, 63)
    ma_windows: tuple[int, ...] = (20, 60)
    cross_corr_windows: tuple[int, ...] = (21, 63)
    zscore_window: int = 63
    drawdown_window: int = 63
    min_history_rows: int = 65


@dataclass(frozen=True)
class ValidationConfig:
    """Temporal validation and purge gap parameters."""

    n_splits: int = 5
    purge_gap_days: int = 5
    test_dates: int = 504


@dataclass(frozen=True)
class RidgeConfig:
    """Hyperparameters for L2-regularized linear regression."""

    alpha: float = 100.0
    alpha_grid: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0)
    tune_alpha: bool = True


@dataclass(frozen=True)
class HistGBMConfig:
    """Hyperparameters for HistGradientBoostingRegressor."""

    max_iter: int = 200
    learning_rate: float = 0.03
    max_depth: int = 4
    min_samples_leaf: int = 50
    l2_regularization: float = 5.0
    random_state: int = 42


@dataclass(frozen=True)
class ModelConfig:
    """Preprocessing and estimator settings."""

    winsor_lower_quantile: float = 0.005
    winsor_upper_quantile: float = 0.995
    ridge: RidgeConfig = field(default_factory=RidgeConfig)
    hist_gbm: HistGBMConfig = field(default_factory=HistGBMConfig)


@dataclass(frozen=True)
class OutputConfig:
    """Output directory and artifact persistence settings."""

    reports_dir: str = "reports"
    output_dir: str = "outputs"
    save_models: bool = True
    save_predictions: bool = True


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration for the end-to-end pipeline."""

    data: DataConfig
    target: TargetConfig = field(default_factory=TargetConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def __post_init__(self) -> None:
        if self.target.horizon_days < 1:
            raise ValueError("target.horizon_days must be >= 1")
        if self.validation.purge_gap_days < self.target.horizon_days:
            raise ValueError(
                f"validation.purge_gap_days ({self.validation.purge_gap_days}) must be >= "
                f"target.horizon_days ({self.target.horizon_days}) to prevent target leakage."
            )
        if not (0.0 <= self.models.winsor_lower_quantile < self.models.winsor_upper_quantile <= 1.0):
            raise ValueError("Invalid winsorization quantiles.")


def _parse_commodities(raw: dict[str, Any]) -> dict[str, CommoditySourceConfig]:
    return {
        name: CommoditySourceConfig(
            url=cfg["url"],
            sheet_name=cfg["sheet_name"],
            filename=cfg["filename"],
            contracts=dict(cfg["contracts"]),
        )
        for name, cfg in raw.items()
    }


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a PipelineConfig from a YAML file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    data_raw = raw.get("data", {})
    data_cfg = DataConfig(
        cache_dir=data_raw.get("cache_dir", "data/raw"),
        start_date=data_raw.get("start_date"),
        end_date=data_raw.get("end_date"),
        timeout_seconds=int(data_raw.get("timeout_seconds", 30)),
        force_refresh=bool(data_raw.get("force_refresh", False)),
        commodities=_parse_commodities(data_raw.get("commodities", {})),
    )

    target_raw = raw.get("target", {})
    target_cfg = TargetConfig(
        horizon_days=int(target_raw.get("horizon_days", 5)),
        max_calendar_gap_days=int(target_raw.get("max_calendar_gap_days", 14)),
        column_name=str(target_raw.get("column_name", "target_fwd_log_return_5d")),
    )

    feat_raw = raw.get("features", {})
    feat_cfg = FeatureConfig(
        return_lags=tuple(int(x) for x in feat_raw.get("return_lags", [1, 2, 5, 10, 21, 63])),
        volatility_windows=tuple(int(x) for x in feat_raw.get("volatility_windows", [5, 21, 63])),
        ma_windows=tuple(int(x) for x in feat_raw.get("ma_windows", [20, 60])),
        cross_corr_windows=tuple(int(x) for x in feat_raw.get("cross_corr_windows", [21, 63])),
        zscore_window=int(feat_raw.get("zscore_window", 63)),
        drawdown_window=int(feat_raw.get("drawdown_window", 63)),
        min_history_rows=int(feat_raw.get("min_history_rows", 65)),
    )

    val_raw = raw.get("validation", {})
    val_cfg = ValidationConfig(
        n_splits=int(val_raw.get("n_splits", 5)),
        purge_gap_days=int(val_raw.get("purge_gap_days", 5)),
        test_dates=int(val_raw.get("test_dates", 504)),
    )

    models_raw = raw.get("models", {})
    ridge_raw = models_raw.get("ridge", {})
    hgbm_raw = models_raw.get("hist_gbm", {})
    models_cfg = ModelConfig(
        winsor_lower_quantile=float(models_raw.get("winsor_lower_quantile", 0.005)),
        winsor_upper_quantile=float(models_raw.get("winsor_upper_quantile", 0.995)),
        ridge=RidgeConfig(
            alpha=float(ridge_raw.get("alpha", 100.0)),
            alpha_grid=tuple(float(a) for a in ridge_raw.get("alpha_grid", [1.0, 10.0, 100.0, 1000.0])),
            tune_alpha=bool(ridge_raw.get("tune_alpha", True)),
        ),
        hist_gbm=HistGBMConfig(
            max_iter=int(hgbm_raw.get("max_iter", 200)),
            learning_rate=float(hgbm_raw.get("learning_rate", 0.03)),
            max_depth=int(hgbm_raw.get("max_depth", 4)),
            min_samples_leaf=int(hgbm_raw.get("min_samples_leaf", 50)),
            l2_regularization=float(hgbm_raw.get("l2_regularization", 5.0)),
            random_state=int(hgbm_raw.get("random_state", 42)),
        ),
    )

    out_raw = raw.get("output", {})
    out_cfg = OutputConfig(
        reports_dir=str(out_raw.get("reports_dir", "reports")),
        output_dir=str(out_raw.get("output_dir", "outputs")),
        save_models=bool(out_raw.get("save_models", True)),
        save_predictions=bool(out_raw.get("save_predictions", True)),
    )

    return PipelineConfig(
        data=data_cfg,
        target=target_cfg,
        features=feat_cfg,
        validation=val_cfg,
        models=models_cfg,
        output=out_cfg,
    )
