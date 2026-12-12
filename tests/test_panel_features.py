"""Unit tests for strict feature causality and within-group target integrity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from commodities_ml.config import FeatureConfig, TargetConfig
from commodities_ml.features.panel import build_panel_features
from commodities_ml.features.targets import add_forward_log_return_target


def test_features_are_strictly_causal(synthetic_panel: pd.DataFrame) -> None:
    """Perturbing all prices strictly after cutoff t0 must not change any feature at <= t0."""
    cfg = FeatureConfig(min_history_rows=65)
    orig_feat, num_cols, _ = build_panel_features(synthetic_panel, cfg)

    unique_dates = np.sort(synthetic_panel["date"].unique())
    cutoff = pd.Timestamp(unique_dates[180])

    perturbed = synthetic_panel.copy()
    future_mask = perturbed["date"] > cutoff
    perturbed.loc[future_mask, "price"] = perturbed.loc[future_mask, "price"] * 3.7 + 12.5

    pert_feat, _, _ = build_panel_features(perturbed, cfg)

    orig_slice = orig_feat.loc[orig_feat["date"] <= cutoff, ["date", "commodity", "contract_rank"] + num_cols].reset_index(drop=True)
    pert_slice = pert_feat.loc[pert_feat["date"] <= cutoff, ["date", "commodity", "contract_rank"] + num_cols].reset_index(drop=True)

    pd.testing.assert_frame_equal(orig_slice, pert_slice, check_exact=False, rtol=1e-12, atol=1e-12)


def test_target_never_crosses_commodity_or_contract_boundaries(synthetic_panel: pd.DataFrame) -> None:
    """Forward 5-day log return must be NaN on the final 5 rows of every (commodity, contract_rank)."""
    tcfg = TargetConfig(horizon_days=5, max_calendar_gap_days=14)
    out = add_forward_log_return_target(synthetic_panel, tcfg)

    for (_, _), grp in out.groupby(["commodity", "contract_rank"]):
        grp = grp.sort_values("date").reset_index(drop=True)
        # Last 5 rows must be NaN
        assert grp[tcfg.column_name].iloc[-5:].isna().all()
        # Spot check exact log return on row 10
        expected = np.log(grp.loc[15, "price"] / grp.loc[10, "price"])
        assert np.isclose(grp.loc[10, tcfg.column_name], expected, rtol=1e-12)


def test_target_rejects_large_calendar_gap() -> None:
    """If there is a multi-month gap in dates, target must be NaN rather than spanning the gap."""
    dates = pd.to_datetime(
        ["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07", "2021-01-08", "2021-06-01"]
    )
    panel = pd.DataFrame(
        {
            "date": dates,
            "commodity": "wti_crude",
            "contract_rank": "C1",
            "source_key": "RCLC1",
            "price": [50.0, 51.0, 52.0, 53.0, 54.0, 70.0],
        }
    )
    tcfg = TargetConfig(horizon_days=5, max_calendar_gap_days=14)
    out = add_forward_log_return_target(panel, tcfg)
    assert out[tcfg.column_name].isna().all()
