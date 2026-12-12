"""Leakage-free forward target creation for commodity panel data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from commodities_ml.config import TargetConfig


def add_forward_log_return_target(
    panel: pd.DataFrame,
    config: TargetConfig | None = None,
) -> pd.DataFrame:
    """Compute forward h-day log return strictly within each (commodity, contract_rank) series.

    Formula:
        y_t = ln(P_{t+h} / P_t)

    Rows whose future observation is missing, non-positive, or exceeds
    `max_calendar_gap_days` receive NaN so shifts never cross contract boundaries
    or large missing-data gaps.
    """
    cfg = config or TargetConfig()
    df = panel.copy()
    df = df.sort_values(["commodity", "contract_rank", "date"]).reset_index(drop=True)

    grp = df.groupby(["commodity", "contract_rank"], sort=False)
    future_price = grp["price"].shift(-cfg.horizon_days)
    future_date = grp["date"].shift(-cfg.horizon_days)
    calendar_gap = (future_date - df["date"]).dt.days

    valid = (
        (df["price"] > 0)
        & (future_price > 0)
        & calendar_gap.notna()
        & (calendar_gap <= cfg.max_calendar_gap_days)
    )

    target = pd.Series(np.nan, index=df.index, dtype=float)
    target.loc[valid] = np.log(future_price.loc[valid] / df.loc[valid, "price"])
    df[cfg.column_name] = target

    df = df.sort_values(["date", "commodity", "contract_rank"]).reset_index(drop=True)
    return df
