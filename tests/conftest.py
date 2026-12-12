"""Shared synthetic panel fixtures for offline unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def synthetic_panel() -> pd.DataFrame:
    """Create a deterministic 2-commodity, 4-contract daily futures panel (260 trading days)."""
    rng = np.random.default_rng(12345)
    dates = pd.bdate_range("2020-01-02", periods=260)

    specs = {
        "wti_crude": (60.0, 0.02, {"C1": "RCLC1", "C2": "RCLC2", "C3": "RCLC3", "C4": "RCLC4"}),
        "henry_hub_ng": (3.0, 0.035, {"C1": "RNGC1", "C2": "RNGC2", "C3": "RNGC3", "C4": "RNGC4"}),
    }

    rows: list[pd.DataFrame] = []
    for comm, (start_px, vol, contracts) in specs.items():
        base_log_ret = rng.normal(0.0002, vol, size=len(dates))
        base_px = start_px * np.exp(np.cumsum(base_log_ret))
        for rank_idx, (rank, sk) in enumerate(contracts.items()):
            # Add modest term-structure slope + small independent noise per maturity
            term_factor = np.exp(0.01 * rank_idx + rng.normal(0.0, 0.003, size=len(dates)))
            prices = base_px * term_factor
            rows.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "commodity": comm,
                        "contract_rank": rank,
                        "source_key": sk,
                        "price": prices,
                    }
                )
            )

    panel = pd.concat(rows, ignore_index=True)
    return panel.sort_values(["date", "commodity", "contract_rank"]).reset_index(drop=True)
