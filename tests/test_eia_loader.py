"""Unit tests for EIA workbook parsing and panel schema validation."""

from __future__ import annotations

import pandas as pd
import pytest

from commodities_ml.data.base import validate_panel_schema
from commodities_ml.data.eia import parse_eia_sheet


def test_parse_eia_sheet_handles_descriptions_and_negative_prices() -> None:
    raw = pd.DataFrame(
        {
            "Sourcekey": ["Date", "2020-04-17", "2020-04-20", "2020-04-21"],
            "RCLC1": [
                "Cushing, OK Crude Oil Future Contract 1 (Dollars per Barrel)",
                18.27,
                -37.63,  # Historical negative WTI settlement — must be dropped as NaN
                10.01,
            ],
            "RCLC2": [
                "Cushing, OK Crude Oil Future Contract 2 (Dollars per Barrel)",
                25.03,
                20.43,
                11.57,
            ],
        }
    )

    parsed = parse_eia_sheet(raw, commodity="wti_crude", contracts={"C1": "RCLC1", "C2": "RCLC2"})
    validated = validate_panel_schema(parsed)

    assert len(validated) == 5  # 6 observations minus 1 negative C1 price
    assert (validated["price"] > 0).all()
    c1_dates = set(validated.loc[validated["contract_rank"] == "C1", "date"].dt.strftime("%Y-%m-%d"))
    assert "2020-04-20" not in c1_dates
    assert {"2020-04-17", "2020-04-21"} == c1_dates


def test_parse_eia_sheet_raises_on_missing_sourcekey() -> None:
    raw = pd.DataFrame(
        {
            "Sourcekey": ["Date", "2020-01-02"],
            "RCLC1": ["Desc", 61.18],
        }
    )
    with pytest.raises(ValueError, match="missing expected Sourcekey"):
        parse_eia_sheet(raw, commodity="wti_crude", contracts={"C1": "RCLC1", "C2": "RCLC2"})
