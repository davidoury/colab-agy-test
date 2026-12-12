"""Unit tests for date-grouped purged walk-forward splits and temporal holdout."""

from __future__ import annotations

import numpy as np
import pandas as pd

from commodities_ml.validation.splits import PurgedPanelTimeSeriesSplit, temporal_train_test_split


def test_purged_panel_split_enforces_date_grouping_and_purge_gap(synthetic_panel: pd.DataFrame) -> None:
    purge_gap = 5
    splitter = PurgedPanelTimeSeriesSplit(n_splits=4, purge_gap=purge_gap)
    unique_dates = np.sort(synthetic_panel["date"].unique())
    date_to_pos = {d: i for i, d in enumerate(unique_dates)}

    prev_val_end = None
    folds = list(splitter.split(synthetic_panel, groups=synthetic_panel["date"]))
    assert len(folds) == 4

    for tr_idx, va_idx in folds:
        tr_dates = set(synthetic_panel.iloc[tr_idx]["date"].unique())
        va_dates = set(synthetic_panel.iloc[va_idx]["date"].unique())

        # Zero overlap of dates across train and validation
        assert tr_dates.isdisjoint(va_dates)

        # Every validation date includes all commodities/contracts present on that date
        for d in va_dates:
            expected_count = int((synthetic_panel["date"] == d).sum())
            actual_count = int((synthetic_panel.iloc[va_idx]["date"] == d).sum())
            assert actual_count == expected_count

        max_tr_pos = max(date_to_pos[d] for d in tr_dates)
        min_va_pos = min(date_to_pos[d] for d in va_dates)
        assert min_va_pos - max_tr_pos == purge_gap + 1

        max_va_pos = max(date_to_pos[d] for d in va_dates)
        if prev_val_end is not None:
            assert min_va_pos > prev_val_end
        prev_val_end = max_va_pos


def test_temporal_train_test_split_respects_purge_gap(synthetic_panel: pd.DataFrame) -> None:
    dev_df, test_df = temporal_train_test_split(synthetic_panel, test_dates=40, purge_gap=5)
    unique_dates = np.sort(synthetic_panel["date"].unique())
    date_to_pos = {d: i for i, d in enumerate(unique_dates)}

    assert len(test_df["date"].unique()) == 40
    max_dev_pos = date_to_pos[dev_df["date"].max()]
    min_test_pos = date_to_pos[test_df["date"].min()]
    assert min_test_pos - max_dev_pos == 6  # 5 purged trading dates strictly between dev and test
