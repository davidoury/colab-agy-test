"""Date-grouped purged walk-forward splitters for financial panel data."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator


class PurgedPanelTimeSeriesSplit(BaseCrossValidator):
    """Expanding-window time-series splitter for panel data with a purge gap.

    All rows sharing the same `date` (across commodities and contracts) are assigned
    to the same fold, preventing cross-sectional same-date leakage. In addition,
    `purge_gap` unique trading dates are dropped between the end of each training fold
    and the start of the validation fold to prevent overlapping forward-return labels.
    """

    def __init__(
        self,
        n_splits: int = 5,
        purge_gap: int = 5,
        val_dates: int | None = None,
        min_train_dates: int | None = None,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        if purge_gap < 0:
            raise ValueError("purge_gap must be >= 0.")
        self.n_splits = n_splits
        self.purge_gap = purge_gap
        self.val_dates = val_dates
        self.min_train_dates = min_train_dates

    def get_n_splits(self, X=None, y=None, groups=None) -> int:  # noqa: N803
        return self.n_splits

    def _extract_dates(self, X, groups) -> pd.Series:  # noqa: N803
        if groups is not None:
            return pd.Series(pd.to_datetime(groups)).reset_index(drop=True)
        if isinstance(X, pd.DataFrame) and "date" in X.columns:
            return pd.to_datetime(X["date"]).reset_index(drop=True)
        raise ValueError(
            "PurgedPanelTimeSeriesSplit requires dates via `groups` or a DataFrame with a 'date' column."
        )

    def split(self, X, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:  # noqa: N803
        dates = self._extract_dates(X, groups)
        unique_dates = np.sort(dates.unique())
        n_dates = len(unique_dates)

        if self.val_dates is not None:
            fold_size = self.val_dates
        else:
            fold_size = (n_dates - self.purge_gap) // (self.n_splits + 1)

        if fold_size < 1:
            raise ValueError(
                f"Not enough unique dates ({n_dates}) for n_splits={self.n_splits} and purge_gap={self.purge_gap}."
            )

        first_val_start = n_dates - self.n_splits * fold_size
        min_train = self.min_train_dates if self.min_train_dates is not None else fold_size
        if first_val_start - self.purge_gap < min_train:
            raise ValueError(
                f"Insufficient training dates ({first_val_start - self.purge_gap}) before first "
                f"validation fold (required >= {min_train})."
            )

        date_values = dates.to_numpy()
        for split_idx in range(self.n_splits):
            val_start_idx = first_val_start + split_idx * fold_size
            val_end_idx = val_start_idx + fold_size
            train_end_idx = val_start_idx - self.purge_gap

            train_cutoff = unique_dates[train_end_idx - 1]
            val_start_date = unique_dates[val_start_idx]
            val_end_date = unique_dates[val_end_idx - 1]

            train_idx = np.flatnonzero(date_values <= train_cutoff)
            val_idx = np.flatnonzero((date_values >= val_start_date) & (date_values <= val_end_date))
            yield train_idx, val_idx


def temporal_train_test_split(
    df: pd.DataFrame,
    test_dates: int,
    purge_gap: int = 5,
    date_col: str = "date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a panel chronologically into development and untouched test DataFrames with a purge gap."""
    if test_dates < 1:
        raise ValueError("test_dates must be >= 1.")
    if purge_gap < 0:
        raise ValueError("purge_gap must be >= 0.")

    dates = pd.to_datetime(df[date_col])
    unique_dates = np.sort(dates.unique())
    if len(unique_dates) <= test_dates + purge_gap:
        raise ValueError(
            f"Not enough unique dates ({len(unique_dates)}) for test_dates={test_dates} and purge_gap={purge_gap}."
        )

    test_start_date = unique_dates[-test_dates]
    dev_end_date = unique_dates[-(test_dates + purge_gap + 1)]

    dev_df = df.loc[dates <= dev_end_date].reset_index(drop=True)
    test_df = df.loc[dates >= test_start_date].reset_index(drop=True)
    return dev_df, test_df
