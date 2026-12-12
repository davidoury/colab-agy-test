"""Strictly causal panel, term-structure, and cross-commodity feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from commodities_ml.config import FeatureConfig

EPS = 1e-8


def _add_within_series_features(df: pd.DataFrame, cfg: FeatureConfig) -> tuple[pd.DataFrame, list[str]]:
    """Compute strictly causal price, momentum, volatility, and drawdown features per series."""
    out = df.sort_values(["commodity", "contract_rank", "date"]).copy()
    grp = out.groupby(["commodity", "contract_rank"], sort=False)
    out["_log_price"] = np.log(out["price"])
    out["_history_idx"] = grp.cumcount()

    feature_cols: list[str] = []

    # Lagged log returns
    lags = sorted(set(cfg.return_lags))
    if 1 not in lags:
        lags = [1] + lags
    for lag in lags:
        col = f"ret_{lag}d"
        out[col] = out["_log_price"] - grp["_log_price"].shift(lag)
        feature_cols.append(col)

    # Re-group after adding ret_1d so rolling std operates strictly within each series
    grp = out.groupby(["commodity", "contract_rank"], sort=False)

    vol_windows = sorted(set(cfg.volatility_windows))
    for w in vol_windows:
        col = f"vol_{w}d"
        min_p = max(2, w // 2)
        out[col] = grp["ret_1d"].transform(lambda s: s.rolling(w, min_periods=min_p).std())
        feature_cols.append(col)

    if len(vol_windows) >= 2:
        short_w, med_w = vol_windows[0], vol_windows[1]
        ratio_col = f"vol_ratio_{short_w}_{med_w}"
        out[ratio_col] = out[f"vol_{short_w}d"] / (out[f"vol_{med_w}d"] + EPS)
        feature_cols.append(ratio_col)

    for w in sorted(set(cfg.ma_windows)):
        col = f"price_to_sma_{w}d"
        sma = grp["price"].transform(lambda s: s.rolling(w, min_periods=w).mean())
        out[col] = out["price"] / sma - 1.0
        feature_cols.append(col)

    z_w = cfg.zscore_window
    z_col = f"price_zscore_{z_w}d"
    roll_mean = grp["price"].transform(lambda s: s.rolling(z_w, min_periods=z_w).mean())
    roll_std = grp["price"].transform(lambda s: s.rolling(z_w, min_periods=z_w).std())
    out[z_col] = (out["price"] - roll_mean) / (roll_std + EPS)
    feature_cols.append(z_col)

    dd_w = cfg.drawdown_window
    dd_col = f"drawdown_{dd_w}d"
    roll_max = grp["price"].transform(lambda s: s.rolling(dd_w, min_periods=dd_w).max())
    out[dd_col] = out["price"] / roll_max - 1.0
    feature_cols.append(dd_col)

    return out, feature_cols


def _add_term_structure_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compute same-date cross-contract term-structure features within each commodity."""
    curve = (
        df.pivot(index=["date", "commodity"], columns="contract_rank", values="price")
        .sort_index()
        .reset_index()
    )

    curve_cols: list[str] = []

    if {"C1", "C2"}.issubset(curve.columns):
        curve["curve_slope_c2_c1"] = np.log(curve["C2"] / curve["C1"])
        curve_cols.append("curve_slope_c2_c1")

    if {"C1", "C4"}.issubset(curve.columns):
        curve["curve_slope_c4_c1"] = np.log(curve["C4"] / curve["C1"])
        curve = curve.sort_values(["commodity", "date"]).reset_index(drop=True)
        curve["curve_slope_c4_c1_chg_5d"] = (
            curve["curve_slope_c4_c1"]
            - curve.groupby("commodity", sort=False)["curve_slope_c4_c1"].shift(5)
        )
        curve_cols.extend(["curve_slope_c4_c1", "curve_slope_c4_c1_chg_5d"])

    if {"C1", "C2", "C3"}.issubset(curve.columns):
        curve["curve_curvature"] = (
            np.log(curve["C1"]) - 2.0 * np.log(curve["C2"]) + np.log(curve["C3"])
        )
        curve_cols.append("curve_curvature")

    keep_cols = ["date", "commodity"] + (["C1"] if "C1" in curve.columns else []) + curve_cols
    merged = df.merge(
        curve[keep_cols].rename(columns={"C1": "_front_price"}),
        on=["date", "commodity"],
        how="left",
    )

    if "_front_price" in merged.columns:
        merged["spread_vs_front"] = np.log(merged["price"] / merged["_front_price"])
        merged = merged.drop(columns=["_front_price"])
        curve_cols.append("spread_vs_front")

    return merged, curve_cols


def _add_cross_commodity_features(df: pd.DataFrame, cfg: FeatureConfig) -> tuple[pd.DataFrame, list[str]]:
    """Compute strictly causal cross-commodity signals from front-month (C1) series."""
    commodities = sorted(df["commodity"].unique().tolist())
    if len(commodities) < 2:
        return df, []

    front = df.loc[df["contract_rank"] == "C1", ["date", "commodity", "price"]].copy()
    if front.empty:
        return df, []

    wide = front.pivot(index="date", columns="commodity", values="price").sort_index()
    log_wide = np.log(wide)
    ret_1d = log_wide.diff(1)
    ret_5d = log_wide.diff(5)
    ret_21d = log_wide.diff(21)
    vol_21d = ret_1d.rolling(21, min_periods=10).std()

    corr_windows = sorted(set(cfg.cross_corr_windows))
    z_w = cfg.zscore_window

    cross_frames: list[pd.DataFrame] = []
    feature_cols = [
        "peer_c1_ret_1d",
        "peer_c1_ret_5d",
        "peer_c1_ret_21d",
        "peer_c1_vol_21d",
        "cross_log_ratio_c1",
        f"cross_log_ratio_zscore_{z_w}d",
    ] + [f"cross_corr_{w}d" for w in corr_windows]

    for comm in commodities:
        peers = [p for p in commodities if p != comm]
        # For a 2-commodity panel, peers has length 1 (exact peer commodity);
        # for >2 commodities, use the equal-weighted average of peer log series.
        peer_log_price = log_wide[peers].mean(axis=1)
        peer_r1 = ret_1d[peers].mean(axis=1)
        peer_r5 = ret_5d[peers].mean(axis=1)
        peer_r21 = ret_21d[peers].mean(axis=1)
        peer_v21 = vol_21d[peers].mean(axis=1)

        log_ratio = log_wide[comm] - peer_log_price
        ratio_mean = log_ratio.rolling(z_w, min_periods=z_w).mean()
        ratio_std = log_ratio.rolling(z_w, min_periods=z_w).std()

        part = pd.DataFrame(
            {
                "date": wide.index,
                "commodity": comm,
                "peer_c1_ret_1d": peer_r1.values,
                "peer_c1_ret_5d": peer_r5.values,
                "peer_c1_ret_21d": peer_r21.values,
                "peer_c1_vol_21d": peer_v21.values,
                "cross_log_ratio_c1": log_ratio.values,
                f"cross_log_ratio_zscore_{z_w}d": ((log_ratio - ratio_mean) / (ratio_std + EPS)).values,
            }
        )
        for w in corr_windows:
            part[f"cross_corr_{w}d"] = (
                ret_1d[comm].rolling(w, min_periods=max(5, w // 2)).corr(peer_r1).values
            )
        cross_frames.append(part)

    cross_df = pd.concat(cross_frames, ignore_index=True)
    merged = df.merge(cross_df, on=["date", "commodity"], how="left")
    return merged, feature_cols


def _add_calendar_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add cyclical calendar seasonality encodings known on date t."""
    out = df.copy()
    doy = out["date"].dt.dayofyear.astype(float)
    dow = out["date"].dt.dayofweek.astype(float)

    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    return out, ["doy_sin", "doy_cos", "dow_sin", "dow_cos"]


def build_panel_features(
    panel: pd.DataFrame,
    config: FeatureConfig | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build strictly causal panel features for commodities futures contracts.

    Returns:
        featured_df: Panel DataFrame augmented with numeric & categorical feature columns,
            sorted by (date, commodity, contract_rank).
        numeric_cols: Ordered list of numeric feature column names.
        categorical_cols: Ordered list of categorical feature column names.
    """
    cfg = config or FeatureConfig()

    df, within_cols = _add_within_series_features(panel, cfg)
    df, curve_cols = _add_term_structure_features(df)
    df, cross_cols = _add_cross_commodity_features(df, cfg)
    df, cal_cols = _add_calendar_features(df)

    # Filter warm-up rows per (commodity, contract_rank) where rolling windows are uninitialized
    df = df.loc[df["_history_idx"] >= cfg.min_history_rows].copy()
    df = df.drop(columns=["_log_price", "_history_idx"])

    df = df.sort_values(["date", "commodity", "contract_rank"]).reset_index(drop=True)

    numeric_cols = within_cols + curve_cols + cross_cols + cal_cols
    categorical_cols = ["commodity", "contract_rank"]

    # Replace inf/-inf if any numerical edge case occurs
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    return df, numeric_cols, categorical_cols
