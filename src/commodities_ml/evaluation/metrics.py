"""Statistical and diagnostic evaluation metrics for panel return predictions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    horizon_days: int = 5,
) -> dict[str, float]:
    """Compute regression, rank-correlation, and diagnostic sign-strategy metrics."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]

    n = int(len(yt))
    if n == 0:
        return {
            "n_samples": 0.0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
            "directional_accuracy": float("nan"),
            "spearman_ic": float("nan"),
            "diagnostic_gross_sharpe": float("nan"),
        }

    rmse = float(root_mean_squared_error(yt, yp))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if n > 1 else float("nan")

    # Directional accuracy: fraction of non-zero predictions matching actual sign
    nonzero_pred = yp != 0.0
    if nonzero_pred.any():
        directional_accuracy = float(np.mean(np.sign(yp[nonzero_pred]) == np.sign(yt[nonzero_pred])))
    else:
        directional_accuracy = float("nan")

    # Spearman IC is undefined if predictions or targets are constant
    if np.std(yp) > 0.0 and np.std(yt) > 0.0:
        ic = float(spearmanr(yt, yp).statistic)
    else:
        ic = float("nan")

    # Simple diagnostic gross Sharpe of unit sign positions (excludes costs/roll/overlap adjustment)
    strategy_ret = np.sign(yp) * yt
    ret_std = float(np.std(strategy_ret, ddof=1)) if n > 1 else 0.0
    if ret_std > 0.0:
        periods_per_year = 252.0 / max(1, horizon_days)
        diagnostic_sharpe = float((np.mean(strategy_ret) / ret_std) * math.sqrt(periods_per_year))
    else:
        diagnostic_sharpe = float("nan")

    return {
        "n_samples": float(n),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "directional_accuracy": directional_accuracy,
        "spearman_ic": ic,
        "diagnostic_gross_sharpe": diagnostic_sharpe,
    }


def evaluate_predictions_by_slice(
    eval_df: pd.DataFrame,
    y_col: str,
    pred_col: str,
    horizon_days: int = 5,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute metrics overall, by commodity, and by contract_rank."""
    results: dict[str, dict[str, dict[str, float]]] = {
        "overall": {
            "all": compute_regression_metrics(
                eval_df[y_col], eval_df[pred_col], horizon_days=horizon_days
            )
        },
        "by_commodity": {},
        "by_contract_rank": {},
    }

    if "commodity" in eval_df.columns:
        for comm, grp in eval_df.groupby("commodity", sort=True):
            results["by_commodity"][str(comm)] = compute_regression_metrics(
                grp[y_col], grp[pred_col], horizon_days=horizon_days
            )

    if "contract_rank" in eval_df.columns:
        for rank, grp in eval_df.groupby("contract_rank", sort=True):
            results["by_contract_rank"][str(rank)] = compute_regression_metrics(
                grp[y_col], grp[pred_col], horizon_days=horizon_days
            )

    return results
