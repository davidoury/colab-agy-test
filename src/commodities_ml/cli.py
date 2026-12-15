"""Command-line interface for running the EIA commodities panel ML pipeline."""

from __future__ import annotations

import argparse
import dataclasses
import logging
from pathlib import Path

import pandas as pd

from commodities_ml.config import load_config
from commodities_ml.runner import PipelineRunResult, run_pipeline


def _format_summary_table(result: PipelineRunResult) -> str:
    lines: list[str] = []
    meta = result.metadata
    lines.append("=" * 84)
    lines.append("EIA COMMODITIES PANEL ML PIPELINE SUMMARY")
    lines.append("=" * 84)
    lines.append(
        f"Commodities : {', '.join(meta['commodities'])} | "
        f"Contracts: {', '.join(meta['contract_ranks'])}"
    )
    lines.append(
        f"Dev Split   : {meta['dev_date_range'][0]} .. {meta['dev_date_range'][1]} "
        f"({meta['n_dev_rows']:,} rows)"
    )
    lines.append(
        f"Test Split  : {meta['test_date_range'][0]} .. {meta['test_date_range'][1]} "
        f"({meta['n_test_rows']:,} rows) | Purge gap: {meta['purge_gap_days']}d"
    )
    lines.append(
        f"Target      : {meta['target_column']} | "
        f"Features: {meta['n_numeric_features']} numeric, {meta['n_categorical_features']} categorical"
    )
    lines.append("")

    cv_df = pd.DataFrame(
        [
            {"model": name, **data["oof_metrics"]["overall"]["all"]}
            for name, data in result.cv_metrics.items()
        ]
    )

    cols = ["model", "rmse", "mae", "r2", "directional_accuracy", "spearman_ic", "diagnostic_gross_sharpe"]
    lines.append("--- Purged Walk-Forward CV (Out-of-Fold Overall) ---")
    lines.append(cv_df[cols].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    lines.append("")
    gap_df = pd.DataFrame(
        [
            {"model": name, **data["train_val_gap_summary"]["fold_mean"]["gap"]}
            for name, data in result.cv_metrics.items()
        ]
    )
    lines.append("--- Purged Walk-Forward CV Train-Val Gap (Fold Mean: Train - Val) ---")
    lines.append(gap_df[cols].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    lines.append("")
    if result.test_metrics is not None:
        test_df = pd.DataFrame(
            [
                {"model": name, **data["overall"]["all"]}
                for name, data in result.test_metrics.items()
            ]
        )
        lines.append("--- Untouched Out-of-Time Test Holdout (Overall) ---")
        lines.append(test_df[cols].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        lines.append("")
        lines.append("--- Test Holdout Breakdown by Commodity ---")
        by_comm_rows = []
        for model_name, data in result.test_metrics.items():
            for comm, metrics in data["by_commodity"].items():
                by_comm_rows.append({"model": model_name, "commodity": comm, **metrics})
        by_comm_df = pd.DataFrame(by_comm_rows)
        lines.append(
            by_comm_df[["model", "commodity", "rmse", "r2", "directional_accuracy", "spearman_ic"]].to_string(
                index=False, float_format=lambda v: f"{v:.5f}"
            )
        )
    else:
        lines.append("--- Untouched Out-of-Time Test Holdout ---")
        lines.append("Skipped (CV-only default). Pass --evaluate-test to evaluate the holdout test split.")
    lines.append("=" * 84)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="commodities-ml",
        description="Run the scikit-learn EIA commodities panel ML pipeline.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML pipeline configuration (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Optional override for lightweight summary reports directory (JSON/CSV).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for binary artifacts directory (predictions/models).",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-download EIA Excel workbooks instead of using local cache.",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Refit on full dev split and evaluate once on the untouched out-of-time test holdout (CV-only by default).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    config_path = args.config.resolve()
    cfg = load_config(config_path)

    if args.force_refresh:
        cfg = dataclasses.replace(
            cfg,
            data=dataclasses.replace(cfg.data, force_refresh=True),
        )
    if args.reports_dir is not None:
        cfg = dataclasses.replace(
            cfg,
            output=dataclasses.replace(cfg.output, reports_dir=str(args.reports_dir)),
        )
    if args.output_dir is not None:
        cfg = dataclasses.replace(
            cfg,
            output=dataclasses.replace(cfg.output, output_dir=str(args.output_dir)),
        )

    # Resolve relative paths (cache_dir, output_dir) against repo root when default config is used
    base_dir = config_path.parent.parent if config_path.parent.name == "configs" else Path.cwd()
    result = run_pipeline(cfg, base_dir=base_dir, evaluate_test=args.evaluate_test)
    print(_format_summary_table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
