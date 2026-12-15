# colab-agy-test — EIA Commodities Panel ML Pipeline

A modular `scikit-learn` machine learning codebase that forecasts **forward 5-day log returns** across a multi-commodity, multi-contract futures curve panel sourced directly from the **U.S. Energy Information Administration (EIA)** (free, no API key required).

## Dataset & Problem Formulation

- **Commodities:** WTI Crude Oil (`wti_crude`, NYMEX) and Henry Hub Natural Gas (`henry_hub_ng`, NYMEX)
- **Contract history:** Daily settlement prices for **Contracts 1–4 (`C1`–`C4`)** (`RCLC1`–`RCLC4` and `RNGC1`–`RNGC4`), forming a long-format panel keyed by `(date, commodity, contract_rank)`.
- **Target:** Forward 5-day log return $y_t = \ln(P_{t+5} / P_t)$ computed strictly within each `(commodity, contract_rank)` series, with a calendar-gap guard and explicit handling of historical non-positive prices (e.g., WTI front-month on 2020-04-20).
- **Models (`scikit-learn`):**
  - `dummy_zero`: Zero-return reference baseline (`DummyRegressor`)
  - `ridge`: Imputed, winsorized (`QuantileWinsorizer`), robustly scaled L2 linear regression (`Ridge`) with purged-CV alpha selection
  - `hist_gbm`: Regularized histogram gradient boosting (`HistGradientBoostingRegressor`)
- **Anti-leakage validation:** Date-grouped expanding-window walk-forward CV (`PurgedPanelTimeSeriesSplit`) with a 5-day purge gap, plus an untouched 2-year (504 trading days) out-of-time test holdout.

## Repository Structure

```text
colab-agy-test/
├── configs/
│   └── default.yaml               # Data URLs, feature windows, CV & model settings
├── reports/                       # Tracked lightweight evaluation summaries & analysis
│   ├── metrics_summary.json       # Full metadata, CV folds (train/val/gap), & test slices
│   ├── cv_summary.csv             # Purged walk-forward CV overall OOF metrics
│   ├── cv_train_val_gap.csv       # Per-fold, fold-mean, and pooled train/val/gap metrics
│   ├── test_summary.csv           # Untouched out-of-time test holdout overall metrics
│   └── analysis_notes.md          # Single persistent log for LLM-based interpretations
├── scripts/
│   └── run_pipeline.py            # CLI entry point
├── src/
│   └── commodities_ml/
│       ├── config.py              # Typed YAML configuration loader & validator
│       ├── data/                  # Base panel schema & EIA workbook downloader/parser
│       ├── features/              # Strictly causal panel, curve & cross-commodity features
│       ├── validation/            # Date-grouped purged temporal splitters
│       ├── models/                # Custom QuantileWinsorizer & sklearn Pipeline builders
│       ├── evaluation/            # Overall, per-commodity, and per-contract metrics
│       ├── runner.py              # End-to-end training & evaluation orchestration
│       └── cli.py                 # CLI parser & formatted reporting
└── tests/                         # Offline pytest suite (causality, splits, loader, smoke)
```

## Quickstart

Install in editable mode (from the repository root):

```bash
pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest
```

Run the pipeline in **CV-only mode (default)** during iterative development (downloads/caches EIA Excel workbooks into gitignored `data/raw/` and writes CV metrics to `reports/` without touching the out-of-time test holdout):

```bash
python scripts/run_pipeline.py --config configs/default.yaml
# or via the installed console script:
commodities-ml --config configs/default.yaml
```

Once modeling choices are frozen, unlock the final refit and untouched test holdout evaluation (writes `reports/test_summary.csv`, `outputs/test_predictions.parquet`, and `outputs/models/*.joblib`) with `--evaluate-test`:

```bash
python scripts/run_pipeline.py --config configs/default.yaml --evaluate-test
# or via the installed console script:
commodities-ml --config configs/default.yaml --evaluate-test
```

Optional CLI flags:
- `--evaluate-test`: Refit on the full development split and evaluate once on the untouched out-of-time test holdout (disabled by default to prevent holdout peeking).
- `--force-refresh`: Re-download EIA workbooks instead of reading from local cache.
- `--reports-dir <path>`: Write lightweight JSON/CSV metric reports to a custom directory.
- `--output-dir <path>`: Write binary predictions and serialized models to a custom directory.
- `--log-level DEBUG|INFO|WARNING|ERROR`: Control logging verbosity.
