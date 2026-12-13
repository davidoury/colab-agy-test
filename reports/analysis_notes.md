# Model Evaluation & LLM Analysis Notes

This is the single canonical file for **LLM-generated interpretations** of pipeline evaluation metrics. Unlike the programmatic summary files in `reports/` (`metrics_summary.json`, `cv_summary.csv`, `cv_train_val_gap.csv`, `test_summary.csv`), this file is **never overwritten by pipeline runs** — append new dated entries below as experiments evolve.

---

## 2026-12-13 — Baseline Run: Purged CV, Test Holdout, and Train–Validation Gap Analysis

**Companion metric files:**
- `reports/cv_summary.csv` — Purged walk-forward CV out-of-fold overall metrics (`44,478` OOF rows, `1999-10-13` .. `2022-03-18`)
- `reports/cv_train_val_gap.csv` — Per-fold (`fold_1`..`fold_5`), `fold_mean`, and `pooled` Train, Validation, and Gap (`Train − Val`) metrics
- `reports/test_summary.csv` — Untouched out-of-time test holdout overall metrics (`4,032` rows, `2022-03-28` .. `2024-03-28`)
- `reports/metrics_summary.json` — Full structured metadata, fold-level train/val/gap metrics, and commodity/contract slices

### 1. Overall CV vs. Untouched Test Holdout

**Purged Walk-Forward CV (Out-of-Fold Overall, `n = 44,478`):**

| model | rmse | mae | r2 | directional_accuracy | spearman_ic | diagnostic_gross_sharpe |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_zero` | 0.05946 | 0.04327 | -0.00026 | — | — | — |
| `ridge` | 0.05942 | 0.04352 | 0.00111 | 0.52401 | 0.05580 | 0.47221 |
| `hist_gbm` | 0.06057 | 0.04459 | -0.03783 | 0.50807 | 0.03806 | 0.30790 |

**Untouched Out-of-Time Test Holdout (Overall, `n = 4,032`):**

| model | rmse | mae | r2 | directional_accuracy | spearman_ic | diagnostic_gross_sharpe |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_zero` | 0.07742 | 0.05798 | -0.00526 | — | — | — |
| `ridge` | 0.07662 | 0.05789 | 0.01548 | 0.52158 | 0.10467 | 0.64676 |
| `hist_gbm` | 0.08042 | 0.06114 | -0.08456 | 0.48487 | -0.00803 | 0.21080 |

---

### 2. CV Train Metrics & Train–Validation Gaps (`Gap = Train − Val`)

> **Sign convention:**
> - **Higher-is-better metrics** (`r2`, `directional_accuracy`, `spearman_ic`, `diagnostic_gross_sharpe`): a **large positive** gap indicates overfitting.
> - **Lower-is-better error metrics** (`rmse`, `mae`): a **large negative** gap indicates overfitting, though raw RMSE/MAE gaps also shift with market-volatility regimes (see `dummy_zero`).
> - Because expanding-window training sets overlap across folds, **Fold Mean** is the cleanest summary of train–val gaps.

#### Fold-Mean & Pooled Summary (`Train − Validation`)

| model | scope | split | rmse | mae | r2 | dir_acc | spearman_ic | sharpe |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_zero` | `fold_mean` | `train` | 0.05852 | 0.04307 | -0.00080 | — | — | — |
| `dummy_zero` | `fold_mean` | `val` | 0.05916 | 0.04332 | -0.00118 | — | — | — |
| `dummy_zero` | `fold_mean` | `gap` | -0.00064 | -0.00026 | +0.00038 | — | — | — |
| `ridge` | `fold_mean` | `train` | 0.05719 | 0.04247 | 0.04408 | 0.54627 | 0.14342 | 0.85922 |
| `ridge` | `fold_mean` | `val` | 0.05915 | 0.04357 | -0.00177 | 0.52427 | 0.07688 | 0.47007 |
| `ridge` | `fold_mean` | `gap` | **-0.00195** | **-0.00109** | **+0.04585** | **+0.02200** | **+0.06653** | **+0.38915** |
| `ridge` | `pooled` | `gap` | -0.00194 | -0.00068 | +0.03629 | +0.02001 | +0.07816 | +0.36981 |
| `hist_gbm` | `fold_mean` | `train` | 0.04911 | 0.03715 | 0.29358 | 0.67616 | 0.52907 | 3.21113 |
| `hist_gbm` | `fold_mean` | `val` | 0.06029 | 0.04464 | -0.04076 | 0.50828 | 0.04584 | 0.29165 |
| `hist_gbm` | `fold_mean` | `gap` | **-0.01118** | **-0.00749** | **+0.33434** | **+0.16788** | **+0.48323** | **+2.91948** |
| `hist_gbm` | `pooled` | `gap` | -0.01001 | -0.00628 | +0.29310 | +0.15177 | +0.45507 | +2.64510 |

#### Per-Fold Gap Progression (`r2 gap` and `spearman_ic gap`)

| Fold | Train Window | Val Window | `ridge` r2 gap | `ridge` IC gap | `hist_gbm` r2 gap | `hist_gbm` IC gap |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Fold 1 | `1995-04-05..1999-10-05` | `1999-10-13..2004-04-26` | +0.04637 | +0.00272 | +0.49060 | +0.55378 |
| Fold 2 | `1995-04-05..2004-04-19` | `2004-04-27..2008-10-22` | +0.05560 | +0.10135 | +0.33376 | +0.50593 |
| Fold 3 | `1995-04-05..2008-10-15` | `2008-10-23..2013-04-16` | +0.07244 | +0.13195 | +0.37627 | +0.50899 |
| Fold 4 | `1995-04-05..2013-04-09` | `2013-04-17..2017-10-13` | +0.03749 | +0.04169 | +0.26391 | +0.46849 |
| Fold 5 | `1995-04-05..2017-10-05` | `2017-10-16..2022-03-18` | +0.01738 | +0.05495 | +0.20715 | +0.37896 |

---

### 3. Interpretation & Diagnosis

1. **`dummy_zero` (Volatility-Regime Reference):**
   - Zero learning and effectively zero $R^2$ gap (`+0.00038` fold-mean).
   - Its per-fold RMSE gap swings from `-0.00973` (Fold 5, high-volatility 2017–2022) to `+0.01063` (Fold 4, unusually calm 2013–2017). This demonstrates why raw RMSE/MAE train–val gaps must be read alongside scale-normalized metrics ($R^2$, Spearman IC, Sharpe) when volatility varies across regimes.

2. **`ridge` — Healthy / Mild Overfitting:**
   - Modest generalization gap (`r2` fold-mean gap `+0.04585`, shrinking monotonically to `+0.01738` by Fold 5 as training history expands).
   - Validation retains **54%** of fold-mean training Spearman IC (`0.07688 / 0.14342`) and **55%** of training Sharpe (`0.470 / 0.859`), with directional accuracy dropping only `2.2` percentage points (`54.6% → 52.4%`).
   - Spearman IC and Sharpe are positive in **5/5** CV folds, and performance holds up on the untouched 2022–2024 holdout (`r2 = +0.01548`, `IC = +0.10467`, `Sharpe = 0.647`).

3. **`hist_gbm` — Severe Overfitting:**
   - Memorizes in-sample training noise to unrealistic levels (`r2 = 0.20–0.44`, `IC = 0.43–0.66`, `Sharpe = 2.59–4.11`), then collapses out-of-sample (`r2 < 0` in **5/5** CV folds, losing **>90%** of IC and Sharpe, and degrading further to `r2 = -0.08456`, `IC = -0.00803` on the untouched holdout).
   - Even in Fold 4, where raw `rmse gap` appears positive (`+0.00255`) due to lower market volatility, scale-free gaps (`r2 gap = +0.26391`, `IC gap = +0.46849`) expose severe overfitting.

4. **Actionable Next Steps (CV-only iteration before touching the holdout again):**
   - **Regularize `hist_gbm` aggressively:** Try shallower trees (`max_depth=2` or `3`), larger `min_samples_leaf` (e.g., `200–500`), stronger `l2_regularization` (e.g., `20–100`), lower `max_iter`, or early stopping on an inner purged temporal split.
   - **Extend `ridge.alpha_grid`:** `ridge` hit the upper bound (`alpha = 1000.0`) in all 5 folds; testing higher values (e.g., `3000.0`, `10000.0`) on CV may further reduce its mild $R^2$ gap.
   - **Guard test-set hygiene:** Consider adding a `--cv-only` CLI option during active model iteration so the untouched 2022–2024 holdout is only audited at frozen milestones.
