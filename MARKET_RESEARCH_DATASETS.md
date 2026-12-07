# Phase 3: Market-Specific Research Datasets Definition

**Generated:** 2026-12-07
**Status:** ✅ COMPLETE
**Base Dataset:** `retrospective_research_dataset_fdco_expanded.parquet` (759 matches, 192 columns)

---

## 1. Overview

This document defines seven required and two exploratory market datasets derived from the expanded FDCO retrospective dataset. Each market dataset specifies:
- **Target variable** and its derivation from available data
- **Required observations** (minimum historical coverage)
- **Feature families** relevant to the market
- **Missing-data coverage** thresholds
- **Temporal limitations** and leakage constraints

All datasets inherit the **event-time anti-leakage** methodology from `_event_groups()` in `feature_builder.py`: features for matches at timestamp T are computed using only data from timestamps < T. Results from same-timestamp matches are applied AFTER features are recorded for that timestamp group.

---

## 2. Market Definitions

### Market 1: OVER_UNDER_GOALS FULL_TIME 2.5 (O/U_2.5)
**Current baseline market — already evaluated**

| Aspect | Specification |
|--------|--------------|
| **Target** | `label_ou_25` ∈ {0, 1} where 1 = total_goals ≥ 3 |
| **Target Derivation** | `home_goals + away_goals >= 3` from FDCO FTHG/FTAG fields |
| **Required Observations** | Minimum 10 prior matches per team for rolling features |
| **Feature Families** | Legacy (Elo, Form), FDCO Goals/Rest, Opponent-Adjusted, FDCO Match Stats |
| **Missing-Data Coverage** | Legacy: 100% (Elo), 46% (Form); FDCO Goals: 72-88%; Match Stats: 87% |
| **Temporal Limitations** | Season boundaries: rolling windows reset at season start; 2223 has no cross-source validation |
| **Current Benchmark (Group 2)** | Test ROC-AUC: **0.5909**, LogLoss: 0.6770, Brier: 0.2422 |

---

### Market 2: MATCH_RESULT FULL_TIME (1X2)
**Three-class: Home Win / Draw / Away Win**

| Aspect | Specification |
|--------|--------------|
| **Target** | `label_1x2` ∈ {0, 1, 2} where 0=Home Win, 1=Draw, 2=Away Win |
| **Target Derivation** | Explicit mapping from FDCO goals: Home win = 0, Draw = 1, Away win = 2 |
| **Required Observations** | Minimum 10 prior matches per team; 20+ for class balance |
| **Feature Families** | Legacy (Elo, Form), FDCO Goals/Rest, Opponent-Adjusted, FDCO Match Stats (shots, corners, cards), Home/Away-specific rolling |
| **Missing-Data Coverage** | Same as O/U_2.5; Form features: 46% coverage; Match Stats: 87% |
| **Temporal Limitations** | Same event-time grouping; class imbalance: ~46% Home, ~27% Draw, ~27% Away (typical PL) |
| **Recommended Model** | Multinomial LogisticRegression or Gradient Boosting with class_weight='balanced' |
| **Evaluation Metrics** | Macro F1, Weighted F1, Per-class ROC-AUC (OvR), Log Loss |

---

### Market 3: BOTH_TEAMS_TO_SCORE (BTTS)
**Binary: Both teams score at least 1 goal**

| Aspect | Specification |
|--------|--------------|
| **Target** | `label_btts` ∈ {0, 1} where 1 = (home_goals ≥ 1 AND away_goals ≥ 1) |
| **Target Derivation** | `(home_goals > 0) & (away_goals > 0)` from FDCO FTHG/FTAG |
| **Required Observations** | Minimum 10 prior matches per team; focus on defensive/offensive profiles |
| **Feature Families** | Legacy (Elo, Form), FDCO Goals/Rest (especially goals_for/against), Opponent-Adjusted, FDCO Match Stats (shots on target HST/AST critical) |
| **Missing-Data Coverage** | HST/AST: ~95% coverage in FDCO; goals_for/against: 72-88% |
| **Temporal Limitations** | Same event-time grouping; BTTS rate ~52% in PL (slightly imbalanced) |
| **Key Features** | `home_hst_avg_*`, `away_ast_avg_*`, `home_goals_for_avg_*`, `away_goals_against_avg_*`, opponent-adjusted defensive metrics |
| **Evaluation Metrics** | ROC-AUC, Log Loss, Brier Score, Accuracy, Precision/Recall/F1 |

---

### Market 4: OVER_UNDER_GOALS HALF_TIME 1.5 (HT_O/U_1.5)
**Binary: Half-time total goals ≥ 2**

| Aspect | Specification |
|--------|--------------|
| **Target** | `label_ht_ou_15` ∈ {0, 1} where 1 = (hthg + htag) ≥ 2 |
| **Target Derivation** | `hthg + htag >= 2` from FDCO HTHG/HTAG fields |
| **Required Observations** | Minimum 10 prior matches per team; half-time specific rolling windows |
| **Feature Families** | FDCO Half-Time Goals (hthg, htag), FDCO Match Stats (shots, shots on target at HT), Rest/Congestion (first-half intensity) |
| **Missing-Data Coverage** | HTHG/HTAG: 100% (FDCO provides); HT-specific shots: NOT directly available (FDCO only gives FT shots) |
| **Temporal Limitations** | Same event-time grouping; HT goals lower variance (~1.05 avg vs ~2.65 FT); ~35% OVER 1.5 rate |
| **Key Features** | `home_hthg_avg_*` (need to compute), `away_htag_avg_*`, `home_hst_avg_*` (proxy for HT attacking), first-half tempo indicators |
| **Evaluation Metrics** | ROC-AUC, Log Loss, Brier Score, Accuracy |
| **Note** | FDCO does NOT provide half-time shots/corners/cards — only full-time. HT features must be derived from FT stats with caveat. |

---

### Market 5: ASIAN_HANDICAP FULL_TIME (AH_0, AH_±0.5, AH_±1.0, AH_±1.5)
**Multi-threshold: Home team covers spread**

| Aspect | Specification |
|--------|--------------|
| **Target(s)** | Three-outcome target per line: `label_ah_{line}` where line ∈ {0, -0.5, +0.5, -1.0, +1.0, -1.5, +1.5} |
| **Target Derivation** | For handicap H, `home_goals + H - away_goals`: positive → 1 (win), negative → 0 (loss), zero → 2 (push) |
| **Required Observations** | Minimum 15 prior matches per team for goal-diff stability; 20+ for wider handicaps |
| **Feature Families** | Legacy (Elo diff), FDCO Goal Diff (home_goal_diff_avg_*, away_goal_diff_avg_*), Home/Away-specific Goal Diff, Opponent-Adjusted Goal Diff, FDCO Match Stats |
| **Missing-Data Coverage** | Goal diff features: 72-88%; Elo diff: 100%; Match stats: 87% |
| **Temporal Limitations** | Same event-time grouping; pushes remain a separate outcome and are not collapsed into losses; lines near 0 have ~50% balance, wider lines more imbalanced |
| **Key Features** | `home_goal_diff_avg_*`, `away_goal_diff_avg_*`, `home_opp_adj_goal_diff_*`, `away_opp_adj_goal_diff_*`, `home_elo - away_elo` |
| **Evaluation Metrics** | Per-line ROC-AUC, Log Loss, Brier Score; calibration plots for probability outputs |
| **Recommended Approach** | Train single model predicting goal difference distribution (Poisson/Skellam), then derive all handicap probabilities |

### Additional required markets

| Dataset key | Canonical market identity | Target derivation |
|-------------|---------------------------|-------------------|
| `market_4_corners_ou_85` | `OVER_UNDER_CORNERS`, FULL_TIME, line 8.5 | `HC + AC >= 9` |
| `market_5_corners_ou_95` | `OVER_UNDER_CORNERS`, FULL_TIME, line 9.5 | `HC + AC >= 10` |
| `market_6_cards_unweighted_ou_35` | `OVER_UNDER_CARDS_UNWEIGHTED`, FULL_TIME, line 3.5 | `HY + AY + HR + AR >= 4` |
| `market_7_cards_weighted_ou_35` | `OVER_UNDER_CARDS_WEIGHTED`, FULL_TIME, line 3.5, yellow=1/red=2 | `HY + AY + 2 * (HR + AR) >= 4` |

The exploratory datasets are `market_4_ht_ou_15` and `market_5_ah`; the latter retains its existing seven handicap lines.
Newly generated targets are mapped to their canonical market identities and hashes
in `splits.json` under `market_identity_by_target`; existing artifacts are unchanged.
The Asian Handicap dataset
contains seven targets and therefore seven distinct line-specific identities;
the separately registered ±2.0 lines are not generated by this dataset.
Registry lookups also accept the legacy exploratory keys `market_6_ht_ou_15`
and `market_7_ah`.

---

## 3. Cross-Market Feature Availability Summary

| Feature Family | Columns | Coverage | Markets Benefited |
|----------------|---------|----------|-------------------|
| Legacy (Elo, Form) | 4 | 46-100% | All |
| FDCO Goals/Rest | 38 (26 valid) | 72-88% | All |
| Opponent-Adjusted | 18 | 80% | 1X2, BTTS, AH |
| FDCO Match Stats | 72 (60 valid) | 87% | 1X2, BTTS, AH |
| Half-Time Goals | 4 (HTHG/HTAG) | 100% | HT_O/U_1.5 |
| **Market dataset builder feature columns** | **144** | **See per-feature coverage report** | All |

**Note:** Feature-family counts above overlap. The Group 2 benchmark's 38-feature selector is separate from the market-dataset builder. The builder selects 144 numeric pre-match features from the current expanded dataset; each market's `coverage_report.csv` is the authoritative feature list. Target labels, current-match results/statistics, identifiers, event timestamps, and result metadata are excluded from that feature list. The 12 zero-coverage historical home/away split features remain listed by the builder and are visible as zero coverage; Group 2's separate selector drops them.

---

## 4. Missing-Data Handling Policy

| Strategy | Applied To | Rationale |
|----------|------------|-----------|
| Preserve missing market targets | Required source statistics | Missing source values remain missing and are excluded from labeled split indices with an explicit reason; source observations remain in `features.parquet`. |
| Mean Imputation (fit on train) | All numeric features | Consistent with Group 2 benchmark; preserves sample size |
| Drop zero-coverage features | `home_home_goals_*_avg_*` | No observations ever; cannot impute meaningfully |
| Indicator Features (future) | High-missingness features (>30% NaN) | Allow model to learn "missingness pattern" |
| Season-aware Imputation (future) | Form/Elo early-season | Use league-average priors until team has 3+ matches |

---

## 5. Temporal Split Policy (All Markets)

| Split | Event Groups | Observations in current 759-row dataset | Purpose |
|-------|-------------|------------------|---------|
| Train | 324 of 463 | 543 | Model fitting |
| Validation | 69 of 463 | 102 | Hyperparameter selection, early stopping |
| Test | 70 of 463 | 114 | Final unbiased evaluation |

The group counts and observation counts are different measures. Counts above describe the current complete source dataset; split observation counts are market-specific when required target statistics are missing. `features.parquet` retains the full source row population, while `splits.json` records eligible target indices and exclusions.

**Implementation:** `_event_groups(df)` from `feature_builder.py` ensures:
1. Matches grouped by identical `match_date_utc`
2. Groups sorted chronologically
3. Results from group G applied AFTER features for group G recorded
4. No feature for match at time T uses data from time ≥ T

---

## 6. Dataset Artifacts to Generate

For each market, produce:

```
data/processed/market_datasets/
├── market_1_ou_25/
│   ├── features.parquet          # Full source rows with this market's target
│   ├── splits.json               # train/val/test indices (event-group based)
│   ├── coverage_report.csv       # Per-feature missingness
│   └── target_distribution.csv   # Class balance
├── market_2_1x2/
│   ├── ...
├── market_3_btts/
│   ├── ...
├── market_4_ht_ou_15/
│   ├── ...
├── market_5_ah/
│   ├── ...
├── market_4_corners_ou_85/
│   ├── ...
├── market_5_corners_ou_95/
│   ├── ...
├── market_6_cards_unweighted_ou_35/
│   ├── ...
└── market_7_cards_weighted_ou_35/
    ├── ...
```

Each market dataset preserves all source observations and source columns from `retrospective_research_dataset_fdco_expanded.parquet`, adds that market's target column(s), and removes inherited targets from other markets. The selected model features are enumerated in `coverage_report.csv`; post-match source fields are retained for target traceability but are not model features.
- Identical train/val/test splits (by event groups) for fair comparison

---

## 7. Acceptance Criteria

| Market | Target Defined | Feature Coverage Reported | Temporal Splits Documented | Leakage Check Passed |
|--------|---------------|--------------------------|---------------------------|---------------------|
| O/U_2.5 | ✅ | ✅ | ✅ | ✅ |
| 1X2 | ✅ | Pending | Pending | Pending |
| BTTS | ✅ | Pending | Pending | Pending |
| HT_O/U_1.5 | ✅ | Pending | Pending | Pending |
| AH | ✅ | Pending | Pending | Pending |

---

## 8. Next Steps (Phase 4+)

1. **Generate market dataset artifacts** (script: `src/features/build_market_datasets.py`)
2. **Run Group 2 benchmark** on each market (identical splits, consistent imputation)
3. **Verify no leakage** via validation/test AUC divergence < 0.05
4. **Document market-specific baselines** in `MARKET_BASELINE_REPORT.md`