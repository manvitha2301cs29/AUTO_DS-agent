"""agents/split_agent.py — Split Agent

Validates and enriches the split strategy recommended by the EDA agent.

Responsibilities:
  1. Accept (and pass through) the EDA-recommended split_strategy /
     split_rationale / test_size already written to state.
  2. Run deterministic checks on the DataFrame to produce split_warnings —
     e.g. tiny test set, severe imbalance with wrong strategy, no datetime
     column selected for time-series split, group column missing, etc.
  3. Produce a structured split_analysis summary consumed by the UI and
     downstream agents (orchestrator, eval_agent).

No LLM call is made here — split decisions are already reasoned by the
EDA agent (with LLM) and are confirmed / overridden interactively by the
user on the Split page (HITL gate).  This agent exists to flag concrete
data issues the user should see BEFORE they click "Apply split".
"""

from __future__ import annotations

import pandas as pd

from agents.state import PipelineState
from utils.agent_utils import agent_error_handler
from utils.df_cache import get_cached_df


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic warning rules
# ─────────────────────────────────────────────────────────────────────────────

def _compute_split_warnings(
    df: pd.DataFrame,
    target: str,
    strategy: str,
    test_size: float,
    problem_type: str,
    datetime_column: str | None,
    group_column: str | None,
    imbalance_analysis: dict,
) -> list[str]:
    """Return a list of human-readable warning strings (may be empty)."""
    warnings: list[str] = []
    n = len(df)

    # ── 1. Small dataset ──────────────────────────────────────────────────────
    n_test = int(n * test_size)
    n_train = n - n_test
    if n < 200:
        warnings.append(
            f"Dataset is very small ({n} rows). Results may be highly variable — "
            "consider collecting more data or using cross-validation only."
        )
    elif n_test < 30:
        warnings.append(
            f"Test set will contain only {n_test} rows ({test_size:.0%} of {n}). "
            "Metrics computed on such a small test set may be unreliable."
        )
    if n_train < 50:
        warnings.append(
            f"Training set will contain only {n_train} rows. "
            "Most models need at least 50–100 training samples to fit meaningfully."
        )

    # ── 2. Imbalance vs. strategy mismatch ────────────────────────────────────
    severity = imbalance_analysis.get("severity", "balanced")
    ratio = imbalance_analysis.get("imbalance_ratio") or 1.0
    if problem_type == "classification" and severity in ("moderate", "severe"):
        if strategy not in ("stratified", "time_series"):
            warnings.append(
                f"Class imbalance is {severity} ({ratio:.1f}:1) but strategy is "
                f"'{strategy}'. Consider switching to 'stratified' to ensure the "
                "minority class is represented in both train and test sets."
            )
        # Check that minority class has enough test-set samples
        minority_pct = imbalance_analysis.get("minority_pct", 100.0)
        minority_test = int(n_test * minority_pct / 100)
        if minority_test < 10:
            warnings.append(
                f"Minority class ({minority_pct:.1f}% of data) will have roughly "
                f"{minority_test} samples in the test set — too few for reliable "
                "metric estimation. Consider reducing test_size or collecting more data."
            )

    # ── 3. Time-series strategy checks ───────────────────────────────────────
    if strategy == "time_series":
        if not datetime_column:
            # Check if there is any datetime-like column at all
            dt_candidates = [
                c for c in df.columns
                if c != target and (
                    pd.api.types.is_datetime64_any_dtype(df[c])
                    or any(kw in c.lower() for kw in ("date", "time", "year", "month", "day", "ts", "timestamp"))
                )
            ]
            if dt_candidates:
                warnings.append(
                    f"Time-series split selected but no datetime column specified. "
                    f"Possible candidates: {dt_candidates}. "
                    "Without a datetime column the split will fall back to row order."
                )
            else:
                warnings.append(
                    "Time-series split selected but no datetime column was specified "
                    "and none could be inferred from column names. "
                    "The split will use row order — ensure rows are already sorted by time."
                )
        else:
            col = df[datetime_column] if datetime_column in df.columns else None
            if col is not None and not pd.api.types.is_datetime64_any_dtype(col):
                # Try to see if it can be parsed
                try:
                    pd.to_datetime(col.dropna().iloc[:5])
                except Exception:
                    warnings.append(
                        f"Datetime column '{datetime_column}' does not appear to contain "
                        "parseable date/time values. Verify the column before applying the split."
                    )

    # ── 4. Group-based strategy checks ───────────────────────────────────────
    if strategy == "group_based":
        if not group_column:
            warnings.append(
                "Group-based split selected but no group column specified. "
                "The split will fall back to a random split without group separation."
            )
        else:
            if group_column in df.columns:
                n_groups = df[group_column].nunique()
                min_groups_needed = max(5, int(1 / test_size))
                if n_groups < min_groups_needed:
                    warnings.append(
                        f"Group column '{group_column}' has only {n_groups} unique groups. "
                        f"With test_size={test_size:.0%}, at least {min_groups_needed} groups "
                        "are recommended for a reliable group-based split."
                    )

    # ── 5. High null rate in target ───────────────────────────────────────────
    target_null_pct = float(df[target].isna().mean() * 100)
    if target_null_pct > 1:
        warnings.append(
            f"Target column '{target}' has {target_null_pct:.1f}% null values. "
            "Rows with null targets will be dropped before splitting, which may "
            "reduce your effective dataset size."
        )

    # ── 6. Stratified on regression ──────────────────────────────────────────
    if strategy == "stratified" and problem_type == "regression":
        warnings.append(
            "Stratified split is designed for classification. "
            "For regression, 'standard' or 'time_series' (if applicable) is recommended."
        )

    # ── 7. Stratified infeasible due to singleton classes ────────────────────
    if strategy == "stratified" and problem_type == "classification":
        target_counts = df[target].value_counts()
        min_count = int(target_counts.min())
        n_singleton = int((target_counts == 1).sum())
        if min_count < 2:
            warnings.append(
                f"Stratified split requires ≥2 samples per class, but {n_singleton} class(es) have "
                f"only 1 sample (e.g. {list(target_counts[target_counts == 1].index[:3])}). "
                "The split will automatically fall back to a standard random split."
            )

    return warnings


# ─────────────────────────────────────────────────────────────────────────────
# Agent entry point
# ─────────────────────────────────────────────────────────────────────────────

@agent_error_handler("Split Agent")
def split_agent(state: PipelineState) -> dict:
    strategy    = state.get("split_strategy", "standard")
    test_size   = float(state.get("test_size", 0.2) or 0.2)
    target      = state.get("target", "")
    prob_type   = state.get("problem_type", "classification")
    dt_col      = state.get("datetime_column")
    grp_col     = state.get("group_column")
    imbalance   = state.get("imbalance_analysis") or {}

    # Load the DataFrame to run data-driven checks
    try:
        df = get_cached_df(state, prefer_engineered=True)
        warnings = _compute_split_warnings(
            df=df,
            target=target,
            strategy=strategy,
            test_size=test_size,
            problem_type=prob_type,
            datetime_column=dt_col,
            group_column=grp_col,
            imbalance_analysis=imbalance,
        )
    except Exception as exc:
        # Non-fatal: if we can't load the df, pass through without warnings
        warnings = [f"Could not inspect DataFrame for split warnings: {exc}"]

    # Merge with any warnings already on state (set by EDA agent or elsewhere)
    existing_warnings = list(state.get("split_warnings") or [])
    # Deduplicate: only append new warning strings
    existing_set = set(existing_warnings)
    merged_warnings = existing_warnings + [w for w in warnings if w not in existing_set]

    n_rows = state.get("n_rows") or (len(df) if "df" in dir() else 0)

    split_analysis = {
        "strategy":         strategy,
        "test_size":        test_size,
        "n_rows":           n_rows,
        "n_train_est":      int(n_rows * (1 - test_size)) if n_rows else None,
        "n_test_est":       int(n_rows * test_size) if n_rows else None,
        "warnings":         merged_warnings,
        "datetime_column":  dt_col,
        "group_column":     grp_col,
        "problem_type":     prob_type,
        "imbalance_severity": imbalance.get("severity", "n/a"),
    }

    return {
        "split_strategy":  strategy,
        "split_rationale": state.get("split_rationale", f"Using {strategy} split."),
        "split_warnings":  merged_warnings,
        "test_size":       test_size,
        "datetime_column": dt_col,
        "group_column":    grp_col,
        "split_analysis":  split_analysis,
        "agent_messages": [
            f"[Split Agent] Strategy='{strategy}', test_size={test_size:.0%}, "
            f"{len(merged_warnings)} warning(s)."
            + (f" Warnings: {merged_warnings[0][:80]}…" if merged_warnings else "")
        ],
    }
