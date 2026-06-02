"""
agents/eda_agent.py — EDA Agent (v4 — Code-Execution Loop)

Architecture (Google Data Science Agent pattern):
  1. WRITE   — LLM writes Python EDA code (describe, correlations, skew,
               outlier detection, mutual info, imbalance analysis)
  2. EXECUTE — Code runs on the real DataFrame in a safe sandbox
  3. OBSERVE — stdout + result dict captured verbatim (real numbers, not estimates)
  4. FIX     — If code errors, traceback fed back to LLM for fix (up to 3 rounds)
  5. REASON  — LLM reads real execution output → preprocessing decisions + narrative

Replaces: Python computes stats → dump JSON → LLM guesses from numbers
"""

from __future__ import annotations
import json
import os
import re
from typing import Any

import pandas as pd

from agents.state import PipelineState
from utils.agent_utils import (
    agent_error_handler, call_llm_json, call_llm_text,
)
from utils.code_executor import run_code, ExecutionResult
from utils.df_cache import get_cached_df
from utils.logger import get_logger
from utils.ml_helpers import detect_identifier_like_columns, detect_target_derived_columns

log = get_logger(__name__)

MAX_CODE_FIX_ROUNDS = 3
MAX_OUTPUT_TO_LLM   = 6000


# ── Imbalance (pure Python — always reliable) ─────────────────────────────────

def compute_imbalance_analysis(df: pd.DataFrame, target: str, problem_type: str) -> dict:
    if problem_type != "classification":
        y = df[target].dropna()
        return {
            "problem_type": "regression",
            "target_mean": round(float(y.mean()), 4) if pd.api.types.is_numeric_dtype(y) else None,
            "target_std":  round(float(y.std()),  4) if pd.api.types.is_numeric_dtype(y) else None,
            "imbalance_ratio": None, "severity": "n/a",
        }
    y = df[target].dropna()
    counts = y.value_counts()
    n_classes = len(counts)
    total = len(y)
    class_dist = {
        str(cls): {"count": int(cnt), "pct": round(float(cnt / total * 100), 2)}
        for cls, cnt in counts.items()
    }
    if n_classes < 2:
        return {"n_classes": n_classes, "class_distribution": class_dist,
                "imbalance_ratio": None, "severity": "single_class"}
    min_count = int(counts.iloc[-1])
    ratio = round(int(counts.iloc[0]) / max(min_count, 1), 2)
    severity = ("severe" if ratio >= 10 else "moderate" if ratio >= 4
                else "mild" if ratio >= 1.5 else "balanced")
    # Stratified split requires at least 2 samples per class
    stratified_feasible = min_count >= 2
    return {
        "n_classes": n_classes, "class_distribution": class_dist,
        "imbalance_ratio": ratio, "severity": severity,
        "majority_class": str(counts.index[0]), "minority_class": str(counts.index[-1]),
        "minority_pct": round(min_count / total * 100, 2),
        "min_class_count": min_count,
        "stratified_feasible": stratified_feasible,
        "n_samples": total,
    }


def rule_based_imbalance_recommendations(imbalance: dict, problem_type: str) -> dict:
    if problem_type != "classification":
        return {"recommended_split": "standard", "split_rationale": "Standard random split.",
                "recommended_loss": "mse", "loss_rationale": "MSE is the standard regression loss.",
                "class_weight": None, "smote_recommended": False,
                "imbalance_handling_summary": "Regression — no imbalance handling needed."}
    severity           = imbalance.get("severity", "balanced")
    ratio              = imbalance.get("imbalance_ratio") or 1.0
    n_classes          = imbalance.get("n_classes", 2)
    min_class_count    = imbalance.get("min_class_count", 2)
    stratified_feasible = imbalance.get("stratified_feasible", True)

    # When stratified split is impossible (any class has < 2 members), use standard
    if not stratified_feasible:
        loss = ("focal_loss" if severity == "severe"
                else "weighted_cross_entropy" if severity in ("moderate", "mild")
                else "cross_entropy")
        cw   = "balanced" if severity != "balanced" else None
        return {
            "recommended_split": "standard",
            "split_rationale":   (
                f"Stratified split requires ≥2 samples per class, but {n_classes} unique classes exist "
                f"with some having only {min_class_count} sample(s). Using standard random split."
            ),
            "recommended_loss":  loss,
            "loss_rationale":    f"Class imbalance severity={severity} (ratio {ratio:.1f}:1) — {loss} recommended.",
            "class_weight":      cw,
            "smote_recommended": False,
            "imbalance_handling_summary": (
                f"{n_classes} classes, min_count={min_class_count}. "
                f"Standard split (stratified not feasible) + {loss}."
            ),
        }

    base = {"recommended_split": "stratified", "class_weight": None, "smote_recommended": False}
    if severity == "balanced":
        return {**base, "split_rationale": "Stratified preserves class proportions.",
                "recommended_loss": "cross_entropy",
                "loss_rationale": "Standard CE for balanced data.",
                "imbalance_handling_summary": "Balanced. Stratified + standard CE."}
    if severity == "mild":
        return {**base, "split_rationale": "Stratified ensures minority in both splits.",
                "recommended_loss": "weighted_cross_entropy", "class_weight": "balanced",
                "loss_rationale": f"Mild ({ratio:.1f}:1) — class_weight upweights minority.",
                "imbalance_handling_summary": f"Mild ({ratio:.1f}:1). Stratified + class_weight='balanced'."}
    if severity == "moderate":
        return {**base, "split_rationale": "Stratified critical — random risks no minority in test.",
                "recommended_loss": "weighted_cross_entropy", "class_weight": "balanced",
                "smote_recommended": True,
                "loss_rationale": f"Moderate ({ratio:.1f}:1) — weighted loss prevents majority bias.",
                "imbalance_handling_summary": f"Moderate ({ratio:.1f}:1). Stratified + class_weight + SMOTE."}
    return {**base, "split_rationale": "Severe — stratified mandatory.",
            "recommended_loss": "focal_loss", "class_weight": "balanced", "smote_recommended": True,
            "loss_rationale": f"Severe ({ratio:.1f}:1) — focal loss focuses on hard minority cases.",
            "imbalance_handling_summary": f"Severe ({ratio:.1f}:1). Stratified + focal + class_weight + SMOTE."}


# ── STEP 1: LLM writes EDA code ───────────────────────────────────────────────

_CODE_WRITER_SYSTEM = """\
You are a senior data scientist at Google writing Python EDA code that will be EXECUTED on a real DataFrame.

The DataFrame is in `df`. Target column name is in `target`. Problem type is in `problem_type`.
Write ALL findings into the `result` dict. Print a readable summary (stdout is captured).

Available imports: pandas (pd), numpy (np), scipy_stats (scipy.stats),
    mutual_info_classif, mutual_info_regression (from sklearn.feature_selection), math, statistics.

REQUIRED — compute ALL sections:

== SECTION 1: DATA OVERVIEW ==
- df.shape, dtypes, null counts + null_pct per column
- Duplicate row count
- Memory usage estimate

== SECTION 2: NUMERIC FEATURES ==
For every numeric column (excluding target):
  - mean, std, median, min, max, skew, kurtosis, % negative values, % zeros
  - Outlier count via IQR (values < Q1-1.5*IQR or > Q3+1.5*IQR)
  - Pearson r + p-value vs target (use scipy_stats.pearsonr if target numeric,
    scipy_stats.pointbiserialr if target binary categorical)
  - Flag: |skew|>1 (needs transform), std==0 (zero-variance), null_pct>20 (high-null)
  - Note if ALL values >= 0 (safe for log transform)

== SECTION 3: CATEGORICAL FEATURES ==
For every non-numeric column (excluding target):
  - cardinality (nunique), top 5 values + their counts, null_pct
  - Chi-squared stat + p-value vs target using pd.crosstab + scipy_stats.chi2_contingency
    (if regression: bin target into quartiles for chi-squared)

== SECTION 4: MUTUAL INFORMATION ==
- Compute MI of ALL features vs target (mutual_info_classif or mutual_info_regression)
- Sort descending; store top-20 as list of {"feature": ..., "mi_score": ...}

== SECTION 5: STATISTICAL TESTS ==
For top-10 numeric features (by |Pearson r|):
  - If binary classification: Welch t-test + Cohen's d between classes
    Cohen's d = (mean_class1 - mean_class0) / pooled_std
  - If multi-class: one-way ANOVA + eta-squared
  - If regression: already done via Pearson r above
Store results as {"feature": ..., "test": ..., "statistic": ..., "p_value": ..., "effect_size": ...}

== SECTION 6: CORRELATION STRUCTURE ==
- Pearson correlation matrix for numeric features (use df.corr())
- List pairs with |r| > 0.85 as potential multicollinearity issues
- Largest absolute pairwise correlations (top 10)

== SECTION 7: TARGET ANALYSIS ==
- Value counts / distribution statistics for target column
- For classification: class counts, imbalance ratio (max/min count), minority class pct
- For regression: mean, std, skew, kurtosis, % negative, histogram bin counts (10 bins)

== SECTION 8: DATA QUALITY FLAGS ==
- Zero-variance columns list
- High-null columns list (>20% null)
- High-cardinality categoricals (>50 unique values)
- Potential ID columns (unique_ratio > 0.95)
- Constant/near-constant columns (top value > 99% frequency)

SERIALISATION: All result values MUST be JSON-serialisable. Convert:
  numpy arrays → .tolist()
  numpy scalars → float() or int()
  NaN/Inf → use None or 0.0

FORBIDDEN: os, sys, subprocess, socket, requests, open(), exec(), eval(), __import__()
NUMPY COMPAT: NEVER use np.object, np.bool, np.int, np.float, np.complex, np.str.
Use Python builtins: object, bool, int, float. Use np.float64, np.int64 if needed.
COLUMN FILTERING: NEVER use list.remove() to exclude columns — it raises ValueError if the
item is absent. Always use list comprehension:
  feature_cols = [c for c in df.columns if c != target]

CRITICAL — COMMON CRASH FIXES (violating any of these causes the 3 rounds to fail):

1. pearsonr / pointbiserialr — arrays MUST have equal length.
   ALWAYS build a joint non-null mask; NEVER call .dropna() on each series independently:
     mask = df[col].notna() & df[target].notna()
     x = df.loc[mask, col].values
     y = df.loc[mask, target].values
     stat, pval = scipy_stats.pearsonr(x, y)

2. mutual_info_classif / mutual_info_regression — input X must be fully numeric, no NaNs.
   Label-encode every categorical column before building X; fill numeric NaNs with median:
     from sklearn.preprocessing import LabelEncoder
     X_mi = df[feature_cols].copy()
     for c in X_mi.columns:
         if X_mi[c].dtype == object or str(X_mi[c].dtype) == 'category':
             X_mi[c] = LabelEncoder().fit_transform(X_mi[c].astype(str))
         X_mi[c] = X_mi[c].fillna(X_mi[c].median() if pd.api.types.is_numeric_dtype(X_mi[c]) else 0)
     X_mi = X_mi.values

3. df.corr() — ALWAYS filter to numeric columns first; calling it on mixed-type DataFrames crashes:
     num_df = df.select_dtypes(include='number')
     corr_matrix = num_df.corr()

4. df[col].std() / df[col].mean() / df[col].skew() — raise ValueError on object/string columns.
   ALWAYS restrict aggregate stats to numeric columns only:
     zero_variance_cols = [c for c in df.select_dtypes(include='number').columns if df[c].std() == 0]
   For data-quality loops over ALL columns, guard with dtype check:
     for col in df.columns:
         if pd.api.types.is_numeric_dtype(df[col]):
             ... df[col].std() ...   # safe
         else:
             ... df[col].nunique() ...  # safe for categoricals

5. scipy.stats.ttest_ind with NaN — always drop NaN before t-tests:
     t_stat, p = scipy.stats.ttest_ind(class_0.dropna(), class_1.dropna(), equal_var=False)

Return ONLY valid Python code — no markdown fences, no explanations.
"""


def _build_code_prompt(df_info: str, target: str, problem_type: str,
                       col_descs: dict, prior_context: str) -> str:
    desc_lines = [f"  {c}: {v.get('meaning', '')}" for c, v in col_descs.items() if v.get("meaning")]
    desc = ("Column descriptions:\n" + "\n".join(desc_lines) + "\n\n") if desc_lines else ""
    fix  = (f"\nPREVIOUS ATTEMPT FAILED — fix this:\n{prior_context}\n") if prior_context else ""
    return (
        f"Dataset info:\n{df_info}\n\n"
        f"target='{target}', problem_type='{problem_type}'\n\n"
        + desc
        + "Write the EDA code now. Store everything in result{}.\n"
        + fix
    )


def _strip_fences(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text


# ── STEP 5: LLM reasons from output → decisions ───────────────────────────────

_REASONING_SYSTEM = """\
You are a senior data scientist at Google making preprocessing decisions for an ML pipeline.

You received the REAL output of Python EDA code executed on the actual dataset.
These are ACTUAL computed numbers — not estimates. Reference specific numbers in every rationale.

STRATEGIES: keep_as_is | drop | median_impute | mean_impute | knn_impute | mode_impute |
            winsorize | log_transform | label_encode | onehot_encode | standardize | robust_scale

DECISION RULES (use the ACTUAL numbers from execution output):
  drop:         std==0, OR >70% null, OR unique_ratio>0.95 (ID column), OR MI score=0.0, OR derived from target
  log_transform: |skew|>1.5 AND min>=0 (ALL positive — confirmed from output)
  winsorize:    |skew|>1.5 AND has negatives OR severe outliers (outlier_count > 5% of rows)
  knn_impute:   null_pct > 0 AND MI_score > 0.10 (feature is informative — worth preserving)
  median_impute: null_pct > 0 AND (|skew|>1 OR outlier_count>0) AND MI_score ≤ 0.10
  mean_impute:  null_pct > 0 AND |skew|≤1 AND MI_score ≤ 0.10
  mode_impute:  categorical with nulls
  onehot_encode: categorical AND cardinality ≤ 10
  label_encode: categorical AND cardinality > 10 AND cardinality ≤ 50
  drop:         categorical AND cardinality > 50 (too high for encoding) unless MI is high
  robust_scale: numeric, complete, with significant outliers (outlier_count > 3% of rows)
  standardize:  numeric, complete, low outliers, normal-ish distribution
  keep_as_is:   binary numeric (0/1), or no issues detected

BAD rationale:  "column has high skew"
GOOD rationale: "skew=3.42, min=0.0, all positive, outlier_count=12 → log_transform eliminates right tail"

STATISTICAL SIGNIFICANCE:
- Prefer keeping features with p_value < 0.05 AND |effect_size| > 0.1 over ones with high skew
- Features with MI=0.0 AND p_value > 0.5 AND no missing values → strong candidate for drop
- Flag features with |r| > 0.85 to another feature as multicollinearity risk

IMBALANCE recommendations for classification (use ACTUAL ratio from output):
  First check: is stratified split FEASIBLE? It requires ≥2 samples per class.
  If ANY class has < 2 samples OR n_classes > n_rows/5 → recommended_split = "standard"
  Otherwise use ratio-based rules:
  severe   (≥10:1):  focal_loss + stratified + class_weight=balanced + smote_recommended=true
  moderate (4-10:1): weighted_cross_entropy + stratified + class_weight=balanced + smote_recommended=true
  mild     (1.5-4:1): weighted_cross_entropy + stratified + class_weight=balanced
  balanced  (<1.5:1): cross_entropy + stratified

COLUMN KEEP/REMOVE: Use BOTH the computed EDA statistics AND the column descriptions from the ingest page.
  - Column descriptions reveal semantic meaning (e.g., "derived from target", "post-event measurement", "identifier")
  - If description says a column derives from or encodes the target → drop regardless of MI score
  - If description says it is a meaningful business predictor even with low MI → keep_as_is with note
  - Combine the WHY (description) with the WHAT (EDA numbers) in every rationale

Return ONLY valid JSON — no markdown, no code fences:
{
  "decisions": {
    "<col>": {
      "strategy": "<strategy>",
      "rationale": "<cite actual numbers: skew, null_pct, MI_score, p_value, effect_size>",
      "statistical_signal": "<strong|moderate|weak|none — based on MI + p-value>",
      "risk_flags": ["<multicollinearity|high_null|high_skew|high_cardinality|low_signal>"]
    }
  },
  "global_notes": "<3-4 sentences with actual stats: n_rows, n_features, null patterns, key correlations>",
  "eda_report": "<5-7 sentence narrative: most important findings, strongest predictors with effect sizes, data quality issues, recommended preprocessing rationale>",
  "multicollinearity_pairs": [{"col_a": "...", "col_b": "...", "r": 0.0}],
  "high_signal_features": ["<top features by MI or effect size>"],
  "low_signal_features": ["<features to potentially drop due to weak signal>"],
  "imbalance_recommendations": {
    "recommended_split": "stratified",
    "split_rationale": "<one sentence with actual class ratio>",
    "recommended_loss": "cross_entropy",
    "loss_rationale": "<one sentence citing actual imbalance ratio>",
    "class_weight": "balanced or null",
    "smote_recommended": false,
    "imbalance_handling_summary": "<2 sentences>"
  }
}
"""


def _build_reasoning_prompt(execution_output: str, target: str, problem_type: str,
                             col_descs: dict, imbalance_analysis: dict, rule_recs: dict,
                             target_derived_drops: dict, identifier_like_drops: dict,
                             columns: list) -> str:
    desc_lines = ([f"  Target '{target}': {col_descs.get(target,{}).get('meaning','')}"]
                  + [f"  {c}: {v.get('meaning','')}" for c, v in col_descs.items()
                     if c != target and v.get("meaning")])
    desc = ("Column descriptions:\n" + "\n".join(desc_lines) + "\n\n") if col_descs else ""

    pre_dropped = {**target_derived_drops, **identifier_like_drops}
    pre_drop_str = (
        "Already dropped (do NOT include in decisions):\n"
        + "\n".join(f"  {c}: {r}" for c, r in pre_dropped.items()) + "\n\n"
    ) if pre_dropped else ""

    remaining = [c for c in columns if c != target and c not in pre_dropped]

    return (
        f"target='{target}', problem_type={problem_type}\n\n"
        + desc + pre_drop_str
        + f"Columns needing decisions: {remaining}\n\n"
        + f"Imbalance (computed):\n{json.dumps(imbalance_analysis, indent=2)}\n\n"
        + f"Rule-based baseline (refine with real data):\n{json.dumps(rule_recs, indent=2)}\n\n"
        + "=== REAL EXECUTION OUTPUT ===\n"
        + execution_output[:MAX_OUTPUT_TO_LLM]
        + ("\n[truncated]" if len(execution_output) > MAX_OUTPUT_TO_LLM else "")
    )


# ── Rule-based fallback ────────────────────────────────────────────────────────

def _rule_fallback(df: pd.DataFrame, target: str,
                   td_drops: dict, id_drops: dict) -> dict:
    decisions = {}
    for col in df.columns:
        if col == target:
            continue
        if col in td_drops:
            decisions[col] = {"strategy": "drop", "rationale": td_drops[col]}; continue
        if col in id_drops:
            decisions[col] = {"strategy": "drop", "rationale": id_drops[col]}; continue
        s        = df[col]
        null_pct = float(s.isna().mean() * 100)
        if null_pct > 70 or (pd.api.types.is_numeric_dtype(s) and float(s.std()) == 0):
            decisions[col] = {"strategy": "drop", "rationale": f"rule: {null_pct:.0f}% null or zero-var"}
        elif pd.api.types.is_numeric_dtype(s):
            skew = abs(float(s.skew()))
            if null_pct > 0:
                decisions[col] = {"strategy": "median_impute" if skew > 1 else "mean_impute",
                                  "rationale": f"rule: {null_pct:.0f}% null, skew={skew:.2f}"}
            elif skew > 1:
                decisions[col] = {"strategy": "log_transform" if float(s.min()) >= 0 else "winsorize",
                                  "rationale": f"rule: skew={skew:.2f}"}
            else:
                decisions[col] = {"strategy": "standardize", "rationale": "rule: complete numeric"}
        else:
            u = int(s.nunique())
            decisions[col] = {"strategy": "onehot_encode" if u <= 10 else "label_encode",
                              "rationale": f"rule: categorical, cardinality={u}"}
    return decisions


# ── Main agent ─────────────────────────────────────────────────────────────────

@agent_error_handler("EDA Agent")
def eda_agent(state: PipelineState) -> dict:
    log.info("EDA agent v4 started (code-execution loop)",
             extra={"target": state.get("target"), "problem_type": state.get("problem_type")})

    api_key      = state.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
    model        = os.getenv("EDA_MODEL") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    df           = get_cached_df(state)
    target       = state["target"]
    problem_type = state["problem_type"]
    col_descs    = state.get("column_descriptions") or {}
    columns      = list(df.columns)

    td_drops  = detect_target_derived_columns(df, target)
    id_drops  = detect_identifier_like_columns(df, target)
    imbalance = compute_imbalance_analysis(df, target, problem_type)
    rule_recs = rule_based_imbalance_recommendations(imbalance, problem_type)

    log.info("Imbalance computed", extra={
        "severity": imbalance.get("severity"), "ratio": imbalance.get("imbalance_ratio")})

    # ── STEP 1 + 2 + 3/4: Code-write → execute → observe/fix loop ────────────
    df_info = (
        f"Shape: {df.shape[0]} rows x {df.shape[1]} cols\n"
        f"Columns: {list(df.columns)}\n"
        f"Dtypes:\n{df.dtypes.to_string()}\n"
        f"Null counts:\n{df.isnull().sum().to_string()}"
    )

    exec_result: ExecutionResult | None = None
    execution_log: list[dict]            = []
    prior_context                         = ""

    for round_num in range(MAX_CODE_FIX_ROUNDS):
        log.info(f"Code-gen round {round_num + 1}/{MAX_CODE_FIX_ROUNDS}")

        code_text, llm_err = call_llm_text(
            api_key=api_key, model_name=model,
            system_prompt=_CODE_WRITER_SYSTEM,
            user_content=_build_code_prompt(df_info, target, problem_type, col_descs, prior_context),
            temperature=0.1, max_tokens=2500,
        )

        if code_text is None:
            execution_log.append({"round": round_num + 1, "status": "llm_error", "error": str(llm_err)})
            log.warning(f"Code-gen LLM failed: {llm_err}")
            break

        code = _strip_fences(code_text)
        exec_result = run_code(code=code, df=df,
                               extra_vars={"target": target, "problem_type": problem_type})

        execution_log.append({
            "round":       round_num + 1,
            "status":      "success" if exec_result.success else "error",
            "code_len":    len(code),
            "stdout_len":  len(exec_result.stdout),
            "result_keys": list(exec_result.result.keys()) if exec_result.success else [],
            "error":       exec_result.error if not exec_result.success else None,
        })

        if exec_result.success:
            log.info(f"Execution OK — result keys: {list(exec_result.result.keys())}")
            break

        # Build fix context for next round
        log.warning(f"Execution failed round {round_num + 1}: {(exec_result.error or '')[:150]}")
        prior_context = (
            f"Round {round_num + 1} FAILED.\nCode:\n{code}\n\n"
            f"Error:\n{exec_result.error}\n"
            f"Stdout before error:\n{exec_result.stdout[:400]}\n"
            f"Fix all errors. Ensure result values are JSON-serialisable."
        )

    # ── STEP 5: Reason from real output → decisions ───────────────────────────
    if exec_result and exec_result.success:
        execution_output = exec_result.to_prompt_str()
    else:
        log.warning("All code-execution rounds failed — using basic stats")
        execution_output = (
            f"Execution failed after {MAX_CODE_FIX_ROUNDS} rounds.\n"
            f"Basic fallback stats:\n"
            f"Shape: {df.shape}\n"
            f"Nulls:\n{df.isnull().sum().to_string()}\n"
            f"Dtypes:\n{df.dtypes.to_string()}\n"
            f"Describe:\n{df.describe().to_string()}"
        )

    result, reasoning_err = call_llm_json(
        api_key=api_key, model_name=model,
        system_prompt=_REASONING_SYSTEM,
        user_content=_build_reasoning_prompt(
            execution_output, target, problem_type, col_descs,
            imbalance, rule_recs, td_drops, id_drops, columns,
        ),
        temperature=0.1, max_tokens=3500,
    )

    # ── Full fallback if reasoning LLM fails ──────────────────────────────────
    if result is None:
        log.error(f"Reasoning LLM failed: {reasoning_err}")
        fb = _rule_fallback(df, target, td_drops, id_drops)
        return {
            "column_meta": [{"name": c, "dtype": str(df[c].dtype)} for c in df.columns if c != target], "preprocessing_decisions": fb,
            "global_notes": "", "eda_report": f"Fallback (LLM error): {reasoning_err}",
            "eda_analysis": {"n_columns_analysed": len(columns), "n_decisions": len(fb),
                             "fallback": True, "execution_log": execution_log,
                             "imbalance_analysis": imbalance,
                             "imbalance_recommendations": rule_recs},
            "imbalance_analysis": imbalance, "imbalance_recommendations": rule_recs,
            "split_strategy": rule_recs["recommended_split"],
            "split_rationale": rule_recs["split_rationale"],
            "eda_execution_log": execution_log,
            "agent_messages": [f"[EDA Agent v4] LLM error, rule-based fallback: {reasoning_err}"],
        }

    # ── Merge with deterministic drops ────────────────────────────────────────
    decisions: dict = result.get("decisions", {})
    decisions.pop(target, None)
    for col, rat in td_drops.items():
        decisions[col] = {"strategy": "drop", "rationale": rat}
    for col, rat in id_drops.items():
        decisions[col] = {"strategy": "drop", "rationale": rat}
    # Fill any gaps with rule-based
    fb_all = _rule_fallback(df, target, {}, {})
    for col in columns:
        if col != target and col not in decisions and col in fb_all:
            decisions[col] = {**fb_all[col], "rationale": "[rule-gap] " + fb_all[col]["rationale"]}

    llm_recs    = result.get("imbalance_recommendations") or {}
    merged_recs = {**rule_recs, **{k: v for k, v in llm_recs.items() if v is not None}}

    num_cols = [c for c in columns if pd.api.types.is_numeric_dtype(df[c]) and c != target]
    cat_cols = [c for c in columns if not pd.api.types.is_numeric_dtype(df[c]) and c != target]

    eda_analysis = {
        "n_columns_analysed":  len(columns),
        "n_decisions":         len(decisions),
        "global_notes":        result.get("global_notes", ""),
        "eda_report":          result.get("eda_report", ""),
        "numeric_columns":     num_cols,
        "categorical_columns": cat_cols,
        "high_null_columns":   [c for c in columns if float(df[c].isna().mean() * 100) > 20],
        "zero_variance_cols":  [c for c in num_cols if df[c].std() == 0],
        "high_skew_columns":   [c for c in num_cols if abs(float(df[c].skew())) > 1],
        "target_derived_drop_columns":  list(td_drops.keys()),
        "identifier_like_drop_columns": list(id_drops.keys()),
        "decisions_summary":   {col: d.get("strategy") for col, d in decisions.items()},
        "decisions_full":      decisions,
        "high_signal_features":     result.get("high_signal_features", []),
        "low_signal_features":      result.get("low_signal_features", []),
        "multicollinearity_pairs":  result.get("multicollinearity_pairs", []),
        "imbalance_analysis":  imbalance,
        "imbalance_recommendations": merged_recs,
        # Transparency: code-execution loop metadata
        "code_execution_rounds":  len(execution_log),
        "code_execution_success": exec_result.success if exec_result else False,
        "execution_log":          execution_log,
    }

    sev = imbalance.get("severity", "balanced")
    imb_msg = (
        f"Imbalance: {sev} (ratio {imbalance.get('imbalance_ratio','n/a')}:1). "
        f"Split: {merged_recs['recommended_split']}. Loss: {merged_recs['recommended_loss']}."
        if problem_type == "classification" else ""
    )

    return {
        "column_meta":               [{"name": c, "dtype": str(df[c].dtype)} for c in df.columns if c != target],
        "preprocessing_decisions":   decisions,
        "global_notes":              result.get("global_notes", ""),
        "eda_report":                result.get("eda_report", ""),
        "eda_analysis":              eda_analysis,
        "imbalance_analysis":        imbalance,
        "imbalance_recommendations": merged_recs,
        "split_strategy":   merged_recs.get("recommended_split", "stratified"),
        "split_rationale":  merged_recs.get("split_rationale", ""),
        "eda_execution_log": execution_log,
        "eda_code_output":   (exec_result.to_prompt_str() if exec_result else "")[:4000],
        "agent_messages": [
            f"[EDA Agent v4] Code-execution loop: {len(execution_log)} round(s), "
            f"{'success' if (exec_result and exec_result.success) else 'fell back to basic stats'}. "
            f"Decisions: {len(decisions)}. {imb_msg}"
        ],
    }
