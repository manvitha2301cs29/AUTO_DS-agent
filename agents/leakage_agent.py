"""
agents/leakage_agent.py — Leakage Detection Agent

Detects three categories of data leakage before model training:
  1. Target leakage   — features with suspiciously high correlation/mutual-info with target
  2. Time leakage     — datetime features used in a non-time-series context
  3. ID leakage       — high-cardinality identifier columns that should be dropped

Hybrid rule-based + LLM approach:
  - Rule-based scoring runs first (fast, deterministic, no API cost)
  - LLM reviews flagged columns and writes a human-readable risk report

Results written to:
  state["leakage_report"]          — full structured report
  state["preprocessing_decisions"] — dropped columns added with strategy="drop"
"""

from __future__ import annotations
import json
import os
import re
from typing import Any

import numpy as np
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from agents.state import PipelineState
from utils.agent_utils import agent_error_handler, call_llm_json, call_llm_text
from utils.code_executor import run_code, ExecutionResult
from utils.logger import get_logger

log = get_logger(__name__)
from utils.ml_helpers import detect_target_derived_columns
from utils.serialization import b64_to_df
from utils.df_cache import get_cached_df


# ─────────────────────────────────────────────────────────────────────────────
# Rule-based scorers
# ─────────────────────────────────────────────────────────────────────────────

def _target_leakage_scores(df: pd.DataFrame, target: str, problem_type: str) -> dict[str, float]:
    """Return leakage risk score [0, 1] per non-target column."""
    scores: dict[str, float] = {}
    y = df[target]

    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        score = 0.0

        # Pearson correlation (numeric only)
        if pd.api.types.is_numeric_dtype(s) and pd.api.types.is_numeric_dtype(y):
            try:
                corr = abs(float(s.corr(y)))
                if not np.isnan(corr):
                    score = max(score, corr)
            except Exception:
                pass

        # Mutual information
        try:
            from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
            s_filled = s.fillna(
                s.median() if pd.api.types.is_numeric_dtype(s) else s.mode().iloc[0]
            )
            if not pd.api.types.is_numeric_dtype(s_filled):
                s_filled = s_filled.astype("category").cat.codes
            X_tmp = s_filled.values.reshape(-1, 1)
            if problem_type == "classification":
                y_enc = y.astype("category").cat.codes if not pd.api.types.is_numeric_dtype(y) else y
                mi = mutual_info_classif(X_tmp, y_enc.values, random_state=42)[0]
            else:
                mi = mutual_info_regression(X_tmp, y.values, random_state=42)[0]
            mi_norm = min(1.0, mi / (np.log(df[target].nunique() + 1) + 1e-9))
            score = max(score, mi_norm)
        except Exception as _silent_exc:
            log.warning("Silenced exception", extra={"error": str(_silent_exc)})

        scores[col] = round(score, 4)
    return scores


def _id_leakage_flags(df: pd.DataFrame, target: str) -> dict[str, bool]:
    """Flag high-cardinality identifier columns."""
    flags: dict[str, bool] = {}
    n = len(df)
    id_keywords = {"id", "uuid", "key", "index", "rownum", "record", "pk", "uid"}
    for col in df.columns:
        if col == target:
            continue
        unique_ratio = df[col].nunique() / max(n, 1)
        name_lower = col.lower().replace("_", "").replace("-", "")
        name_hint = any(kw in name_lower for kw in id_keywords)
        flags[col] = unique_ratio > 0.95 or (unique_ratio > 0.80 and name_hint)
    return flags


def _time_leakage_flags(df: pd.DataFrame, target: str, split_strategy: str) -> dict[str, str]:
    """Flag datetime columns that may leak temporal information."""
    flags: dict[str, str] = {}
    if split_strategy == "time_series":
        return flags
    dt_keywords = {"date", "time", "ts", "timestamp", "created", "updated", "modified"}
    for col in df.columns:
        if col == target:
            continue
        is_datetime = pd.api.types.is_datetime64_any_dtype(df[col])
        name_lower = col.lower().replace("_", "").replace("-", "")
        name_hint = any(kw in name_lower for kw in dt_keywords)
        if is_datetime:
            flags[col] = "datetime dtype — may encode future information if not split temporally"
        elif name_hint and df[col].dtype in ("object",):
            flags[col] = "name suggests timestamp — verify it does not encode post-event data"
    return flags


# ─────────────────────────────────────────────────────────────────────────────
# LLM prompt
# ─────────────────────────────────────────────────────────────────────────────

# ── Code-writer prompt: LLM writes leakage detection code ────────────────────
_LEAKAGE_CODE_SYSTEM = """You are a data scientist writing Python leakage detection code to run on a real DataFrame.

The DataFrame is available as `df`. Target column is in `target`. Problem type in `problem_type`.
Store ALL findings in the `result` dict. Available: pandas (pd), numpy (np), scipy_stats.

COMPUTE ALL of the following:
1. Pearson correlation of every numeric column with target (if target numeric)
   OR point-biserial correlation (if target binary classification)
   OR ANOVA F-stat per class (if target multiclass)
2. Cramers V for categorical columns vs categorical target
3. For each column: null_pct, unique_ratio (nunique/nrows), dtype
4. Flag high-cardinality columns: unique_ratio > 0.9 (likely IDs)
5. Flag columns with correlation/association > 0.7 with target (high leakage risk)
6. Flag columns with 0.4–0.7 correlation (medium risk)
7. Detect any column that is a simple mathematical transform of another column
   (e.g. col_a / col_b where col_b == target, or target * constant)
8. For time columns (datetime dtype or name contains date/time/year): flag as time-risk

Print a clear summary per column. Store findings in result dict with these keys:
  result["correlation_with_target"] = {col: float_or_none}
  result["high_risk_cols"] = [col_names with corr >= 0.7]
  result["medium_risk_cols"] = [col_names with 0.4 <= corr < 0.7]
  result["id_like_cols"] = [col_names where unique_ratio > 0.9]
  result["time_risk_cols"] = [col_names that are datetime or named date/time/year]
  result["col_stats"] = {col: {null_pct, unique_ratio, dtype, corr}}

All result values must be JSON-serialisable (use float(), int(), .tolist()).
FORBIDDEN: os, sys, subprocess, open(), exec(), eval(), __import__()
COLUMN FILTERING: NEVER use list.remove() to exclude columns — it raises ValueError if the
item is absent. Always use list comprehension:
  feature_cols = [c for c in df.columns if c != target]
Return ONLY Python code — no markdown fences, no explanations.
"""


_LEAKAGE_REASONING_SYSTEM = """You are a data-leakage expert reviewing an automated ML pipeline.

You have three sources of truth — use ALL THREE together for every column decision:
1. REAL computed leakage statistics (actual correlation values, unique ratios, association scores)
2. Human-written column descriptions from the ingest page (semantic meaning of each column)
3. EDA agent analysis from the EDA page (preprocessing decisions, signal strength, global notes)

SEMANTIC LEAKAGE EXAMPLES:
- "yield per hectare" leaks "production in tons" — yield = production / area (mathematical derivation)
- "daily revenue" leaks "monthly revenue target" — one aggregates into the other
- "test score" leaks "pass/fail" — label is derived from score
- "end_date" leaks duration-to-event — encodes the event itself

RULES:
1. HIGH-risk (corr >= 0.7): is this legitimate strong predictor or causal leakage?
   Reference the ACTUAL correlation value AND the description AND EDA signal rating.
2. MEDIUM-risk (0.4-0.7): does description reveal semantic link (derivation, aggregation)?
3. ANY column: if description says it derives from / encodes the target → drop regardless of score.
4. ID-like (unique_ratio > 0.9): drop unless description says it is a meaningful categorical.
5. Time-risk: keep only if description confirms it is a pre-event predictor.
6. If EDA agent already flagged a column as low-signal (MI=0) AND description has no clear business meaning → drop.
7. If EDA agent flagged a column as high-signal AND description confirms it is a valid pre-event predictor → keep.

Return ONLY valid JSON — no markdown:
{
  "column_verdicts": {
    "<col>": {
      "verdict": "drop|keep",
      "reason": "<one sentence citing actual corr value AND description meaning AND EDA finding>"
    }
  },
  "leakage_summary": "<2-3 sentence summary citing real numbers and description insights>",
  "overall_risk": "low|medium|high",
  "semantic_leakage_found": true or false
}
"""


def _strip_fences(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text


# ─────────────────────────────────────────────────────────────────────────────
# Agent entry point
# ─────────────────────────────────────────────────────────────────────────────

@agent_error_handler("Leakage Agent")
def leakage_agent(state: PipelineState) -> dict:
    log.info("Leakage agent v2 started (code-execution loop)",
             extra={"target": state.get("target")})
    api_key        = state.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
    model          = os.getenv("LEAKAGE_MODEL") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    df             = get_cached_df(state, prefer_engineered=True)
    target         = state["target"]
    problem_type   = state["problem_type"]
    split_strategy = state.get("split_strategy", "standard")
    col_descs      = state.get("column_descriptions") or {}
    eda_analysis   = state.get("eda_analysis") or {}

    # Always-reliable deterministic checks
    target_derived = detect_target_derived_columns(df, target)
    id_flags       = _id_leakage_flags(df, target)
    time_flags     = _time_leakage_flags(df, target, split_strategy)

    # ── STEP 1+2+3/4: LLM writes leakage code → execute → fix if needed ──────
    df_info = (
        f"Shape: {df.shape[0]} rows x {df.shape[1]} cols\n"
        f"Columns: {list(df.columns)}\n"
        f"Dtypes:\n{df.dtypes.to_string()}\n"
        f"Null counts:\n{df.isnull().sum().to_string()}"
    )
    col_desc_lines = [
        f"  {c}: {v.get('meaning', '')}" for c, v in col_descs.items() if v.get("meaning")
    ]
    desc_block = ("Column descriptions:\n" + "\n".join(col_desc_lines) + "\n\n") if col_desc_lines else ""

    code_user_prompt = (
        f"Dataset info:\n{df_info}\n\n"
        f"target='{target}', problem_type='{problem_type}'\n\n"
        + desc_block
        + "Write leakage detection code now. Store all findings in result{}."
    )

    exec_result: ExecutionResult | None = None
    execution_log: list[dict]           = []
    prior_context                        = ""

    for round_num in range(3):
        log.info(f"Leakage code-gen round {round_num + 1}/3")

        fix_section = (f"\nPREVIOUS ATTEMPT FAILED:\n{prior_context}\nFix all errors." 
                       if prior_context else "")
        code_text, llm_err = call_llm_text(
            api_key=api_key, model_name=model,
            system_prompt=_LEAKAGE_CODE_SYSTEM,
            user_content=code_user_prompt + fix_section,
            temperature=0.1, max_tokens=2000,
        )

        if code_text is None:
            execution_log.append({"round": round_num + 1, "status": "llm_error", "error": str(llm_err)})
            break

        code = _strip_fences(code_text)
        exec_result = run_code(code=code, df=df,
                               extra_vars={"target": target, "problem_type": problem_type})

        execution_log.append({
            "round":       round_num + 1,
            "status":      "success" if exec_result.success else "error",
            "result_keys": list(exec_result.result.keys()) if exec_result.success else [],
            "error":       exec_result.error if not exec_result.success else None,
        })

        if exec_result.success:
            log.info(f"Leakage code OK — result keys: {list(exec_result.result.keys())}")
            break

        prior_context = (
            f"Code:\n{code}\n\nError:\n{exec_result.error}\n"
            f"Stdout:\n{exec_result.stdout[:300]}"
        )

    # ── STEP 5: Build reasoning payload from real computed results ────────────
    if exec_result and exec_result.success:
        computed_output = exec_result.to_prompt_str()
        computed = exec_result.result

        # Merge computed risk with deterministic checks
        high_risk_computed   = set(computed.get("high_risk_cols", []))
        medium_risk_computed = set(computed.get("medium_risk_cols", []))
        id_like_computed     = set(computed.get("id_like_cols", []))
        time_risk_computed   = set(computed.get("time_risk_cols", []))
    else:
        log.warning("Leakage code execution failed — falling back to rule-based scores")
        computed_output = "Code execution failed. Using rule-based statistics:\n"
        rule_scores = _target_leakage_scores(df, target, problem_type)
        computed_output += "\n".join(f"  {c}: {v:.3f}" for c, v in rule_scores.items())
        high_risk_computed   = {c for c, s in rule_scores.items() if s >= 0.7}
        medium_risk_computed = {c for c, s in rule_scores.items() if 0.4 <= s < 0.7}
        id_like_computed     = {c for c, v in id_flags.items() if v}
        time_risk_computed   = set(time_flags.keys())

    # Add deterministic catches to risk sets
    for col in target_derived:
        high_risk_computed.add(col)
    for col, v in id_flags.items():
        if v:
            id_like_computed.add(col)
    time_risk_computed.update(time_flags.keys())

    # Semantic suspects from descriptions
    semantic_suspects: set[str] = set()
    if col_descs:
        target_words = set(target.lower().replace("_", " ").split())
        for col in df.columns:
            if col == target:
                continue
            meaning = col_descs.get(col, {}).get("meaning", "").lower()
            if meaning and target_words & set(meaning.split()) and col not in high_risk_computed:
                semantic_suspects.add(col)

    all_flagged = high_risk_computed | medium_risk_computed | id_like_computed | time_risk_computed | semantic_suspects

    # Build descriptions summary for reasoning LLM
    col_descriptions_for_llm = {
        col: col_descs.get(col, {}).get("meaning", "No description provided.")
        for col in df.columns if col != target
    }
    target_description = col_descs.get(target, {}).get("meaning", "No description provided.")

    # EDA analysis context: preprocessing decisions + global notes from EDA agent
    eda_context = ""
    if eda_analysis:
        eda_decisions_summary = eda_analysis.get("decisions_summary") or {}
        eda_global_notes      = eda_analysis.get("global_notes", "")
        eda_high_signal       = eda_analysis.get("high_signal_features") or []
        eda_low_signal        = eda_analysis.get("low_signal_features") or []
        eda_mc_pairs          = eda_analysis.get("multicollinearity_pairs") or []
        eda_context = (
            "\n=== EDA AGENT ANALYSIS (from ingest + EDA page) ===\n"
            + (f"Global notes: {eda_global_notes}\n" if eda_global_notes else "")
            + (f"EDA preprocessing decisions: {json.dumps(eda_decisions_summary)}\n" if eda_decisions_summary else "")
            + (f"High-signal features (keep): {eda_high_signal}\n" if eda_high_signal else "")
            + (f"Low-signal features (drop candidates): {eda_low_signal}\n" if eda_low_signal else "")
            + (f"Multicollinearity pairs: {eda_mc_pairs[:5]}\n" if eda_mc_pairs else "")
        )

    reasoning_payload = (
        f"target='{target}' — {target_description}\n"
        f"problem_type={problem_type}, n_rows={len(df)}\n\n"
        f"Column descriptions (from ingest page):\n"
        + "\n".join(f"  {c}: {d}" for c, d in col_descriptions_for_llm.items())
        + f"\n\nSemantic suspects (description overlaps with target): {list(semantic_suspects)}\n"
        + f"Target-derived (rule-based certain drops): {list(target_derived.keys())}\n"
        + eda_context
        + "\n=== REAL COMPUTED LEAKAGE STATISTICS ===\n"
        + computed_output[:5000]
    )

    llm_verdicts: dict[str, dict] = {}
    leakage_summary = "No significant leakage detected."
    overall_risk = "low"
    semantic_leakage_found = False

    if all_flagged:
        _result, _llm_err = call_llm_json(
            api_key=api_key, model_name=model,
            system_prompt=_LEAKAGE_REASONING_SYSTEM,
            user_content=reasoning_payload,
            temperature=0.1, max_tokens=1500,
        )
        if _result is not None:
            llm_verdicts           = _result.get("column_verdicts", {})
            leakage_summary        = _result.get("leakage_summary", leakage_summary)
            overall_risk           = _result.get("overall_risk", "medium")
            semantic_leakage_found = _result.get("semantic_leakage_found", False)
        else:
            leakage_summary = f"LLM reasoning failed: {_llm_err}. Conservative rules applied."
            overall_risk = "medium"
            for c in high_risk_computed:
                llm_verdicts[c] = {"verdict": "drop", "reason": "High correlation (rule fallback)"}
            for c in id_like_computed:
                llm_verdicts[c] = {"verdict": "drop", "reason": "High-cardinality ID column"}

    # Always drop target-derived
    for col, reason in target_derived.items():
        llm_verdicts[col] = {"verdict": "drop", "reason": reason}
        overall_risk = "high"

    # Apply verdicts to preprocessing_decisions
    existing_decisions: dict = dict(state.get("preprocessing_decisions") or {})
    dropped_by_leakage: list[str] = []

    for col, verdict_info in llm_verdicts.items():
        if verdict_info.get("verdict") == "drop":
            prior = existing_decisions.get(col, {}) if isinstance(existing_decisions.get(col), dict) else {}
            existing_decisions[col] = {
                "strategy":           "drop",
                "rationale":          f"[Leakage Agent] {verdict_info.get('reason', 'leakage detected')}",
                "previous_strategy":  prior.get("strategy", "keep_as_is"),
                "previous_rationale": prior.get("rationale", ""),
            }
            dropped_by_leakage.append(col)

    for c in id_like_computed:
        if c not in llm_verdicts:
            prior = existing_decisions.get(c, {}) if isinstance(existing_decisions.get(c), dict) else {}
            existing_decisions[c] = {
                "strategy":           "drop",
                "rationale":          "[Leakage Agent] High-cardinality identifier column",
                "previous_strategy":  prior.get("strategy", "keep_as_is"),
                "previous_rationale": prior.get("rationale", ""),
            }
            dropped_by_leakage.append(c)

    leakage_report = {
        "overall_risk":           overall_risk,
        "leakage_summary":        leakage_summary,
        "semantic_leakage_found": semantic_leakage_found,
        "semantic_suspects":      list(semantic_suspects),
        "high_risk_columns":      list(high_risk_computed),
        "medium_risk_columns":    list(medium_risk_computed),
        "target_derived_columns": list(target_derived.keys()),
        "id_risk_columns":        list(id_like_computed),
        "time_risk_columns":      list(time_risk_computed),
        "dropped_by_leakage":     dropped_by_leakage,
        "llm_verdicts":           llm_verdicts,
        "n_flagged":              len(all_flagged),
        "n_dropped":              len(dropped_by_leakage),
        "descriptions_used":      bool(col_descs),
        "execution_log":          execution_log,
        "code_execution_success": exec_result.success if exec_result else False,
    }

    return {
        "leakage_report":          leakage_report,
        "preprocessing_decisions": existing_decisions,
        "agent_messages": [
            f"[Leakage Agent v2] Code-exec: {len(execution_log)} round(s), "
            f"{'success' if (exec_result and exec_result.success) else 'rule fallback'}. "
            f"Risk: {overall_risk}. Flagged {len(all_flagged)}, dropped {len(dropped_by_leakage)}."
        ],
    }
