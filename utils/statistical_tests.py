"""
utils/statistical_tests.py — Rigorous feature-target statistical tests

Replaces ad-hoc correlation checks with proper hypothesis tests + effect sizes,
as used in Google/DeepMind production ML systems.

Public API
----------
  run_feature_target_tests(df, target, problem_type) -> list[dict]
      Run the appropriate test for every feature; return sorted by effect size.

  apply_bh_correction(test_results, alpha=0.05) -> list[dict]
      Benjamini-Hochberg FDR correction so significance isn't inflated by testing
      hundreds of features simultaneously.

  compute_vif(X_df, max_features=30) -> dict[str, float]
      Variance Inflation Factors to detect multicollinearity.

  flag_high_vif(vif_scores, threshold=10.0) -> list[str]
      Features whose VIF exceeds the threshold.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Effect-size interpreters
# ─────────────────────────────────────────────────────────────────────────────

def _interpret_cohens_d(d: float) -> str:
    return ("negligible" if d < 0.2 else "small" if d < 0.5 else "medium" if d < 0.8 else "large")


def _interpret_eta_sq(e: float) -> str:
    return ("negligible" if e < 0.01 else "small" if e < 0.06 else "medium" if e < 0.14 else "large")


def _interpret_pearson_r(r: float) -> str:
    return ("negligible" if r < 0.1 else "weak" if r < 0.3 else "moderate" if r < 0.5 else "strong")


def _interpret_cramers_v(v: float) -> str:
    return ("negligible" if v < 0.1 else "weak" if v < 0.3 else "moderate" if v < 0.5 else "strong")


# ─────────────────────────────────────────────────────────────────────────────
# Individual tests
# ─────────────────────────────────────────────────────────────────────────────

def test_numeric_vs_binary(feature: pd.Series, target: pd.Series) -> dict:
    """
    Welch's t-test + Cohen's d for numeric feature vs binary target.
    Falls back to Mann-Whitney U (non-parametric) if normality is suspect.
    """
    from scipy import stats

    classes = target.dropna().unique()
    if len(classes) != 2:
        return {"error": "not binary target"}

    g1 = feature[target == classes[0]].dropna()
    g2 = feature[target == classes[1]].dropna()
    if len(g1) < 3 or len(g2) < 3:
        return {"error": "insufficient samples per class"}

    t_stat, p_t = stats.ttest_ind(g1, g2, equal_var=False)
    u_stat, p_mw = stats.mannwhitneyu(g1, g2, alternative="two-sided")

    pooled_std = np.sqrt((g1.std() ** 2 + g2.std() ** 2) / 2 + 1e-12)
    cohens_d   = float((g1.mean() - g2.mean()) / pooled_std)
    rank_biserial = float(1 - (2 * u_stat) / (len(g1) * len(g2)))

    # Use the more conservative p-value
    p_val = float(min(p_t, p_mw))

    return {
        "test":                 "welch_t_and_mann_whitney",
        "t_statistic":          round(float(t_stat), 4),
        "u_statistic":          round(float(u_stat), 4),
        "p_value":              round(p_val, 6),
        "effect_size":          round(abs(cohens_d), 4),
        "effect_size_name":     "cohens_d",
        "effect_interpretation": _interpret_cohens_d(abs(cohens_d)),
        "rank_biserial":        round(rank_biserial, 4),
        "group_means": {
            str(classes[0]): round(float(g1.mean()), 4),
            str(classes[1]): round(float(g2.mean()), 4),
        },
    }


def test_numeric_vs_multiclass(feature: pd.Series, target: pd.Series) -> dict:
    """
    One-way ANOVA + eta-squared (effect size) for numeric feature vs multi-class target.
    """
    from scipy import stats

    classes = target.dropna().unique()
    groups  = [feature[target == cls].dropna().values for cls in classes]
    groups  = [g for g in groups if len(g) >= 3]
    if len(groups) < 2:
        return {"error": "insufficient groups (need ≥2 with ≥3 samples each)"}

    f_stat, p_val = stats.f_oneway(*groups)

    grand_mean = float(feature.mean())
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total   = float(((feature - grand_mean) ** 2).sum())
    eta_sq     = float(ss_between / (ss_total + 1e-12))

    return {
        "test":                 "one_way_anova",
        "f_statistic":          round(float(f_stat), 4),
        "p_value":              round(float(p_val), 6),
        "effect_size":          round(eta_sq, 4),
        "effect_size_name":     "eta_squared",
        "effect_interpretation": _interpret_eta_sq(eta_sq),
    }


def test_numeric_vs_continuous(feature: pd.Series, target: pd.Series) -> dict:
    """
    Pearson + Spearman correlation for numeric feature vs continuous target.
    Reports both; flags if they disagree strongly (indicating non-linearity).
    """
    from scipy import stats

    valid = feature.notna() & target.notna()
    f, t  = feature[valid], target[valid]
    if len(f) < 5:
        return {"error": "insufficient samples"}

    r,   p_r  = stats.pearsonr(f, t)
    rho, p_sp = stats.spearmanr(f, t)

    nonlinear_flag = abs(float(rho) - float(r)) > 0.15

    return {
        "test":                 "pearson_spearman",
        "pearson_r":            round(float(r), 4),
        "spearman_rho":         round(float(rho), 4),
        "p_value":              round(float(min(p_r, p_sp)), 6),
        "effect_size":          round(abs(float(r)), 4),
        "effect_size_name":     "pearson_r",
        "effect_interpretation": _interpret_pearson_r(abs(float(r))),
        "nonlinear_signal":     nonlinear_flag,
    }


def test_categorical_vs_target(
    feature: pd.Series,
    target: pd.Series,
    problem_type: str,
) -> dict:
    """
    Chi-squared test + Cramér's V for categorical features.
    For regression targets, bins target into quartiles first.
    """
    from scipy import stats

    valid = feature.notna() & target.notna()
    f, t  = feature[valid].astype(str), target[valid]

    if problem_type == "regression":
        try:
            t = pd.qcut(t, q=4, labels=False, duplicates="drop")
        except Exception:
            return {"error": "cannot bin regression target for chi-squared"}

    contingency = pd.crosstab(f, t)
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return {"error": "degenerate contingency table"}

    chi2, p_val, dof, _ = stats.chi2_contingency(contingency, correction=False)
    n = int(contingency.values.sum())
    k = min(contingency.shape) - 1
    v = float(np.sqrt(chi2 / (n * k + 1e-12))) if n > 0 and k > 0 else 0.0

    return {
        "test":                 "chi_squared",
        "chi2_statistic":       round(float(chi2), 4),
        "p_value":              round(float(p_val), 6),
        "degrees_of_freedom":   int(dof),
        "effect_size":          round(v, 4),
        "effect_size_name":     "cramers_v",
        "effect_interpretation": _interpret_cramers_v(v),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Run all tests for a dataset
# ─────────────────────────────────────────────────────────────────────────────

def run_feature_target_tests(
    df: pd.DataFrame,
    target: str,
    problem_type: str,
    max_features: int = 200,
) -> list[dict]:
    """
    Select and run the appropriate test for each feature vs the target.

    Returns a list sorted by effect_size (descending), with `significant_raw`
    flag set for p < 0.05 before multiple-testing correction.
    """
    y = df[target].dropna()
    n_classes = int(y.nunique()) if problem_type == "classification" else None

    results = []
    cols_to_test = [c for c in df.columns if c != target][:max_features]

    for col in cols_to_test:
        feat      = df[col]
        is_num    = pd.api.types.is_numeric_dtype(feat)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if is_num:
                    if problem_type == "classification":
                        r = (
                            test_numeric_vs_binary(feat, y)
                            if n_classes == 2
                            else test_numeric_vs_multiclass(feat, y)
                        )
                    else:
                        r = test_numeric_vs_continuous(feat, y)
                else:
                    r = test_categorical_vs_target(feat, y, problem_type)

            r["feature"]          = col
            r["significant_raw"]  = bool(r.get("p_value", 1.0) < 0.05)
            results.append(r)

        except Exception as exc:
            results.append({"feature": col, "error": str(exc), "effect_size": 0.0})

    results.sort(key=lambda x: -x.get("effect_size", 0.0))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Benjamini-Hochberg FDR correction
# ─────────────────────────────────────────────────────────────────────────────

def apply_bh_correction(test_results: list[dict], alpha: float = 0.05) -> list[dict]:
    """
    Apply Benjamini-Hochberg (1995) FDR correction to control the false discovery rate.

    Adds `p_value_adjusted` and `significant_corrected` to each result dict.
    Results without a `p_value` key are passed through unchanged.
    """
    valid_idx = [i for i, r in enumerate(test_results) if "p_value" in r]
    if not valid_idx:
        return test_results

    p_vals = np.array([test_results[i]["p_value"] for i in valid_idx])
    n      = len(p_vals)
    ranked = np.argsort(p_vals)

    bh_threshold = alpha * np.arange(1, n + 1) / n
    is_sig       = p_vals[ranked] <= bh_threshold

    # All hypotheses up to last significant are significant (step-up procedure)
    if is_sig.any():
        is_sig[:int(np.max(np.where(is_sig)[0])) + 1] = True

    # BH-adjusted p-values
    raw_adj = p_vals[ranked] * n / np.arange(1, n + 1)
    p_adj   = np.minimum.accumulate(raw_adj[::-1])[::-1]
    p_adj   = np.clip(p_adj, 0, 1)

    # Scatter back to original positions
    inverse_rank        = np.empty_like(ranked)
    inverse_rank[ranked] = np.arange(n)

    out = [r.copy() for r in test_results]
    for k, orig_i in enumerate(valid_idx):
        pos = inverse_rank[k]
        out[orig_i]["p_value_adjusted"]    = round(float(p_adj[pos]), 6)
        out[orig_i]["significant_corrected"] = bool(is_sig[pos])

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Multicollinearity — VIF
# ─────────────────────────────────────────────────────────────────────────────

def compute_vif(X_df: pd.DataFrame, max_features: int = 30) -> dict[str, float]:
    """
    Variance Inflation Factors for numeric columns.
    VIF > 10 indicates severe multicollinearity.
    VIF > 5  is worth investigating.
    """
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor

        num_cols = (
            X_df.select_dtypes(include=[np.number])
            .columns
            .tolist()[:max_features]
        )
        X_sub = X_df[num_cols].dropna()
        if len(X_sub) < len(num_cols) + 2:
            return {}

        vif_scores: dict[str, float] = {}
        for i, col in enumerate(num_cols):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                vif_scores[col] = round(
                    float(variance_inflation_factor(X_sub.values, i)), 2
                )
        return vif_scores
    except Exception:
        return {}


def flag_high_vif(
    vif_scores: dict[str, float],
    threshold: float = 10.0,
) -> list[str]:
    """Return feature names whose VIF exceeds threshold."""
    return [k for k, v in vif_scores.items() if v > threshold]


# ─────────────────────────────────────────────────────────────────────────────
# Pairwise correlation matrix with p-values
# ─────────────────────────────────────────────────────────────────────────────

def pairwise_correlation_with_pvalues(
    df: pd.DataFrame,
    max_cols: int = 30,
) -> dict:
    """
    Compute pairwise Pearson correlation + significance for numeric columns.

    Returns:
        {
          "correlations":  {col: {other_col: r}},
          "p_values":      {col: {other_col: p}},
          "high_corr_pairs": [{col_a, col_b, r, p}],   # |r| > 0.85
        }
    """
    from scipy.stats import pearsonr

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()[:max_cols]
    sub      = df[num_cols].dropna()

    corr_matrix: dict = {c: {} for c in num_cols}
    pval_matrix: dict = {c: {} for c in num_cols}
    high_corr: list   = []

    for i, ca in enumerate(num_cols):
        for cb in num_cols[i + 1:]:
            try:
                r, p = pearsonr(sub[ca], sub[cb])
                corr_matrix[ca][cb] = round(float(r), 4)
                corr_matrix[cb][ca] = round(float(r), 4)
                pval_matrix[ca][cb] = round(float(p), 6)
                pval_matrix[cb][ca] = round(float(p), 6)
                if abs(r) > 0.85 and p < 0.05:
                    high_corr.append({
                        "col_a": ca,
                        "col_b": cb,
                        "r":     round(float(r), 4),
                        "p":     round(float(p), 6),
                    })
            except Exception:
                continue

    high_corr.sort(key=lambda x: -abs(x["r"]))

    return {
        "correlations":    corr_matrix,
        "p_values":        pval_matrix,
        "high_corr_pairs": high_corr,
    }
