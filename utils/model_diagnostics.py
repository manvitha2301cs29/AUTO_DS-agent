"""
utils/model_diagnostics.py — Google-level model diagnostics

Provides rigorous post-training analysis used at Google/DeepMind to understand
model behaviour before any production deployment decision:

  1. Learning curves        — bias/variance diagnosis, data sufficiency
  2. Overfitting analysis   — train/test gap with per-metric severity
  3. Residual diagnostics   — normality, heteroscedasticity, autocorrelation (regression)
  4. Subgroup analysis      — performance breakdown by feature quantile / category
  5. Prediction intervals   — split-conformal coverage for regression
  6. Model card             — structured Model Card v1.0 (Mitchell et al. 2019)
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# 1. Learning curves
# ─────────────────────────────────────────────────────────────────────────────

def compute_learning_curves(
    model,
    X: np.ndarray,
    y: np.ndarray,
    problem_type: str,
    cv: int = 5,
    n_points: int = 8,
    max_samples: int = 50_000,
    random_state: int = 42,
) -> dict:
    """
    Compute train/validation score vs. training size.

    Uses sklearn's learning_curve with cross-validation so results are unbiased.
    Caps computation at max_samples rows to keep wall-clock time bounded.

    Returns dict with:
      train_sizes, train_scores_mean/std, val_scores_mean/std,
      overfitting_gap, verdict, data_sufficiency, scoring_metric
    """
    try:
        from sklearn.model_selection import learning_curve
        from sklearn.base import clone

        scoring = "f1_weighted" if problem_type == "classification" else "r2"
        n = min(len(y), max_samples)

        # Subsample for speed if needed
        if len(y) > max_samples:
            rng = np.random.RandomState(random_state)
            idx = rng.choice(len(y), max_samples, replace=False)
            X_use, y_use = X[idx], y[idx]
        else:
            X_use, y_use = X, y

        min_size = max(cv * 10, int(0.10 * n))
        train_sizes = np.unique(
            np.clip(np.linspace(min_size, n, n_points, dtype=int), cv * 5, n)
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            train_sz, train_sc, val_sc = learning_curve(
                clone(model), X_use, y_use,
                train_sizes=train_sizes,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                random_state=random_state,
                shuffle=True,
            )

        t_mean = [round(float(v), 4) for v in train_sc.mean(axis=1)]
        t_std  = [round(float(v), 4) for v in train_sc.std(axis=1)]
        v_mean = [round(float(v), 4) for v in val_sc.mean(axis=1)]
        v_std  = [round(float(v), 4) for v in val_sc.std(axis=1)]

        gap = round(float(t_mean[-1] - v_mean[-1]), 4)

        if v_mean[-1] < 0.5 and t_mean[-1] < 0.6:
            verdict = "underfit"
        elif gap > 0.15:
            verdict = "overfit"
        else:
            verdict = "good_fit"

        # Is more data likely to help? Check slope of validation curve at end.
        if len(v_mean) >= 3:
            slope = v_mean[-1] - v_mean[-3]
            sufficiency = (
                "insufficient" if slope > 0.02
                else "marginal" if slope > 0.005
                else "sufficient"
            )
        else:
            sufficiency = "unknown"

        return {
            "train_sizes": train_sz.tolist(),
            "train_scores_mean": t_mean,
            "train_scores_std": t_std,
            "val_scores_mean": v_mean,
            "val_scores_std": v_std,
            "overfitting_gap": gap,
            "verdict": verdict,
            "data_sufficiency": sufficiency,
            "scoring_metric": scoring,
        }
    except Exception as exc:
        return {"error": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# 2. Overfitting analysis
# ─────────────────────────────────────────────────────────────────────────────

def analyze_overfitting(
    train_metrics: dict,
    test_metrics: dict,
    problem_type: str,
) -> dict:
    """
    Compute train/test gap per metric and classify severity.

    Severity thresholds (absolute gap):
      none     < 0.03
      mild     < 0.08
      moderate < 0.15
      severe   >= 0.15
    """
    if not train_metrics or not test_metrics:
        return {"error": "train or test metrics missing"}

    primary = "f1_weighted" if problem_type == "classification" else "r2"
    metrics_to_check = (
        ["accuracy", "f1_weighted", "roc_auc"] if problem_type == "classification"
        else ["r2", "rmse", "mae"]
    )

    per_metric: dict = {}
    for m in metrics_to_check:
        t_val = train_metrics.get(m)
        v_val = test_metrics.get(m)
        if t_val is None or v_val is None:
            continue
        # For error metrics (rmse, mae) overfitting → test worse (higher)
        gap = float(v_val) - float(t_val) if m in ("rmse", "mae") else float(t_val) - float(v_val)
        sev = (
            "none" if abs(gap) < 0.03
            else "mild" if abs(gap) < 0.08
            else "moderate" if abs(gap) < 0.15
            else "severe"
        )
        per_metric[m] = {
            "train": round(float(t_val), 4),
            "test":  round(float(v_val), 4),
            "gap":   round(float(gap), 4),
            "severity": sev,
        }

    severity_order = {"none": 0, "mild": 1, "moderate": 2, "severe": 3}
    overall = max(
        (v["severity"] for v in per_metric.values()),
        key=lambda s: severity_order.get(s, 0),
        default="none",
    )

    primary_gap = per_metric.get(primary, {}).get("gap", 0.0)

    verdicts = {
        "none":     "Model generalises well — train/test gap is negligible.",
        "mild":     "Slight overfitting detected. Consider stronger regularisation or more data.",
        "moderate": "Moderate overfitting. Reduce model complexity, increase dropout/regularisation, or use early stopping.",
        "severe":   "Severe overfitting. The model memorises training data — add substantial regularisation or collect more data.",
    }

    return {
        "primary_metric": primary,
        "primary_gap": round(float(primary_gap), 4),
        "per_metric_gaps": per_metric,
        "overall_severity": overall,
        "verdict": verdicts.get(overall, ""),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Residual diagnostics (regression)
# ─────────────────────────────────────────────────────────────────────────────

def compute_residual_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """
    Comprehensive residual analysis:
      - Descriptive statistics
      - Normality (Shapiro-Wilk, capped at 5 000 samples)
      - Heteroscedasticity (Spearman |residual| vs ŷ)
      - Autocorrelation (Durbin-Watson)
      - Bias (one-sample t-test: mean residual ≠ 0)
    """
    try:
        residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
        abs_res   = np.abs(residuals)

        result: dict = {
            "n": int(len(residuals)),
            "mean_residual":   round(float(residuals.mean()), 6),
            "std_residual":    round(float(residuals.std()), 4),
            "median_residual": round(float(np.median(residuals)), 4),
            "max_abs_residual": round(float(abs_res.max()), 4),
            "p95_abs_residual": round(float(np.percentile(abs_res, 95)), 4),
        }

        # Normality — Shapiro-Wilk on ≤5 000 samples
        try:
            from scipy import stats as _sp
            rng = np.random.RandomState(42)
            sample = (
                residuals[rng.choice(len(residuals), 5_000, replace=False)]
                if len(residuals) > 5_000
                else residuals
            )
            w_stat, p_norm = _sp.shapiro(sample)
            result["normality"] = {
                "test":        "shapiro_wilk",
                "statistic":   round(float(w_stat), 4),
                "p_value":     round(float(p_norm), 4),
                "normal":      bool(p_norm > 0.05),
                "interpretation": "residuals appear normal" if p_norm > 0.05 else "residuals are non-normal",
            }
        except Exception as e:
            result["normality"] = {"error": str(e)}

        # Heteroscedasticity — Spearman(|residual|, ŷ)
        try:
            from scipy.stats import spearmanr
            corr, p_het = spearmanr(np.asarray(y_pred, dtype=float), abs_res)
            present = bool(p_het < 0.05 and abs(corr) > 0.2)
            result["heteroscedasticity"] = {
                "test":          "spearman_absresid_vs_yhat",
                "correlation":   round(float(corr), 4),
                "p_value":       round(float(p_het), 4),
                "present":       present,
                "interpretation": (
                    "Heteroscedasticity detected — error variance grows with prediction magnitude. "
                    "Consider log-transforming the target or using quantile regression."
                    if present
                    else "No significant heteroscedasticity."
                ),
            }
        except Exception as e:
            result["heteroscedasticity"] = {"error": str(e)}

        # Autocorrelation — Durbin-Watson
        try:
            dw = float(np.sum(np.diff(residuals) ** 2) / (np.sum(residuals ** 2) + 1e-12))
            result["autocorrelation"] = {
                "durbin_watson": round(dw, 4),
                "verdict": (
                    "positive autocorrelation" if dw < 1.5
                    else "negative autocorrelation" if dw > 2.5
                    else "ok"
                ),
            }
        except Exception:
            pass

        # Bias — t-test: mean ≠ 0
        try:
            from scipy.stats import ttest_1samp
            t_stat, p_bias = ttest_1samp(residuals, 0)
            result["bias"] = {
                "t_statistic":       round(float(t_stat), 4),
                "p_value":           round(float(p_bias), 4),
                "significant_bias":  bool(p_bias < 0.05),
                "interpretation": (
                    f"Systematic bias detected (mean residual = {result['mean_residual']:.4f})."
                    if p_bias < 0.05
                    else "No significant systematic bias."
                ),
            }
        except Exception:
            pass

        return result
    except Exception as exc:
        return {"error": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# 4. Subgroup analysis
# ─────────────────────────────────────────────────────────────────────────────

def analyze_subgroups(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    X_df: pd.DataFrame,
    problem_type: str,
    top_features: list[str] | None = None,
    n_quantiles: int = 4,
    max_features: int = 6,
) -> dict:
    """
    Break model performance down by subgroup for top features.

    Numeric features → quartiles.
    Categorical features → per unique value (max 12 groups).

    Returns per-feature subgroup scores + a flag for high-disparity features
    (performance range > 10 pp), which signals potential fairness risk.
    """
    try:
        from sklearn.metrics import f1_score, r2_score

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        primary_m = "f1_weighted" if problem_type == "classification" else "r2"
        features = (top_features or list(X_df.columns))[:max_features]

        subgroup_results: dict = {}

        for feat in features:
            if feat not in X_df.columns:
                continue
            col = X_df[feat]
            feat_results: dict = {}

            if pd.api.types.is_numeric_dtype(col):
                try:
                    labels = [f"Q{i + 1}" for i in range(n_quantiles)]
                    q_col  = pd.qcut(col, q=n_quantiles, labels=labels, duplicates="drop")
                    for g in q_col.dropna().unique():
                        mask = (q_col == g).values
                        if mask.sum() < 5:
                            continue
                        yt, yp = y_true[mask], y_pred[mask]
                        score = (
                            float(f1_score(yt, yp, average="weighted", zero_division=0))
                            if problem_type == "classification"
                            else float(r2_score(yt, yp))
                        )
                        feat_results[str(g)] = {"n": int(mask.sum()), primary_m: round(score, 4)}
                except Exception:
                    continue
            else:
                uniq = col.dropna().unique()
                if len(uniq) > 12:
                    continue
                for val in uniq:
                    mask = (col == val).values
                    if mask.sum() < 5:
                        continue
                    yt, yp = y_true[mask], y_pred[mask]
                    score = (
                        float(f1_score(yt, yp, average="weighted", zero_division=0))
                        if problem_type == "classification"
                        else float(r2_score(yt, yp))
                    )
                    feat_results[str(val)] = {"n": int(mask.sum()), primary_m: round(score, 4)}

            if not feat_results:
                continue

            scores_map = {k: v.get(primary_m, 0.0) for k, v in feat_results.items()}
            worst = min(scores_map, key=scores_map.get)
            best  = max(scores_map, key=scores_map.get)
            perf_range = round(scores_map[best] - scores_map[worst], 4)

            subgroup_results[feat] = {
                "groups":            feat_results,
                "worst_group":       worst,
                "worst_score":       scores_map[worst],
                "best_group":        best,
                "best_score":        scores_map[best],
                "performance_range": perf_range,
                "high_disparity":    perf_range > 0.10,
            }

        return {
            "per_feature":             subgroup_results,
            "high_disparity_features": [f for f, r in subgroup_results.items() if r.get("high_disparity")],
        }
    except Exception as exc:
        return {"error": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# 5. Prediction intervals — split conformal prediction
# ─────────────────────────────────────────────────────────────────────────────

def compute_prediction_intervals(
    model,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    alpha: float = 0.10,
) -> dict:
    """
    Distribution-free prediction intervals via split conformal prediction.

    Guarantees (1-alpha) marginal coverage without any distributional assumption.
    Reference: Vovk et al. 2005 / Angelopoulos & Bates 2021.

    Returns quantile q, mean interval width, and first-5 sample bounds.
    """
    try:
        y_cal_pred = model.predict(X_cal)
        residuals  = np.abs(np.asarray(y_cal, dtype=float) - np.asarray(y_cal_pred, dtype=float))
        n = len(residuals)

        # Conformal quantile at level ceil((n+1)(1-alpha))/n
        level = np.ceil((n + 1) * (1 - alpha)) / n
        q = float(np.quantile(residuals, min(level, 1.0)))

        y_test_pred = model.predict(X_test)
        lower = (y_test_pred - q).tolist()
        upper = (y_test_pred + q).tolist()

        return {
            "coverage_target":    round(1 - alpha, 2),
            "quantile":           round(q, 4),
            "mean_interval_width": round(2 * q, 4),
            "lower_bounds_sample": [round(float(v), 4) for v in lower[:5]],
            "upper_bounds_sample": [round(float(v), 4) for v in upper[:5]],
        }
    except Exception as exc:
        return {"error": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# 6. Model card (Mitchell et al. 2019 — Model Cards for Model Reporting)
# ─────────────────────────────────────────────────────────────────────────────

def generate_model_card(
    state: dict,
    eval_analysis: dict,
    overfitting: dict | None = None,
    learning_curves: dict | None = None,
    subgroups: dict | None = None,
) -> str:
    """
    Generate a structured Model Card as a Markdown string following the
    Google format (Mitchell et al. 2019).

    All inputs are optional — missing sections are omitted gracefully.
    """
    ov = overfitting   or {}
    lc = learning_curves or {}
    sg = subgroups     or {}

    prob_type   = state.get("problem_type", "classification")
    model_key   = state.get("best_model_key", "unknown")
    target      = state.get("target", "unknown")
    n_rows      = state.get("n_rows", "?")
    n_cols      = state.get("n_cols", "?")
    metrics     = eval_analysis.get("metrics", {})
    cv_score    = state.get("best_cv_score")
    best_params = state.get("best_params", {})
    shap_feats  = eval_analysis.get("top_10_features", [])
    drift       = eval_analysis.get("drift_report", {})

    primary_m = "f1_weighted" if prob_type == "classification" else "r2"
    primary_v = metrics.get(primary_m)
    ci        = eval_analysis.get("metric_confidence_intervals", {}).get(primary_m, {})

    primary_str = f"{primary_v:.4f}" if isinstance(primary_v, float) else str(primary_v)
    ci_str      = (
        f" [95% CI: {ci.get('ci_low', '?')} – {ci.get('ci_high', '?')}]" if ci else ""
    )
    cv_str = f"{cv_score:.4f}" if isinstance(cv_score, float) else str(cv_score or "?")

    # Top SHAP features
    if shap_feats and isinstance(shap_feats[0], dict):
        top5_feat = ", ".join(f"`{f.get('feature', '?')}`" for f in shap_feats[:5])
    else:
        top5_feat = ", ".join(f"`{f}`" for f in shap_feats[:5]) if shap_feats else "N/A"

    # Hyperparams (first 6)
    param_lines = (
        "\n".join(f"  - `{k}`: {v}" for k, v in list(best_params.items())[:6])
        if best_params else "  - Default hyperparameters"
    )

    # Overfitting section
    ov_section = ""
    if ov and "overall_severity" in ov:
        ov_section = (
            f"\n### Overfitting\n"
            f"- **Severity**: {ov['overall_severity']}  \n"
            f"- {ov.get('verdict', '')}\n"
        )

    # Learning curve section
    lc_section = ""
    if lc and "verdict" in lc:
        lc_section = (
            f"\n### Learning Curve\n"
            f"- **Fit verdict**: {lc.get('verdict', 'N/A')}  \n"
            f"- **Data sufficiency**: {lc.get('data_sufficiency', 'N/A')}  \n"
            f"- **Overfitting gap** (train − val at full size): {lc.get('overfitting_gap', 'N/A')}\n"
        )

    # Subgroup / fairness section
    sg_section = ""
    high_disp = sg.get("high_disparity_features", [])
    if sg and "per_feature" in sg:
        lines = []
        for feat, r in sg["per_feature"].items():
            flag = " ⚠️ high disparity" if r.get("high_disparity") else ""
            lines.append(
                f"  - `{feat}`: best={r['best_group']} ({r['best_score']:.3f}), "
                f"worst={r['worst_group']} ({r['worst_score']:.3f}), "
                f"range={r['performance_range']:.3f}{flag}"
            )
        sg_section = "\n### Subgroup Analysis\n" + "\n".join(lines) + "\n"

    # Drift
    drift_line = (
        f"- **Distribution shift (train → test)**: severity = `{drift.get('overall_severity', 'unknown')}`"
        if drift else ""
    )

    card = f"""# Model Card

## Model Details
| Field | Value |
|-------|-------|
| Algorithm | {model_key} |
| Task | {prob_type.capitalize()} |
| Target variable | `{target}` |
| Training data | {n_rows:,} rows × {n_cols} columns |

## Intended Use
Automatically trained to predict `{target}`.
**Do not use in production without independent evaluation.**
Validate on held-out data representative of the deployment population.

## Performance Summary
| Metric | Value |
|--------|-------|
| {primary_m} (test set) | {primary_str}{ci_str} |
| CV score (training) | {cv_str} |
{chr(10).join(f"| {k} (test) | {v:.4f} |" for k, v in metrics.items() if k not in ("confusion_matrix", primary_m) and isinstance(v, float))}
{ov_section}{lc_section}
## Key Predictors
Top 5 features by SHAP importance: {top5_feat}

## Training Configuration
{param_lines}

## Limitations & Risks
{drift_line}
- Predictions are unreliable for inputs outside the training distribution.
- No causal relationship is implied between features and target.
- Model performance may degrade over time due to concept drift.
{sg_section}
## Ethical Considerations
- {"⚠️ High performance disparity detected on: " + ", ".join(f"`{f}`" for f in high_disp) + ". Audit before deployment." if high_disp else "No high subgroup disparities detected — monitor in production."}
- Review for protected-attribute leakage before any deployment affecting people.
- Automated ML systems can amplify historical biases present in training data.

---
*Generated by AutoML Pipeline (Google Data Scientist Agent pattern).*
*Verify all claims with domain experts before production use.*
"""
    return card
