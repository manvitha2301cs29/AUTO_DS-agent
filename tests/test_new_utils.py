"""Smoke tests for the new Google-level utilities."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng():
    return np.random.RandomState(42)


@pytest.fixture
def clf_df(rng):
    return pd.DataFrame({
        "num_a":  rng.normal(size=300),
        "num_b":  rng.normal(size=300) * 2,
        "cat_c":  rng.choice(["x", "y", "z"], size=300),
        "target": rng.randint(0, 2, size=300),
    })


@pytest.fixture
def reg_df(rng):
    return pd.DataFrame({
        "num_a":  rng.normal(size=300),
        "num_b":  rng.normal(size=300),
        "target": rng.normal(scale=10, size=300),
    })


# ─────────────────────────────────────────────────────────────────────────────
# model_diagnostics
# ─────────────────────────────────────────────────────────────────────────────

class TestOverfittingAnalysis:
    def test_severe_overfitting(self):
        from utils.model_diagnostics import analyze_overfitting
        train = {"f1_weighted": 0.98, "accuracy": 0.97}
        test  = {"f1_weighted": 0.60, "accuracy": 0.58}
        r = analyze_overfitting(train, test, "classification")
        assert r["overall_severity"] == "severe"
        assert r["primary_gap"] > 0

    def test_no_overfitting(self):
        from utils.model_diagnostics import analyze_overfitting
        train = {"f1_weighted": 0.82, "accuracy": 0.81}
        test  = {"f1_weighted": 0.80, "accuracy": 0.79}
        r = analyze_overfitting(train, test, "classification")
        assert r["overall_severity"] == "none"

    def test_missing_metrics(self):
        from utils.model_diagnostics import analyze_overfitting
        r = analyze_overfitting({}, {}, "classification")
        assert "error" in r


class TestResidualDiagnostics:
    def test_normal_residuals(self, rng):
        from utils.model_diagnostics import compute_residual_diagnostics
        y_true = rng.normal(10, 2, 500)
        y_pred = y_true + rng.normal(0, 0.5, 500)
        r = compute_residual_diagnostics(y_true, y_pred)
        assert "mean_residual" in r
        assert "normality" in r
        assert abs(r["mean_residual"]) < 0.5

    def test_biased_residuals(self, rng):
        from utils.model_diagnostics import compute_residual_diagnostics
        y_true = rng.normal(10, 2, 500)
        y_pred = y_true + 5.0  # systematic bias
        r = compute_residual_diagnostics(y_true, y_pred)
        assert r["bias"]["significant_bias"] is True


class TestSubgroupAnalysis:
    def test_basic_subgroup(self, rng, clf_df):
        from utils.model_diagnostics import analyze_subgroups
        y_true = clf_df["target"].values
        y_pred = (rng.random(300) > 0.5).astype(int)
        X_df   = clf_df.drop(columns=["target"])
        r = analyze_subgroups(y_true, y_pred, X_df, "classification",
                               top_features=["cat_c"], n_quantiles=2, max_features=2)
        assert "per_feature" in r
        assert "high_disparity_features" in r

    def test_no_crash_empty(self):
        from utils.model_diagnostics import analyze_subgroups
        r = analyze_subgroups(np.array([]), np.array([]), pd.DataFrame(), "classification")
        # Should either return error key or empty structure, not crash
        assert isinstance(r, dict)


class TestModelCard:
    def test_model_card_produces_markdown(self):
        from utils.model_diagnostics import generate_model_card
        state = {
            "problem_type": "classification",
            "best_model_key": "xgboost",
            "target": "label",
            "n_rows": 1000,
            "n_cols": 10,
            "best_cv_score": 0.82,
            "best_params": {"n_estimators": 200, "max_depth": 5},
        }
        eval_analysis = {
            "metrics": {"f1_weighted": 0.80, "accuracy": 0.79},
            "metric_confidence_intervals": {},
            "top_10_features": [],
            "drift_report": {},
        }
        card = generate_model_card(state, eval_analysis)
        assert "Model Card" in card
        assert "xgboost" in card
        assert "label" in card
        assert "Limitations" in card


# ─────────────────────────────────────────────────────────────────────────────
# statistical_tests
# ─────────────────────────────────────────────────────────────────────────────

class TestStatisticalTests:
    def test_run_feature_tests_classification(self, clf_df):
        from utils.statistical_tests import run_feature_target_tests
        results = run_feature_target_tests(clf_df, "target", "classification")
        assert len(results) == 3  # num_a, num_b, cat_c
        assert all("feature" in r for r in results)
        assert all("effect_size" in r for r in results)

    def test_run_feature_tests_regression(self, reg_df):
        from utils.statistical_tests import run_feature_target_tests
        results = run_feature_target_tests(reg_df, "target", "regression")
        assert len(results) == 2
        assert all("p_value" in r for r in results if "error" not in r)

    def test_bh_correction(self, clf_df):
        from utils.statistical_tests import run_feature_target_tests, apply_bh_correction
        raw = run_feature_target_tests(clf_df, "target", "classification")
        corrected = apply_bh_correction(raw, alpha=0.05)
        # Every result that had p_value should now have p_value_adjusted
        for r in corrected:
            if "p_value" in r:
                assert "p_value_adjusted" in r
                assert "significant_corrected" in r

    def test_vif_computation(self, clf_df):
        from utils.statistical_tests import compute_vif, flag_high_vif
        numeric_df = clf_df[["num_a", "num_b"]]
        vif = compute_vif(numeric_df)
        # May fail if statsmodels not installed — graceful empty dict
        assert isinstance(vif, dict)
        if vif:
            assert all(isinstance(v, float) for v in vif.values())

    def test_pairwise_correlation(self, clf_df):
        from utils.statistical_tests import pairwise_correlation_with_pvalues
        r = pairwise_correlation_with_pvalues(clf_df[["num_a", "num_b"]])
        assert "correlations" in r
        assert "high_corr_pairs" in r


# ─────────────────────────────────────────────────────────────────────────────
# advanced_features (new additions)
# ─────────────────────────────────────────────────────────────────────────────

class TestFrequencyFeatures:
    def test_generates_proposals(self, clf_df):
        from utils.advanced_features import generate_frequency_features
        props = generate_frequency_features(clf_df, ["cat_c"])
        assert len(props) == 1
        assert props[0]["name"] == "freq_cat_c"
        assert props[0]["leakage_risk"] == "none"
        assert props[0]["_computable"] is True

    def test_empty_cats(self, clf_df):
        from utils.advanced_features import generate_frequency_features
        props = generate_frequency_features(clf_df, [])
        assert props == []


class TestRatioFeatures:
    def test_generates_ratios(self, clf_df):
        from utils.advanced_features import generate_ratio_features
        props = generate_ratio_features(clf_df, ["num_a", "num_b"], "target", max_pairs=5)
        assert len(props) >= 1
        assert all(p["leakage_risk"] == "low" for p in props)
        assert all("div" in p["name"] for p in props)

    def test_single_column_no_pairs(self, clf_df):
        from utils.advanced_features import generate_ratio_features
        props = generate_ratio_features(clf_df, ["num_a"], "target")
        assert props == []


class TestClusterFeatures:
    def test_generates_cluster_and_distance(self, clf_df):
        from utils.advanced_features import generate_cluster_features
        props = generate_cluster_features(clf_df, ["num_a", "num_b"], n_clusters=3)
        names = [p["name"] for p in props]
        assert any("cluster" in n for n in names)
        assert any("dist" in n for n in names)
        assert all(p["leakage_risk"] == "none" for p in props)

    def test_too_few_columns(self, clf_df):
        from utils.advanced_features import generate_cluster_features
        props = generate_cluster_features(clf_df, ["num_a"], n_clusters=3)
        assert props == []
