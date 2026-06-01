"""ui/pages/eda.py — Phase 2: EDA Agent page.

Pipeline flow handled here:
  1. EDA agent already ran (state has preprocessing_decisions).
  2. User reviews/overrides decisions and clicks "Approve EDA".
  3. resume_graph_sync runs: hitl_eda -> leakage_agent -> STOPS at hitl_leakage.
  4. Page re-renders showing the leakage report.
  5. User clicks "Approve Leakage" and moves to Distribution Analysis.
  6. Distribution Analysis resumes the graph into feature_agent when the user continues.
  7. Phase advances to "features" only after that handoff.
"""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from utils.serialization import b64_to_df
from ui.components import alert, badge, metrics_row, b64_image
from ui.graph_helpers import get_state, resume_graph_sync, update_graph_state, safe_state, persist, fig_b64
from ui.state_store import update_store
from ui.workflow_controls import render_reopen_controls

STRATEGIES = [
    'keep_as_is','drop','median_impute','mean_impute','knn_impute',
    'mode_impute','winsorize','log_transform','label_encode','onehot_encode','standardize',
]


def _to_python(obj):
    """Recursively convert numpy types to native Python types for serialization."""
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_python(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _apply_leakage_overrides(leakage_report: dict, kept_cols: list[str]) -> dict:
    """Return a leakage report with user keep overrides applied."""
    kept = set(kept_cols or [])
    if not leakage_report:
        return {}

    report = {k: _to_python(v) for k, v in leakage_report.items()}
    report["user_kept_overrides"] = sorted(kept)
    report["dropped_by_leakage"] = [
        col for col in report.get("dropped_by_leakage", []) if col not in kept
    ]
    report["n_dropped"] = len(report["dropped_by_leakage"])

    verdicts = dict(report.get("llm_verdicts") or {})
    for col in kept:
        prior = dict(verdicts.get(col) or {})
        reason = prior.get("reason") or prior.get("reasoning") or "User overrode the leakage drop recommendation."
        prior["verdict"] = "keep"
        prior["reason"] = f"{reason} User override kept this flagged column."
        verdicts[col] = prior
    report["llm_verdicts"] = verdicts
    return report


def _restore_kept_flagged_decisions(decisions: dict, kept_cols: list[str]) -> dict:
    """Restore the original preprocessing strategy for user-kept flagged columns."""
    kept = set(kept_cols or [])
    restored = {k: _to_python(v) for k, v in (decisions or {}).items()}
    for col in kept:
        info = restored.get(col, {})
        if not isinstance(info, dict):
            info = {}
        prev_strategy = info.get("previous_strategy", "keep_as_is")
        prev_rationale = info.get("previous_rationale", "")
        restored[col] = {
            "strategy": prev_strategy,
            "rationale": (
                "[User override] Kept despite leakage warning."
                + (f" Restored prior rationale: {prev_rationale}" if prev_rationale else "")
            ),
        }
    return restored


def _render_leakage_report(leakage_report: dict, col_descs: dict = None) -> None:
    """Render the leakage agent structured report with full decision context."""
    st.markdown("### 🛡 Leakage Detection Report")
    overall = leakage_report.get("overall_risk", "unknown")
    colour = {"low": "#22c55e", "medium": "#facc15", "high": "#ef4444"}.get(overall, "#888")

    semantic_found = leakage_report.get("semantic_leakage_found", False)
    descs_used     = leakage_report.get("descriptions_used", False)

    st.markdown(
        f'<div style="background:#1a1a2e;border:1px solid {colour};border-radius:8px;'
        f'padding:0.75rem 1rem;margin-bottom:1rem;">'
        f'<span style="color:{colour};font-weight:700;">Overall risk: {overall.upper()}</span>'
        + (f' &nbsp;🔍 <span style="color:#a78bfa;font-size:.8rem;">Semantic leakage detected</span>' if semantic_found else '')
        + (f' &nbsp;🧠 <span style="color:#60a5fa;font-size:.8rem;">Column descriptions used</span>' if descs_used else '')
        + f'<br><span style="color:#aaa;font-size:.9rem;">{leakage_report.get("leakage_summary","")}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    high_risk      = leakage_report.get("high_risk_columns", [])
    medium_risk    = leakage_report.get("medium_risk_columns", [])
    semantic_susp  = leakage_report.get("semantic_suspects", [])
    dropped        = leakage_report.get("dropped_by_leakage", [])
    target_scores  = leakage_report.get("target_scores", {})
    llm_verdicts   = leakage_report.get("llm_verdicts", {})
    user_kept      = leakage_report.get("user_kept_overrides", [])
    col_descs      = col_descs or {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("High-risk", len(high_risk))
    c2.metric("Medium-risk", len(medium_risk))
    c3.metric("Semantic suspects", len(semantic_susp))
    c4.metric("Dropped", len(dropped))

    if dropped:
        alert(
            f"🚫 <strong>{len(dropped)} column(s) dropped</strong>: "
            + ", ".join(f"<code>{c}</code>" for c in dropped),
            "error",
        )
    if user_kept:
        alert(
            f"✅ <strong>{len(user_kept)} flagged column(s) kept by you</strong>: "
            + ", ".join(f"<code>{c}</code>" for c in user_kept),
            "info",
        )

    def _col_detail(col: str, default_reason: str) -> None:
        verdict   = llm_verdicts.get(col, {})
        reason    = verdict.get("reason") or verdict.get("reasoning") or default_reason
        action    = verdict.get("verdict", "")
        score     = target_scores.get(col)
        desc      = col_descs.get(col, {}).get("meaning", "") if col_descs else ""
        score_str = f"  |  score: `{score:.3f}`" if isinstance(score, float) else ""
        action_badge = (
            " 🚫 **dropped**" if action == "drop"
            else " ✅ kept" if action == "keep"
            else ""
        )
        st.markdown(f"**`{col}`**{action_badge}{score_str}")
        if desc:
            st.caption(f"Description: {desc}")
        st.markdown(f"> {reason}")

    if high_risk:
        with st.expander("🔴 High-risk columns — approve each drop decision", expanded=True):
            st.caption(
                "These columns have high statistical correlation with the target. "
                "The LLM has reviewed each one against its description to decide drop vs keep."
            )
            for col in high_risk:
                _col_detail(col, "High statistical correlation with target.")
                st.divider()

    if semantic_susp and not any(c in high_risk + medium_risk for c in semantic_susp):
        with st.expander("🟣 Semantic suspects — low stats but description implies leakage"):
            st.caption(
                "These columns scored low statistically but their descriptions suggest "
                "they may encode or derive from the target value."
            )
            for col in semantic_susp:
                _col_detail(col, "Description suggests semantic relationship with target.")
                st.divider()

    if medium_risk:
        with st.expander("🟡 Medium-risk columns"):
            for col in medium_risk:
                _col_detail(col, "Moderate statistical correlation with target.")
                st.divider()


def page_eda(_rt):
    s = st.session_state.pipeline_state
    decisions = s.get("preprocessing_decisions", {})
    if not decisions:
        alert("Run the pipeline from Data Fusion first.", "warning")
        return

    tid = st.session_state.tid
    st.markdown(f'{badge("Phase 2")} <h1 style="display:inline;margin-left:.5rem;">EDA Agent</h1>', unsafe_allow_html=True)
    st.caption("Review dataset analysis, preprocessing decisions, and leakage detection.")
    render_reopen_controls(
        tid=tid,
        location="eda_page",
        controls=[
            ("Reopen EDA Decisions", "eda", "eda"),
            ("Reopen Leakage Review", "leakage", "eda"),
        ],
    )

    analysis = s.get("eda_analysis", {})
    metrics_row([
        ("Columns analysed", analysis.get("n_columns_analysed", len(decisions))),
        ("Numeric cols",     len(analysis.get("numeric_columns", []))),
        ("High-null cols",   len(analysis.get("high_null_columns", []))),
        ("High-skew cols",   len(analysis.get("high_skew_columns", []))),
    ])

    # ── Code-execution loop transparency panel ───────────────────────────────
    exec_log = analysis.get("execution_log") or s.get("eda_execution_log") or []
    if exec_log:
        rounds    = len(exec_log)
        succeeded = analysis.get("code_execution_success", False)
        icon      = "✅" if succeeded else "⚠️"
        with st.expander(
            f"{icon} EDA Code-Execution Log — {rounds} round(s), "
            f"{'code ran successfully' if succeeded else 'fell back to basic stats'}",
            expanded=not succeeded,
        ):
            for entry in exec_log:
                r_icon = "✅" if entry.get("status") == "success" else "❌"
                st.markdown(
                    f"{r_icon} **Round {entry['round']}** — {entry['status']}  "
                    f"| code: {entry.get('code_len', 0)} chars  "
                    f"| stdout: {entry.get('stdout_len', 0)} chars  "
                    f"| result keys: `{entry.get('result_keys', [])}`"
                )
                if entry.get("error"):
                    st.code(entry["error"][:600], language="text")
            # Show what the code actually captured (the output fed to reasoning LLM)
            code_output = s.get("eda_code_output", "")
            if code_output:
                with st.expander("📋 Raw execution output (fed to reasoning LLM)", expanded=False):
                    st.code(code_output[:3000], language="text")

    if s.get("eda_report"):
        with st.expander("📊 EDA Agent Report", expanded=True):
            st.write(s["eda_report"])
            if s.get("global_notes"):
                st.caption(s["global_notes"])

    # ── Target distribution ──────────────────────────────────────────────────
    with st.expander("📈 Target distribution plot"):
        cached_b64 = _rt.get_key(tid, "_plt_target")
        if not cached_b64:
            if st.button("Generate target distribution plot"):
                full_state = get_state(tid)
                df = b64_to_df(full_state["df_parquet_b64"])
                tgt = full_state["target"]
                fig, ax = plt.subplots(figsize=(7, 3))
                fig.patch.set_facecolor("#1a1a2e")
                ax.set_facecolor("#1a1a2e")
                if full_state["problem_type"] == "classification":
                    vc = df[tgt].value_counts().sort_index()
                    ax.bar(vc.index.astype(str), vc.values, color="#c6f135", alpha=0.85, edgecolor="#888", linewidth=0.5)
                    ax.set_title("Class Distribution", color="#e0e0e0", fontsize=13, pad=10)
                    ax.set_xlabel("Class", color="#aaa")
                else:
                    ax.hist(df[tgt].dropna(), bins=40, color="#c6f135", alpha=0.85, edgecolor="#888", linewidth=0.3)
                    ax.set_title("Target Distribution", color="#e0e0e0", fontsize=13, pad=10)
                    ax.set_xlabel(tgt, color="#aaa")
                ax.set_ylabel("Count", color="#aaa")
                ax.tick_params(colors="#aaa", labelsize=10)
                for spine in ax.spines.values():
                    spine.set_edgecolor("#444")
                ax.yaxis.grid(True, color="#333", linewidth=0.5, linestyle="--")
                ax.set_axisbelow(True)
                plt.tight_layout()
                b64 = fig_b64(fig)
                plt.close(fig)
                _rt.set_key(tid, "_plt_target", b64)
                cached_b64 = b64
        if cached_b64:
            b64_image(cached_b64, "Target distribution")

    # ── Correlation heatmap ──────────────────────────────────────────────────
    with st.expander("🔥 Correlation heatmap"):
        cached_corr = _rt.get_key(tid, "_plt_corr")
        if not cached_corr:
            if st.button("Generate correlation heatmap"):
                try:
                    import seaborn as sns
                except ImportError:
                    alert("seaborn not installed — run: pip install seaborn", "warning")
                    return
                full_state = get_state(tid)
                df = b64_to_df(full_state["df_parquet_b64"])
                num_cols = df.select_dtypes(include="number").columns.tolist()
                if len(num_cols) >= 2:
                    corr = df[num_cols].corr()
                    sz = max(8, min(14, len(num_cols)))
                    fig, ax = plt.subplots(figsize=(sz, sz * 0.8))
                    fig.patch.set_facecolor("#1a1a2e")
                    ax.set_facecolor("#1a1a2e")
                    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
                    sns.heatmap(
                        corr, mask=mask, ax=ax,
                        annot=len(num_cols) <= 15, fmt=".2f",
                        cmap="coolwarm", center=0,
                        linewidths=0.4, linecolor="#2a2a3e",
                        annot_kws={"size": 9, "color": "white"},
                        cbar_kws={"shrink": 0.8},
                    )
                    cbar = ax.collections[0].colorbar
                    cbar.ax.yaxis.set_tick_params(color="#aaa")
                    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#aaa")
                    cbar.ax.set_facecolor("#1a1a2e")
                    ax.set_title("Feature Correlation Matrix", color="#e0e0e0", fontsize=13, pad=12)
                    ax.tick_params(colors="#ccc", labelsize=9)
                    plt.xticks(rotation=45, ha="right")
                    plt.yticks(rotation=0)
                    plt.tight_layout()
                    b64 = fig_b64(fig)
                    plt.close(fig)
                    _rt.set_key(tid, "_plt_corr", b64)
                    cached_corr = b64
                else:
                    alert("Not enough numeric columns for correlation heatmap.", "warning")
        if cached_corr:
            b64_image(cached_corr, "Correlation heatmap")

    # ── Preprocessing decisions ──────────────────────────────────────────────
    st.markdown("### Preprocessing decisions")
    st.caption("Review or override the agent's strategy for each column.")

    eda_approved     = bool(s.get("hitl_eda_approved"))
    leakage_approved = bool(s.get("hitl_leakage_approved"))
    overrides = {}

    header_cols = st.columns([3, 2, 4])
    header_cols[0].markdown("**Column**")
    header_cols[1].markdown("**Strategy**")
    header_cols[2].markdown("**Rationale**")

    for col_name, info in decisions.items():
        agent_strategy = info.get("strategy", "keep_as_is")
        c1, c2, c3 = st.columns([3, 2, 4])
        c1.code(col_name)
        if eda_approved:
            c2.write(agent_strategy)
            overrides[col_name] = agent_strategy
        else:
            sel = c2.selectbox(
                f"strategy_{col_name}", STRATEGIES,
                index=STRATEGIES.index(agent_strategy) if agent_strategy in STRATEGIES else 0,
                key=f"eda_strat_{col_name}", label_visibility="collapsed",
            )
            overrides[col_name] = sel
        c3.caption(info.get("rationale", ""))

    st.markdown("---")

    # ── STEP 1: EDA approval -> triggers leakage agent ────────────────────────
    if not eda_approved:
        if st.button("Approve EDA Strategy and run Leakage Detection", use_container_width=True):
            with st.spinner("Leakage Agent is reviewing the approved EDA strategy..."):
                try:
                    resolved = {
                        col: {
                            "strategy": str(overrides[col]),
                            "rationale": str(decisions[col].get("rationale", "")),
                        }
                        for col in decisions
                    }
                    resolved = _to_python(resolved)
                    # Graph runs: hitl_eda -> leakage_agent -> STOPS at hitl_leakage
                    state = resume_graph_sync(
                        {
                            "preprocessing_decisions": resolved,
                            "hitl_eda_approved": True,
                            "openai_api_key": st.session_state.openai_key,
                        },
                        tid,
                    )
                    if state.get("loop_verdict") == "error":
                        alert(f"❌ Pipeline error: {state.get('loop_reasoning','')}", "error")
                        return
                    # Stay on EDA page — leakage report now available for review
                    persist(tid, state, phase="eda")
                    st.session_state.pipeline_state = safe_state(state)
                    update_store(pipeline_state=safe_state(state), phase="eda")
                    st.success("✅ EDA approved — Leakage Detection complete. Review results below.")
                    st.rerun()
                except Exception as e:
                    alert(f"Leakage detection error: {e}", "error")
        return

    # ── STEP 2: Show leakage report + approval -> triggers feature agent ───────
    leakage_report = s.get("leakage_report") or {}
    user_kept_flagged_columns = list(s.get("user_kept_flagged_columns") or [])
    leakage_report_view = _apply_leakage_overrides(leakage_report, user_kept_flagged_columns)
    if leakage_report_view:
        _render_leakage_report(leakage_report_view, col_descs=s.get("column_descriptions") or {})
    else:
        alert("ℹ️ No leakage issues detected — leakage agent found no flagged columns.", "info")

    if leakage_approved:
        alert("EDA and leakage are approved. Continue with Distribution Analysis before Feature Engineering.", "success")
        return

    dropped_candidates = leakage_report.get("dropped_by_leakage", [])
    if dropped_candidates:
        kept_flagged_columns = st.multiselect(
            "Keep flagged columns anyway",
            options=dropped_candidates,
            default=[c for c in user_kept_flagged_columns if c in dropped_candidates],
            help="Use this if the leakage checker dropped a real input column by mistake. Selected columns will be restored before feature engineering and training.",
        )
    else:
        kept_flagged_columns = []

    st.markdown("---")
    if st.button("Approve Leakage Report and open Distribution Analysis", use_container_width=True):
        with st.spinner("Saving leakage approval and opening Distribution Analysis..."):
            try:
                resolved_decisions = _restore_kept_flagged_decisions(decisions, kept_flagged_columns)
                resolved_leakage_report = _apply_leakage_overrides(leakage_report, kept_flagged_columns)
                update_graph_state(
                    {
                        "preprocessing_decisions": resolved_decisions,
                        "leakage_report": resolved_leakage_report,
                        "user_kept_flagged_columns": kept_flagged_columns,
                        "hitl_leakage_approved": True,
                    },
                    tid,
                )
                state = get_state(tid)
                persist(tid, state, phase="distributions")
                st.session_state.pipeline_state = safe_state(state)
                st.session_state.phase = "distributions"
                update_store(pipeline_state=safe_state(state), phase="distributions")
                st.success("Leakage approved. Distribution Analysis is ready.")
                st.rerun()
            except Exception as e:
                alert(f"Distribution Analysis handoff error: {e}", "error")
