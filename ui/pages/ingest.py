"""ui/pages/ingest.py — Data Fusion single-dataset setup helpers.

New in this version:
  * Column Intelligence  — LLM explains every column in plain English
                           (meaning, human-readable type label, example values)
  * Target Validation   — warns/blocks on:
      - categorical target + regression task   (warning)
      - binary target + regression             (warning)
      - continuous numeric + classification    (warning)
      - target is a name / email / description (error — blocks pipeline)
      - target is a unique ID / row number     (error — blocks pipeline)
      - target is a date/time column           (error — blocks pipeline)
      - high-cardinality text target           (error — blocks pipeline)
      - constant / single-value target         (error — blocks pipeline)
"""
from __future__ import annotations
import io
import uuid

import numpy as np
import pandas as pd
import streamlit as st

from db.session_store import upsert_session
from utils.serialization import df_to_b64
from ui.components import alert, badge, metrics_row
from ui.graph_helpers import run_graph_sync, safe_state, persist
from ui.state_store import update_store
from utils.column_intelligence import column_descriptions, validate_target, _fallback_descriptions


# ── design tokens (match dark theme) ─────────────────────────────────────────
_TYPE_LABEL_COLORS = {
    "Unique ID":               ("#e15759", "#2e1010"),
    "Text / Name":             ("#f28e2b", "#2e1e08"),
    "Date / Time":             ("#76b7b2", "#0d1e1e"),
    "Boolean":                 ("#b07aa1", "#1e0d1e"),
    "Categorical (binary)":    ("#59a14f", "#0d2e18"),
    "Categorical (ordinal)":   ("#7ec8fa", "#0d1e2e"),
    "Categorical (nominal)":   ("#7ec8fa", "#0d1e2e"),
    "Numeric (continuous)":    ("#c6f135", "#1a2e08"),
    "Numeric (count/integer)": ("#edc948", "#2e2408"),
    "Unknown":                 ("#aaa",    "#1a1a2e"),
}

_SEVERITY_ICON = {"ok": "✅", "warning": "⚠️", "error": "❌"}


def _type_badge(label: str) -> str:
    fg, bg = _TYPE_LABEL_COLORS.get(label, ("#aaa", "#1a1a2e"))
    return (
        f'<span style="background:{bg};color:{fg};padding:2px 8px;'
        f'border-radius:4px;font-size:0.72rem;font-weight:600;'
        f'border:1px solid {fg}33;">{label}</span>'
    )


def _render_column_intelligence(df: pd.DataFrame, descs: dict, ci_cache_key: str, api_key: str = ""):
    """Three-step column description flow:

    Step 1 — User input  : for each column, user can type their own description
                           or leave blank to skip.
    Step 2 — AI compares : for any column where the user provided a description,
                           the AI compares it against its own and recommends the better one.
    Step 3 — User chooses: per column, user sees both options and picks one
                           (or edits freely). Final choice is written into descs.
    """
    from utils.column_intelligence import compare_descriptions, _build_col_payload

    st.markdown("### 🧠 Column Intelligence")

    # ── State keys ────────────────────────────────────────────────────────────
    _user_inputs_key  = f"{ci_cache_key}__user_inputs"   # {col: str}
    _comparisons_key  = f"{ci_cache_key}__comparisons"   # {col: compare result dict}
    _final_key        = f"{ci_cache_key}__final"          # {col: chosen str}
    _step_key         = f"{ci_cache_key}__step"           # 1 | 2 | 3

    if _step_key not in st.session_state:
        st.session_state[_step_key] = 1
    if _user_inputs_key not in st.session_state:
        st.session_state[_user_inputs_key] = {}
    if _comparisons_key not in st.session_state:
        st.session_state[_comparisons_key] = {}
    if _final_key not in st.session_state:
        # Initialise final choices to AI descriptions
        st.session_state[_final_key] = {
            col: descs.get(col, {}).get("meaning", "—") for col in df.columns
        }

    step         = st.session_state[_step_key]
    user_inputs  = st.session_state[_user_inputs_key]
    comparisons  = st.session_state[_comparisons_key]
    final_picks  = st.session_state[_final_key]

    # ── Step indicator ────────────────────────────────────────────────────────
    steps_html = ""
    for i, (label, desc_s) in enumerate([
        ("1 · Your descriptions", "Optionally describe each column"),
        ("2 · AI comparison",     "AI picks the better description"),
        ("3 · Final choice",      "You confirm or edit each column"),
    ], 1):
        active   = step == i
        done     = step > i
        fg       = "#c6f135" if active else ("#59a14f" if done else "#555")
        bg       = "#1a2e08" if active else ("#0d2e18" if done else "#12132a")
        border   = "#c6f135" if active else ("#59a14f" if done else "#2a2b45")
        steps_html += (
            f'<div style="background:{bg};border:1px solid {border};border-radius:6px;'
            f'padding:8px 14px;flex:1;margin:0 4px;">'
            f'<div style="color:{fg};font-weight:700;font-size:0.85rem;">{"✅ " if done else ""}{label}</div>'
            f'<div style="color:#8888aa;font-size:0.76rem;">{desc_s}</div>'
            f'</div>'
        )
    st.markdown(
        f'<div style="display:flex;gap:4px;margin-bottom:16px;">{steps_html}</div>',
        unsafe_allow_html=True,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1 — User input
    # ══════════════════════════════════════════════════════════════════════════
    if step == 1:
        st.caption(
            "Optionally type your own description for any column below. "
            "Leave blank to skip — AI will use its own description for that column."
        )

        col_payload = {r["name"]: r for r in _build_col_payload(df)}

        for col in df.columns:
            ai_meaning  = descs.get(col, {}).get("meaning", "—")
            type_label  = descs.get(col, {}).get("type_label", "Unknown")
            examples    = descs.get(col, {}).get("examples", [])
            ex_str      = " · ".join(str(e) for e in examples[:3]) if examples else "—"
            null_pct    = df[col].isna().mean() * 100

            with st.container():
                h1, h2, h3 = st.columns([2, 1.2, 0.8])
                h1.markdown(
                    f'<span style="font-weight:700;color:#e8e8f5;">{col}</span> '
                    f'{_type_badge(type_label)}',
                    unsafe_allow_html=True,
                )
                h2.markdown(
                    f'<span style="color:#8888aa;font-size:0.8rem;font-style:italic;">{ex_str}</span>',
                    unsafe_allow_html=True,
                )
                h3.markdown(
                    f'<span style="color:{"#e15759" if null_pct > 20 else "#555"};'
                    f'font-size:0.8rem;">null: {null_pct:.1f}%</span>',
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f'<div style="color:#7ec8fa;font-size:0.82rem;margin-bottom:2px;">'
                    f'🤖 AI: <em>{ai_meaning}</em></div>',
                    unsafe_allow_html=True,
                )

                user_val = st.text_input(
                    f"Your description for **{col}** (optional — press Enter to save)",
                    value=user_inputs.get(col, ""),
                    key=f"{ci_cache_key}__inp_{col}",
                    placeholder="Leave blank to keep AI description…",
                    label_visibility="collapsed",
                )
                user_inputs[col] = user_val.strip()

                st.markdown(
                    '<hr style="border:none;border-top:1px solid #1e1f35;margin:6px 0;">',
                    unsafe_allow_html=True,
                )

        # Save inputs to session_state
        st.session_state[_user_inputs_key] = user_inputs

        filled   = sum(1 for v in user_inputs.values() if v)
        skipped  = len(df.columns) - filled

        c1, c2 = st.columns([3, 1])
        c1.caption(
            f"**{filled}** column(s) with your description · "
            f"**{skipped}** will keep the AI description."
        )

        btn_label = "🤖 Get AI recommendations →" if filled > 0 else "✅ Use AI descriptions →"
        if c2.button(btn_label, key=f"{ci_cache_key}__step1_next", use_container_width=True):
            if filled == 0:
                # No user input — skip straight to step 3 with AI descriptions
                st.session_state[_step_key] = 3
            else:
                st.session_state[_step_key] = 2
            # Use needs_rerun flag — st.rerun() inside expanders is silently swallowed
            st.session_state[f"{ci_cache_key}__needs_rerun"] = True

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 2 — AI comparison (only for columns where user gave input)
    # ══════════════════════════════════════════════════════════════════════════
    elif step == 2:
        cols_to_compare = [c for c, v in user_inputs.items() if v]
        already_done    = set(comparisons.keys())
        todo            = [c for c in cols_to_compare if c not in already_done]

        if todo:
            col_payload = {r["name"]: r for r in _build_col_payload(df)}
            progress    = st.progress(0, text="AI is comparing descriptions…")

            for i, col in enumerate(todo):
                progress.progress(
                    (i + 1) / len(todo),
                    text=f"Comparing descriptions for **{col}**… ({i+1}/{len(todo)})",
                )
                ai_desc   = descs.get(col, {}).get("meaning", "—")
                user_desc = user_inputs[col]
                result    = compare_descriptions(
                    col, ai_desc, user_desc,
                    col_payload.get(col, {}),
                    api_key,
                )
                comparisons[col] = result

            progress.empty()
            st.session_state[_comparisons_key] = comparisons

        st.session_state[_step_key] = 3
        # Use needs_rerun flag — st.rerun() inside expanders is silently swallowed
        st.session_state[f"{ci_cache_key}__needs_rerun"] = True

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 3 — User makes final choice per column
    # ══════════════════════════════════════════════════════════════════════════
    elif step == 3:
        st.caption(
            "Review each column. For columns the AI compared, its recommendation "
            "is pre-selected — click the other option or edit freely."
        )

        for col in df.columns:
            ai_meaning  = descs.get(col, {}).get("meaning", "—")
            type_label  = descs.get(col, {}).get("type_label", "Unknown")
            user_desc   = user_inputs.get(col, "")
            comp        = comparisons.get(col)     # None if user skipped this col

            with st.container():
                st.markdown(
                    f'<div style="font-weight:700;color:#e8e8f5;margin-bottom:4px;">'
                    f'{col} {_type_badge(type_label)}</div>',
                    unsafe_allow_html=True,
                )

                if comp:
                    # Show both options with AI recommendation pre-selected
                    rec    = comp["recommendation"]   # "ai" | "user" | "synthesised"
                    rec_txt= comp["recommended_text"]
                    reason = comp["reasoning"]

                    st.markdown(
                        f'<div style="background:#12132a;border-left:3px solid #7ec8fa;'
                        f'border-radius:4px;padding:6px 10px;margin-bottom:6px;font-size:0.82rem;'
                        f'color:#7ec8fa;">🤖 AI recommends: <strong>{rec}</strong> — {reason}</div>',
                        unsafe_allow_html=True,
                    )

                    options = {}
                    options[f"🤖 AI: {ai_meaning}"] = ai_meaning
                    options[f"👤 You: {user_desc}"] = user_desc
                    if rec == "synthesised" and rec_txt not in (ai_meaning, user_desc):
                        options[f"✨ Synthesised: {rec_txt}"] = rec_txt

                    # Default selection = recommended option
                    if rec == "user":
                        default_label = f"👤 You: {user_desc}"
                    elif rec == "synthesised" and f"✨ Synthesised: {rec_txt}" in options:
                        default_label = f"✨ Synthesised: {rec_txt}"
                    else:
                        default_label = f"🤖 AI: {ai_meaning}"

                    option_labels = list(options.keys())
                    default_idx   = option_labels.index(default_label) if default_label in option_labels else 0

                    chosen_label = st.radio(
                        f"_choose_{col}",
                        option_labels,
                        index=default_idx,
                        key=f"{ci_cache_key}__radio_{col}",
                        label_visibility="collapsed",
                        horizontal=True,
                    )
                    chosen_text = options[chosen_label]

                else:
                    # No user input for this col — show AI description, allow free edit
                    chosen_text = ai_meaning

                # Free-edit box (pre-filled with chosen/AI text)
                final_text = st.text_input(
                    f"Final description for {col}",
                    value=final_picks.get(col, chosen_text),
                    key=f"{ci_cache_key}__final_{col}",
                    label_visibility="collapsed",
                )
                final_picks[col] = final_text.strip() or chosen_text

                st.markdown(
                    '<hr style="border:none;border-top:1px solid #1e1f35;margin:6px 0;">',
                    unsafe_allow_html=True,
                )

        st.session_state[_final_key] = final_picks

        # Apply finals back into descs + ci_cache
        for col, text in final_picks.items():
            if col in descs and text:
                descs[col]["meaning"] = text
                cached = st.session_state.get(ci_cache_key)
                if isinstance(cached, dict) and col in cached:
                    cached[col]["meaning"] = text

        nav_col1, nav_col2, nav_col3 = st.columns([1, 1, 2])
        if nav_col1.button("← Back", key=f"{ci_cache_key}__back", use_container_width=True):
            st.session_state[_step_key] = 1
            st.session_state[_comparisons_key] = {}
            st.session_state[f"{ci_cache_key}__needs_rerun"] = True

        if nav_col2.button(
            "🔄 Reset",
            key=f"{ci_cache_key}__reset",
            help="Clear all inputs and restart from Step 1.",
            use_container_width=True,
        ):
            for k in (_user_inputs_key, _comparisons_key, _final_key, _step_key,
                      ci_cache_key, f"{ci_cache_key}__done"):
                st.session_state.pop(k, None)
            st.session_state[f"{ci_cache_key}__needs_rerun"] = True

        nav_col3.success("✅ Descriptions finalised — scroll down to set your target.")


def _render_column_intelligence_v2(
    df,
    descs: dict,
    ci_cache_key: str,
    api_key: str = "",
    dataset_name: str = "Uploaded dataset",
):
    from utils.column_intelligence import column_descriptions, _fallback_descriptions

    # ── State keys ────────────────────────────────────────────────────────────
    _user_inputs_key        = f"{ci_cache_key}__user_inputs"
    _ai_descs_key           = f"{ci_cache_key}__ai_descs"
    _final_key              = f"{ci_cache_key}__final"
    _step_key               = f"{ci_cache_key}__step"
    _ai_error_key           = f"{ci_cache_key}__ai_error"
    _generate_requested_key = f"{ci_cache_key}__generate_requested"
    _generation_mode_key    = f"{ci_cache_key}__generation_mode"

    if _step_key        not in st.session_state: st.session_state[_step_key]        = 1
    if _user_inputs_key not in st.session_state: st.session_state[_user_inputs_key] = {}
    if _final_key       not in st.session_state: st.session_state[_final_key]       = {}

    live_descs = st.session_state.get(ci_cache_key)
    if isinstance(live_descs, dict) and live_descs:
        descs = live_descs
    else:
        st.session_state[ci_cache_key] = descs

    step        = st.session_state[_step_key]
    user_inputs = st.session_state[_user_inputs_key]
    final_picks = st.session_state[_final_key]

    # ── Step indicator (2 real steps) ─────────────────────────────────────────
    STEPS = [
        ("1", "Your descriptions", "Optionally describe each column, then click Generate"),
        ("2", "Review & choose",   "Pick AI or your description; edit freely"),
    ]
    active_idx = 0 if step == 1 else 1
    si_cols = st.columns(2)
    for i, (num, title, sub) in enumerate(STEPS):
        done   = i < active_idx
        active = i == active_idx
        bg     = "#2a4a1a" if active else ("#0d2e18" if done else "#13132a")
        border = "#6ee7a0" if active else ("#59a14f" if done else "#2a2a4a")
        color  = "#e8f5e9" if active else ("#6ee7a0" if done else "#888")
        prefix = "✅ " if done else ""
        si_cols[i].markdown(
            f"<div style='background:{bg};border:1px solid {border};border-radius:8px;"
            f"padding:10px 14px;'>"
            f"<div style='font-size:0.7rem;color:{color};font-weight:700;'>{prefix}{num} · {title}</div>"
            f"<div style='font-size:0.75rem;color:#666;'>{sub}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    st.markdown("<br>", unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1 — User types optional descriptions + clicks Generate
    # ─────────────────────────────────────────────────────────────────────────
    if step == 1:
        st.caption(
            "Add your own description for any column (or leave blank). "
            "Click **Generate AI descriptions** when ready — AI will fill the rest."
        )

        if not api_key:
            st.info("ℹ️ No OpenAI API key — Generate will use smart heuristic descriptions.")

        def _queue_generate():
            st.session_state[_generate_requested_key] = True

        _, btn_col = st.columns([3, 1])
        btn_col.button(
            "Generate AI descriptions →", key=f"{ci_cache_key}__gen_top",
            use_container_width=True, type="primary", on_click=_queue_generate,
        )

        for col in df.columns:
            type_label = descs.get(col, {}).get("type_label", "")
            examples   = descs.get(col, {}).get("examples", [])
            ex_str     = " · ".join(str(e) for e in examples[:3]) if examples else ""
            null_pct   = float(df[col].isna().mean() * 100)

            c1, c2, c3 = st.columns([2, 2, 1])
            c1.markdown(
                f"**{col}**" + (f" {_type_badge(type_label)}" if type_label else ""),
                unsafe_allow_html=True,
            )
            if ex_str: c2.caption(ex_str)
            c3.caption(f"null: {null_pct:.1f}%")

            val = st.text_input(
                f"Description for {col}",
                value=user_inputs.get(col, ""),
                key=f"{ci_cache_key}__inp_{col}",
                placeholder="Optional: describe this column in your own words...",
                label_visibility="collapsed",
            )
            user_inputs[col] = val.strip()
            st.markdown(
                "<hr style='border:none;border-top:1px solid #1e1f35;margin:4px 0;'>",
                unsafe_allow_html=True,
            )

        st.session_state[_user_inputs_key] = user_inputs
        filled  = sum(1 for v in user_inputs.values() if v)
        skipped = len(df.columns) - filled
        c1, c2  = st.columns([3, 1])
        c1.caption(f"**{filled}** described · **{skipped}** blank")
        c2.button(
            "Generate AI descriptions →", key=f"{ci_cache_key}__gen_bottom",
            use_container_width=True, type="primary", on_click=_queue_generate,
        )

        if st.session_state.pop(_generate_requested_key, False):
            generated       = None
            error_msg       = None
            generation_mode = "fallback"
            if api_key:
                with st.spinner("🤖 AI is analysing your columns…"):
                    try:
                        generated       = column_descriptions(df, dataset_name, api_key)
                        generation_mode = "llm"
                    except Exception as exc:
                        error_msg = str(exc)
            if not generated:
                generated       = _fallback_descriptions(df)
                generation_mode = "fallback"
                if not api_key and not error_msg:
                    error_msg = "No API key — heuristic descriptions used."

            st.session_state[_ai_descs_key]       = generated
            st.session_state[ci_cache_key]         = generated
            st.session_state[_final_key]           = {}
            st.session_state[_generation_mode_key] = generation_mode
            # Clear any stale radio-prev and text-input widget state from a
            # prior visit to step 3 so choices reset cleanly.
            for _col in df.columns:
                st.session_state.pop(f"{ci_cache_key}__radio_{_col}__prev", None)
                st.session_state.pop(f"{ci_cache_key}__final_{_col}", None)
            if error_msg:
                st.session_state[_ai_error_key] = error_msg
            else:
                st.session_state.pop(_ai_error_key, None)
            st.session_state[_step_key] = 3
            st.session_state[f"{ci_cache_key}__needs_rerun"] = True

        return descs

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3 — Review: choose between AI and user description, edit, confirm
    # ─────────────────────────────────────────────────────────────────────────
    if step == 3:
        ai_descs        = st.session_state.get(_ai_descs_key) or descs
        generation_mode = st.session_state.get(_generation_mode_key, "llm")

        if generation_mode == "fallback":
            err = st.session_state.get(_ai_error_key, "")
            st.warning(f"⚠️ Heuristic descriptions used (no AI). {err}")
        else:
            st.success(
                "✅ AI descriptions generated. "
                "For columns where you wrote your own description, choose the one you prefer below."
            )

        # Pre-populate final_picks on first visit to step 3.
        # Prefer user text when provided; otherwise fall back to AI text.
        if not final_picks:
            final_picks = {
                col: (user_inputs.get(col, "").strip() or ai_descs.get(col, {}).get("meaning", ""))
                for col in df.columns
            }
            st.session_state[_final_key] = final_picks

        for col in df.columns:
            ai_text    = ai_descs.get(col, {}).get("meaning", "")
            user_text  = user_inputs.get(col, "").strip()
            type_label = ai_descs.get(col, {}).get("type_label", "")
            examples   = ai_descs.get(col, {}).get("examples", [])
            ex_str     = " · ".join(str(e) for e in examples[:3]) if examples else ""

            radio_key       = f"{ci_cache_key}__radio_{col}"
            final_input_key = f"{ci_cache_key}__final_{col}"

            # Column header
            h1, h2, h3 = st.columns([3, 2, 1])
            h1.markdown(
                f"**{col}**" + (f" {_type_badge(type_label)}" if type_label else ""),
                unsafe_allow_html=True,
            )
            if ex_str: h2.caption(ex_str)
            h3.caption(f"null: {float(df[col].isna().mean() * 100):.1f}%")

            if user_text:
                # ── Both options available: show radio ────────────────────
                option_labels = ["👤 Your input", "🤖 AI description"]
                option_texts  = {"👤 Your input": user_text, "🤖 AI description": ai_text}

                prev_radio = st.session_state.get(f"{radio_key}__prev")

                chosen_label = st.radio(
                    f"Source for {col}",
                    option_labels,
                    index=0,  # default: user's own input
                    horizontal=True,
                    key=radio_key,
                    label_visibility="collapsed",
                )
                chosen_text = option_texts[chosen_label]

                # When the radio changes, push the new text into the widget's
                # session_state key BEFORE the text_input widget is created —
                # this is the only reliable way to update a keyed text_input.
                if prev_radio is not None and prev_radio != chosen_label:
                    st.session_state[final_input_key] = chosen_text
                st.session_state[f"{radio_key}__prev"] = chosen_label

                is_ai = chosen_label == "🤖 AI description"
                border_c = "#6366f1" if is_ai else "#22c55e"
                bg_c     = "#13132a" if is_ai else "#0d2e18"
                txt_c    = "#c8d8ff" if is_ai else "#86efac"
                st.markdown(
                    f"<div style='background:{bg_c};border-left:3px solid {border_c};"
                    f"border-radius:4px;padding:7px 12px;margin:3px 0 5px 0;"
                    f"font-size:0.88rem;color:{txt_c};'>"
                    f"{chosen_text or '<em>no description</em>'}</div>",
                    unsafe_allow_html=True,
                )
            else:
                # ── Only AI description available ─────────────────────────
                chosen_text = ai_text
                st.markdown(
                    f"<div style='background:#13132a;border-left:3px solid #6366f1;"
                    f"border-radius:4px;padding:7px 12px;margin:3px 0 5px 0;"
                    f"font-size:0.88rem;color:#c8d8ff;'>"
                    f"🤖 {chosen_text or '<em>no description</em>'}</div>",
                    unsafe_allow_html=True,
                )

            # Initialise the text-input widget state on first render so it
            # matches the chosen source (user text or AI text).
            if final_input_key not in st.session_state:
                st.session_state[final_input_key] = final_picks.get(col, chosen_text)

            final_val = st.text_input(
                "Edit if needed",
                key=final_input_key,
                label_visibility="visible",
            )
            final_picks[col] = final_val.strip() or chosen_text
            st.markdown(
                "<hr style='border:none;border-top:1px solid #1e1f35;margin:8px 0;'>",
                unsafe_allow_html=True,
            )

        # Persist final picks back into ai_descs
        for col, text in final_picks.items():
            if col in ai_descs:
                ai_descs[col]["meaning"] = text
            else:
                ai_descs[col] = {"meaning": text, "type_label": "", "examples": []}

        st.session_state[ci_cache_key]  = ai_descs
        st.session_state[_final_key]    = final_picks
        st.session_state[_ai_descs_key] = ai_descs

        # Navigation
        nav1, nav2, nav3 = st.columns(3)

        if nav1.button("← Back", key=f"{ci_cache_key}__back", use_container_width=True):
            st.session_state[_step_key]  = 1
            st.session_state[_final_key] = {}
            st.session_state.pop(_ai_descs_key, None)
            # Clear widget state so step 3 renders fresh on return
            for _col in df.columns:
                st.session_state.pop(f"{ci_cache_key}__radio_{_col}__prev", None)
                st.session_state.pop(f"{ci_cache_key}__final_{_col}", None)
            st.session_state[f"{ci_cache_key}__needs_rerun"] = True
            return ai_descs

        if nav2.button("🔄 Reset", key=f"{ci_cache_key}__reset", use_container_width=True):
            for k in [k for k in list(st.session_state) if ci_cache_key in k]:
                st.session_state.pop(k, None)
            st.session_state[f"{ci_cache_key}__needs_rerun"] = True
            return descs

        if nav3.button(
            "✅ Confirm & save", key=f"{ci_cache_key}__done",
            use_container_width=True, type="primary",
        ):
            st.success("✅ Descriptions saved — scroll down to set your target.")

        return ai_descs

    return descs


def _render_target_issues(validation):
    for issue in validation.issues:
        sev  = issue["severity"]
        icon = _SEVERITY_ICON.get(sev, "ℹ️")
        border_color = {"error": "#e15759", "warning": "#f28e2b", "ok": "#59a14f"}.get(sev, "#aaa")
        bg_color     = {"error": "#2e1010", "warning": "#2e1e08", "ok": "#0d2e18"}.get(sev, "#1a1a2e")
        text_color   = {"error": "#fca5a5", "warning": "#fcd34d", "ok": "#6ee7a0"}.get(sev, "#e8e8f5")
        st.markdown(
            f"""<div style="background:{bg_color};border-left:4px solid {border_color};
                            border-radius:6px;padding:12px 16px;margin:8px 0;">
              <div style="font-weight:700;color:{text_color};">{icon} {issue['title']}</div>
              <div style="color:#c8c8e8;margin:4px 0 6px 0;font-size:0.9rem;">{issue['detail']}</div>
              <div style="color:#7ec8fa;font-size:0.85rem;">
                💡 <strong>How to fix:</strong> {issue['suggestion']}
              </div>
            </div>""",
            unsafe_allow_html=True,
        )


def page_ingest():
    st.markdown(
        f'{badge("Phase 1")} <h1 style="display:inline;margin-left:.5rem;">Data Fusion</h1>',
        unsafe_allow_html=True,
    )

    api_key  = st.session_state.get("openai_key", "")
    tid      = st.session_state.get("tid")
    ps       = st.session_state.get("pipeline_state", {})

    # ── RETURNING MODE: pipeline already started ──────────────────────────────
    # When the user navigates away and comes back to Data Fusion, we restore
    # everything from pipeline_state (graph store) — no re-upload, no LLM call.
    if tid and ps.get("df_parquet_b64"):
        _render_existing_session(ps, api_key, tid)
        return

    # ── FRESH UPLOAD MODE ─────────────────────────────────────────────────────
    st.caption("Upload your CSV — AI will explain every column, then analyse your dataset automatically.")

    if not api_key:
        alert("⚠️ Enter your OpenAI API key in the sidebar before starting.", "warning")

    # ── Fusion handoff: merged dataset from Phase 0 ───────────────────────────
    # If the user came from the Data Fusion page, we already have the merged df
    # in session_state — skip the file uploader entirely.
    _fusion_b64  = st.session_state.get("_fusion_merged_b64")
    _fusion_name = st.session_state.get("_fusion_merged_name", "merged_dataset.csv")

    if _fusion_b64:
        from utils.serialization import b64_to_df
        try:
            df = b64_to_df(_fusion_b64)
            st.info(
                f"📦 Using merged dataset from **Data Fusion** — "
                f"{len(df):,} rows × {len(df.columns)} columns. "
                "You can upload a different file below to override."
            )
            _render_upload_ui(df, _fusion_name, api_key)
            # Offer to go back to fusion
            if st.button("← Back to Data Fusion", key="_ingest_back_fusion"):
                st.session_state.pop("_fusion_merged_b64", None)
                st.session_state["phase"] = "fusion"
                from ui.state_store import update_store
                update_store(phase="fusion")
                st.rerun()
            return
        except Exception:
            st.session_state.pop("_fusion_merged_b64", None)

    uploaded = st.file_uploader("Upload CSV (max 100 MB)", type=["csv"])
    if not uploaded:
        return

    # getvalue() is stable across reruns; read() may return empty bytes after
    # the first pass, which would change cache keys and reset the step flow.
    content = uploaded.getvalue()
    if len(content) > 100 * 1_048_576:
        alert("File too large (max 100 MB)", "error")
        return

    # Cache parsed df keyed by filename+bytesize — stable across reruns.
    # Using getvalue() keeps the upload signature fixed so the column
    # intelligence step state survives each rerun.
    _df_cache_key = f"_df_{uploaded.name}_{len(content)}"

    # Evict df cache from any previous (different) upload
    for k in [k for k in st.session_state if k.startswith("_df_") and k != _df_cache_key]:
        del st.session_state[k]

    current_ci_cache_key = None

    if _df_cache_key not in st.session_state:
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception as e:
            alert(f"Cannot parse CSV: {e}", "error")
            return
        st.session_state[_df_cache_key] = df
        current_ci_cache_key = f"_col_intel_{uploaded.name}_{len(df)}_{len(df.columns)}"
    else:
        df = st.session_state[_df_cache_key]
        current_ci_cache_key = f"_col_intel_{uploaded.name}_{len(df)}_{len(df.columns)}"

    # Drop column-intelligence state for older uploads so a new file never
    # inherits fallback or AI descriptions from a previous dataset.
    for k in [k for k in list(st.session_state.keys()) if k.startswith("_col_intel_") and not k.startswith(current_ci_cache_key)]:
        del st.session_state[k]

    _render_upload_ui(df, uploaded.name, api_key)


def _render_existing_session(ps: dict, api_key: str, tid: str):
    """Render Data Fusion when returning after the pipeline has started.

    Restores df, column descriptions, target, and problem type from
    pipeline_state — no re-upload prompt, no LLM re-call.
    The user can still edit column descriptions (edits are written back to
    pipeline_state) and change target/problem_type before re-running.
    """
    from utils.serialization import b64_to_df
    from ui.graph_helpers import update_graph_state
    from ui.state_store import update_store

    ds_name   = st.session_state.get("dataset_name", "Uploaded dataset")
    st.caption(f"Showing saved state for **{ds_name}**. Start a new session from the sidebar to upload a different file.")

    try:
        df = b64_to_df(ps["df_parquet_b64"])
    except Exception as e:
        alert(f"Could not restore dataset: {e}", "error")
        return

    cols      = df.columns.tolist()
    dupes     = int(df.duplicated().sum())
    high_null = [c for c in cols if df[c].isna().mean() > 0.5]

    if dupes:
        alert(f"⚠️ {dupes:,} duplicate rows detected", "warning")
    if high_null:
        alert(f"⚠️ High-null columns (>50%): {', '.join(high_null)}", "warning")

    metrics_row([
        ("Rows",           f"{len(df):,}"),
        ("Columns",        len(cols)),
        ("Duplicate rows", dupes),
        ("Missing cells",  int(df.isna().sum().sum())),
    ])
    st.dataframe(df.head(6), use_container_width=True)

    # ── Column Intelligence — restored from pipeline_state, no LLM call ───────
    # Descriptions are stored in pipeline_state["column_descriptions"] and
    # persist across navigation, page refresh, and session restore.
    descs = ps.get("column_descriptions") or {}
    if not descs:
        descs = _fallback_descriptions(df)

    # Use a stable cache key so data_editor edits don't cause LLM re-fires
    _ci_cache_key = f"_col_intel_{ds_name}_{len(df)}_{len(cols)}"
    if _ci_cache_key not in st.session_state:
        st.session_state[_ci_cache_key] = descs
    else:
        descs = st.session_state[_ci_cache_key]

    with st.expander("🧠 Column Intelligence — click to expand / collapse", expanded=True):
        descs = _render_column_intelligence_v2(df, descs, _ci_cache_key, api_key=api_key, dataset_name=ds_name)

    # Rerun OUTSIDE the expander — st.rerun() is silently swallowed inside expanders
    if st.session_state.pop(f"{_ci_cache_key}__needs_rerun", False):
        st.rerun()

    descs = st.session_state.get(_ci_cache_key, descs)

    # Persist any description edits back into pipeline_state
    if descs != ps.get("column_descriptions"):
        update_graph_state({"column_descriptions": descs}, tid)
        st.session_state["pipeline_state"] = {**ps, "column_descriptions": descs}

    # ── Target & Task ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🎯 Target & Task Configuration")

    saved_target   = ps.get("target", cols[-1])
    saved_probtype = ps.get("problem_type", "classification")
    target_idx     = cols.index(saved_target) if saved_target in cols else len(cols) - 1

    col1, col2 = st.columns(2)
    with col1:
        target = st.selectbox(
            "🎯 Target column", cols, index=target_idx,
            help="The column your model should learn to predict.",
        )
        if target in descs:
            m = descs[target]
            st.markdown(
                f'<div style="background:#12132a;border-radius:6px;padding:10px 14px;'
                f'margin-top:6px;border:1px solid #2a2b45;">'
                f'<span style="font-size:0.78rem;color:#7ec8fa;">AI understanding:</span><br>'
                f'<span style="color:#c8c8e8;font-size:0.9rem;">{m.get("meaning","—")}</span><br>'
                f'<span style="margin-top:4px;display:inline-block;">'
                f'{_type_badge(m.get("type_label","Unknown"))}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
    with col2:
        s_target  = df[target] if target else df.iloc[:, -1]
        is_num    = pd.api.types.is_numeric_dtype(s_target)
        guess_clf = (not is_num) or (int(s_target.nunique()) <= 20)
        default_pt_idx = ["classification", "regression"].index(saved_probtype) if saved_probtype in ["classification", "regression"] else (0 if guess_clf else 1)
        prob_type = st.radio(
            "Problem type", ["classification", "regression"],
            index=default_pt_idx, horizontal=True,
        )

    validation = validate_target(df, target, prob_type, descs)
    if validation.issues:
        st.markdown("#### ⚡ Target / Task Validation")
        _render_target_issues(validation)
    else:
        st.success(f"✅ **`{target}`** is a valid target for **{prob_type}**. Ready to continue.")

    # ── Update target/problem_type if changed ────────────────────────────────
    if target != ps.get("target") or prob_type != ps.get("problem_type"):
        patch = {"target": target, "problem_type": prob_type}
        update_graph_state(patch, tid)
        st.session_state["pipeline_state"] = {**ps, **patch}
        update_store(pipeline_state={**ps, **patch})


def _render_upload_ui(df: pd.DataFrame, filename: str, api_key: str):
    """Fresh-upload flow: show df preview, column intelligence, target picker, start button."""
    cols      = df.columns.tolist()
    dupes     = int(df.duplicated().sum())
    high_null = [c for c in cols if df[c].isna().mean() > 0.5]

    if dupes:
        alert(f"⚠️ {dupes:,} duplicate rows detected", "warning")
    if high_null:
        alert(f"⚠️ High-null columns (>50%): {', '.join(high_null)}", "warning")

    metrics_row([
        ("Rows",           f"{len(df):,}"),
        ("Columns",        len(cols)),
        ("Duplicate rows", dupes),
        ("Missing cells",  int(df.isna().sum().sum())),
    ])
    st.dataframe(df.head(6), use_container_width=True)

    # ── Column Intelligence ───────────────────────────────────────────────────
    # Cache key is stable: based on filename + df shape (both fixed after parse).
    _ci_cache_key = f"_col_intel_{filename}_{len(df)}_{len(cols)}"

    if _ci_cache_key not in st.session_state:
        st.session_state[_ci_cache_key] = _fallback_descriptions(df)
    descs = st.session_state[_ci_cache_key]

    with st.expander("🧠 Column Intelligence — click to expand / collapse", expanded=True):
        descs = _render_column_intelligence_v2(df, descs, _ci_cache_key, api_key=api_key, dataset_name=filename)

    # Rerun OUTSIDE the expander — st.rerun() is silently swallowed inside expanders
    if st.session_state.pop(f"{_ci_cache_key}__needs_rerun", False):
        st.rerun()

    descs = st.session_state.get(_ci_cache_key, descs)

    # ── Target & Task selection ───────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🎯 Target & Task Configuration")

    col1, col2 = st.columns(2)
    with col1:
        target = st.selectbox(
            "🎯 Target column", cols, index=len(cols) - 1,
            help="The column your model should learn to predict.",
        )
        if target and target in descs:
            m = descs[target]
            st.markdown(
                f'<div style="background:#12132a;border-radius:6px;padding:10px 14px;'
                f'margin-top:6px;border:1px solid #2a2b45;">'
                f'<span style="font-size:0.78rem;color:#7ec8fa;">AI understanding:</span><br>'
                f'<span style="color:#c8c8e8;font-size:0.9rem;">{m.get("meaning","—")}</span><br>'
                f'<span style="margin-top:4px;display:inline-block;">'
                f'{_type_badge(m.get("type_label","Unknown"))}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
    with col2:
        s_target  = df[target] if target else df.iloc[:, -1]
        n_unique  = int(s_target.nunique())
        is_num    = pd.api.types.is_numeric_dtype(s_target)
        guess_clf = (not is_num) or (n_unique <= 20)
        prob_type = st.radio(
            "Problem type", ["classification", "regression"],
            index=0 if guess_clf else 1, horizontal=True,
            help="Classification predicts categories; Regression predicts numbers.",
        )

    # ── Live target validation ────────────────────────────────────────────────
    validation = validate_target(df, target, prob_type, descs)
    if validation.issues:
        st.markdown("#### ⚡ Target / Task Validation")
        _render_target_issues(validation)
    else:
        st.success(f"✅ **`{target}`** is a valid target for **{prob_type}**. Ready to start.")

    # ── Start button ──────────────────────────────────────────────────────────
    st.markdown("---")
    if validation.blocking:
        alert(
            "❌ **Cannot start pipeline** — the target column has critical issues. "
            "Choose a different target or correct the problem type.",
            "error",
        )

    start = st.button(
        "⚡ Start multi-agent pipeline →",
        disabled=(not api_key) or validation.blocking,
        help=(
            "Fix the ❌ errors above first." if validation.blocking else
            "Enter your OpenAI API key first." if not api_key else ""
        ),
    )

    if start:
        with st.spinner("EDA Agent is analysing your dataset…"):
            try:
                tid = str(uuid.uuid4())
                upsert_session(tid, phase="fusion")
                init_state = {
                    "df_parquet_b64":      df_to_b64(df),
                    "target":              target,
                    "problem_type":        prob_type,
                    "n_rows":              int(len(df)),
                    "n_cols":              int(len(cols)),
                    "retry_count":         0,
                    "retry_history":       [],
                    "agent_messages":      [],
                    "openai_api_key":      api_key,
                    # Persist descriptions so returning to this page never re-calls LLM
                    "column_descriptions": descs,
                }
                state = run_graph_sync(init_state, tid)

                if state.get("loop_verdict") == "error":
                    alert(
                        f"❌ Pipeline error in EDA agent: {state.get('loop_reasoning', '')}",
                        "error",
                    )
                    return

                persist(tid, state, dataset_name=filename, phase="eda")
                st.session_state.tid            = tid
                st.session_state.pipeline_state = safe_state(state)
                st.session_state.dataset_name   = filename
                st.session_state.phase          = "eda"
                update_store(
                    tid=tid,
                    pipeline_state=safe_state(state),
                    dataset_name=filename,
                    phase="eda",
                )
                st.success("✅ EDA Agent complete!")
                st.rerun()
            except Exception as e:
                alert(f"EDA agent error: {e}", "error")
