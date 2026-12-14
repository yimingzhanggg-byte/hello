"""Stockfish-style vertical black-and-white IMP evaluation bar."""

from __future__ import annotations

import streamlit as st

from engine.evaluator import NodeEvaluation


def render_eval_bar(
    node_eval: NodeEvaluation | None,
    clamp_limit: float = 16.0,
) -> None:
    """Render a vertical black-and-white evaluation bar (-clamp_limit to +clamp_limit IMP).

    - White (bottom): declarer advantage (+IMP)
    - Black (top): defense advantage (-IMP)
    - Midpoint: 0 IMP
    - Visually clamped at ±clamp_limit while always displaying the exact numeric value.
    """
    if node_eval is None:
        val = 0.0
        val_str = "--"
        ci_str = "等待估值"
        white_pct = 50.0
        clamped_note = ""
    else:
        val = node_eval.value_imp
        val_str = f"{val:+.2f}"
        ci_lo, ci_hi = node_eval.value_ci_95
        ci_str = f"95% CI\n[{ci_lo:+.2f}, {ci_hi:+.2f}]"
        clamped = max(-clamp_limit, min(clamp_limit, val))
        white_pct = 50.0 + (clamped / clamp_limit) * 50.0
        clamped_note = " (截断)" if abs(val) > clamp_limit else ""

    black_pct = 100.0 - white_pct
    num_color = "#f8fafc" if val >= 0 else "#f87171"

    html = f"""
    <div class="bf-eval-wrap">
        <div class="bf-eval-sub">庄家期望IMP</div>
        <div class="bf-eval-num" style="color:{num_color};">{val_str}</div>
        <div class="bf-eval-bar-outer" title="PIMC近似期望IMP: {val_str} (范围 ±{clamp_limit:.0f} IMP)">
            <div class="bf-eval-black" style="height:{black_pct:.1f}%;"></div>
            <div class="bf-eval-white" style="height:{white_pct:.1f}%;"></div>
            <div class="bf-eval-midline"></div>
        </div>
        <div class="bf-eval-sub">+{clamp_limit:.0f} 白=庄优<br>-{clamp_limit:.0f} 黑=防优{clamped_note}</div>
        <div class="bf-eval-sub" style="margin-top:0.2rem;">{ci_str.replace(chr(10), '<br>')}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)
