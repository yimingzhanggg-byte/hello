"""Full-hand Expected IMP valuation curve with confidence band and loss decomposition."""

from __future__ import annotations

from typing import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine.evaluator import NodeEvaluation
from engine.statistics import CLASSIFICATION_ZH, ValuationStepDecomposition


def render_eval_curve(
    history_evals: list[NodeEvaluation],
    decompositions: list[ValuationStepDecomposition],
    current_step: int,
    on_jump_step: Callable[[int], None],
) -> None:
    """Render the bottom full-hand Expected IMP curve and step decomposition table."""
    st.markdown("#### 整副牌期望 IMP 估值曲线（区分决策损失与信息更新）")

    if not history_evals:
        st.caption("点击「分析整副牌历史曲线」或在推进牌局后查看各节点的估值演变。")
        return

    steps = [ev.step for ev in history_evals]
    vals = [ev.value_imp for ev in history_evals]
    ci_hi = [ev.value_ci_95[1] for ev in history_evals]
    ci_lo = [ev.value_ci_95[0] for ev in history_evals]

    # Map step -> decomposition arriving at that step
    decomp_by_to: dict[int, ValuationStepDecomposition] = {
        d.to_step: d for d in decompositions
    }

    hover_texts: list[str] = []
    marker_colors: list[str] = []
    marker_sizes: list[int] = []
    for ev in history_evals:
        d = decomp_by_to.get(ev.step)
        if d is None:
            hover_texts.append(
                f"节点 {ev.step} (首攻后初始估值)<br>"
                f"V(I) = {ev.value_imp:+.2f} IMP (95% CI [{ev.value_ci_95[0]:+.2f}, {ev.value_ci_95[1]:+.2f}])"
            )
            marker_colors.append("#60a5fa")
            marker_sizes.append(9 if ev.step == current_step else 7)
        else:
            cls_zh = CLASSIFICATION_ZH.get(d.classification, d.classification)
            hover_texts.append(
                f"节点 {ev.step} · {d.seat_acted} 打出 {d.card_played}<br>"
                f"V(I) = {ev.value_imp:+.2f} IMP (变化 {d.total_delta:+.2f})<br>"
                f"决策损失: {d.decision_loss:+.2f} | 信息更新: {d.information_update:+.2f} | 模型重估: {d.model_revaluation:+.2f}<br>"
                f"评价: {cls_zh}"
            )
            if d.classification == "Blunder":
                marker_colors.append("#ef4444")
                marker_sizes.append(12)
            elif d.classification == "Mistake":
                marker_colors.append("#f97316")
                marker_sizes.append(10)
            elif d.classification == "Inaccuracy":
                marker_colors.append("#eab308")
                marker_sizes.append(9)
            elif d.is_declarer_decision:
                marker_colors.append("#4ade80")
                marker_sizes.append(8)
            else:
                marker_colors.append("#94a3b8")
                marker_sizes.append(6)

    fig = go.Figure()

    # 95% confidence band
    fig.add_trace(
        go.Scatter(
            x=steps + steps[::-1],
            y=ci_hi + ci_lo[::-1],
            fill="toself",
            fillcolor="rgba(96, 165, 250, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            showlegend=True,
            name="95% 置信区间",
        )
    )

    # Zero line
    fig.add_hline(y=0, line_dash="dot", line_color="#64748b", opacity=0.7)

    # Main valuation curve
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=vals,
            mode="lines+markers",
            line=dict(color="#f8fafc", width=2.2),
            marker=dict(color=marker_colors, size=marker_sizes, line=dict(width=1, color="#0f172a")),
            text=hover_texts,
            hovertemplate="%{text}<extra></extra>",
            name="PIMC 期望 IMP",
        )
    )

    # Vertical indicator for current step
    fig.add_vline(
        x=current_step,
        line_dash="dash",
        line_color="#4ade80",
        opacity=0.7,
    )

    fig.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#11161f",
        font=dict(color="#cbd5e1", size=11),
        margin=dict(l=40, r=20, t=18, b=32),
        height=240,
        xaxis=dict(title="出牌历史节点 (张数)", dtick=1, gridcolor="#1e293b"),
        yaxis=dict(title="期望 IMP", gridcolor="#1e293b"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )

    st.plotly_chart(fig, use_container_width=True, key="full_eval_curve_chart")

    # Quick jump selector
    j_col1, j_col2 = st.columns([3.0, 1.0])
    target_step = j_col1.select_slider(
        "跳转至历史节点",
        options=steps,
        value=current_step if current_step in steps else steps[-1],
        key="curve_jump_slider",
    )
    if j_col2.button("跳转", key="curve_jump_btn", use_container_width=True):
        if target_step != current_step:
            on_jump_step(target_step)

    # Decomposition table
    if decompositions:
        rows = []
        for d in decompositions:
            rows.append(
                {
                    "节点": f"{d.from_step}→{d.to_step}",
                    "出牌方": d.seat_acted,
                    "出牌": d.card_played,
                    "估值前": f"{d.v_before:+.2f}",
                    "估值后": f"{d.v_after:+.2f}",
                    "总变化": f"{d.total_delta:+.2f}",
                    "决策损失 (EIL)": f"{d.decision_loss:+.2f}",
                    "信息更新": f"{d.information_update:+.2f}",
                    "模型重估": f"{d.model_revaluation:+.2f}",
                    "评价": CLASSIFICATION_ZH.get(d.classification, d.classification),
                }
            )
        with st.expander("展开每步估值变化分解（决策失误 vs 新信息 vs 重采样误差）", expanded=False):
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
