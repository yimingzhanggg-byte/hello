"""Right-hand candidate actions evaluation table, quick-play button, and outcome distribution charts."""

from __future__ import annotations

from typing import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine.cards import Card
from engine.evaluator import CandidateEvaluation, NodeEvaluation
from engine.statistics import CLASSIFICATION_ZH


def _make_bar_chart(
    dist: dict[int, float],
    title: str,
    x_label: str,
    bar_color: str,
    highlight_zero: bool = False,
) -> go.Figure:
    xs = sorted(dist.keys())
    ys = [dist[x] * 100.0 for x in xs]
    colors = []
    for x in xs:
        if highlight_zero:
            colors.append("#4ade80" if x > 0 else ("#94a3b8" if x == 0 else "#f87171"))
        else:
            colors.append(bar_color)

    fig = go.Figure(
        data=[
            go.Bar(
                x=[str(x) for x in xs],
                y=ys,
                marker_color=colors,
                hovertemplate=f"{x_label}: %{{x}}<br>概率: %{{y:.1f}}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=12, color="#e2e8f0")),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#11161f",
        font=dict(color="#cbd5e1", size=11),
        margin=dict(l=32, r=12, t=32, b=28),
        height=195,
        xaxis=dict(title=x_label, gridcolor="#1e293b"),
        yaxis=dict(title="概率 (%)", gridcolor="#1e293b"),
    )
    return fig


def render_candidates_panel(
    node_eval: NodeEvaluation | None,
    step: int = 0,
    on_play_card: Callable[[Card], None] | None = None,
) -> None:
    """Render candidate move table, one-click play, distributions (Tricks / IMP / Raw Score), and telemetry."""
    st.markdown("#### 候选动作评估")

    if node_eval is None:
        if step == 0:
            st.info(
                "当前尚未输入首攻：请在中央牌桌下方输入防守方首攻牌，"
                "或点击顶部 **「⚡ 评估当前节点」** 查看首攻前局面估值。"
            )
        else:
            st.info("点击顶部 **「⚡ 评估当前节点」** 以查看蒙特卡洛期望 IMP 估值。")
        return

    if node_eval.is_finished:
        st.success(
            f"终局精确结果：庄家共得 {int(node_eval.expected_tricks)} 墩，"
            f"IMP = **{node_eval.value_imp:+.2f}**"
        )
        return

    if not node_eval.is_declarer_turn:
        st.info(
            f"当前轮到防守方 **{node_eval.current_seat.zh_name} ({node_eval.current_seat.letter})** 出牌。\n\n"
            f"本版本仅评价庄家/明手决策，不对防守方出牌进行失误评分。"
            f"当前局面估值：**{node_eval.value_imp:+.2f} IMP** "
            f"(成约率 {node_eval.make_prob:.1%}, 期望墩数 {node_eval.expected_tricks:.2f})。"
        )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                _make_bar_chart(node_eval.tricks_distribution, "局面赢墩分布", "总赢墩", "#60a5fa"),
                use_container_width=True,
                key=f"def_tr_{node_eval.step}",
            )
        with c2:
            st.plotly_chart(
                _make_bar_chart(
                    node_eval.imp_distribution, "局面 IMP 分布", "IMP", "#60a5fa", highlight_zero=True
                ),
                use_container_width=True,
                key=f"def_imp_{node_eval.step}",
            )
        _render_telemetry(node_eval)
        return

    rows = []
    for cand in node_eval.candidates:
        sig_text = (
            "最佳基准"
            if cand.classification == "Best"
            else ("显著" if cand.paired.is_significant else "差异不显著")
        )
        rows.append(
            {
                "出牌": cand.display_card,
                "期望IMP": f"{cand.expected_imp:+.2f}",
                "IMP损失": f"{cand.eil:.2f}",
                "成约率": f"{cand.make_prob:.1%}",
                "期望墩数": f"{cand.expected_tricks:.2f}",
                "统计检验": sig_text,
                "评价": CLASSIFICATION_ZH.get(cand.classification, cand.classification),
            }
        )

    df = pd.DataFrame(rows)

    def _highlight_best(row: pd.Series) -> list[str]:
        if row["评价"].startswith("最佳"):
            return ["background-color: #123322; color: #86efac; font-weight: 700;"] * len(row)
        if "漏着" in row["评价"]:
            return ["background-color: #3a1619; color: #fca5a5;"] * len(row)
        if "失误" in row["评价"]:
            return ["background-color: #362413; color: #fdba74;"] * len(row)
        return [""] * len(row)

    st.dataframe(
        df.style.apply(_highlight_best, axis=1),
        use_container_width=True,
        hide_index=True,
        height=min(310, 42 + 35 * len(rows)),
    )

    if node_eval.candidates:
        cand_labels = [c.display_card for c in node_eval.candidates]
        sel_col, play_col = st.columns([3.0, 1.35])
        selected_idx = sel_col.selectbox(
            "选择候选出牌查看分布与统计误差",
            options=list(range(len(cand_labels))),
            format_func=lambda i: (
                f"{cand_labels[i]}  (E[IMP] {node_eval.candidates[i].expected_imp:+.2f}, "
                f"EIL {node_eval.candidates[i].eil:.2f})"
            ),
            key=f"cand_detail_{node_eval.step}",
        )
        cand: CandidateEvaluation = node_eval.candidates[selected_idx]

        if on_play_card is not None:
            play_col.markdown("<div style='height:1.68rem;'></div>", unsafe_allow_html=True)
            if play_col.button(
                f"▶ 打出 {cand.card.pretty}",
                key=f"play_cand_btn_{node_eval.step}_{selected_idx}",
                type="primary",
                use_container_width=True,
                help=f"立即在牌桌上打出此候选牌 {cand.card.pretty}",
            ):
                on_play_card(cand.card)

        m1, m2, m3 = st.columns(3)
        m1.metric("95% 置信区间", f"[{cand.ci_95[0]:+.2f}, {cand.ci_95[1]:+.2f}]", f"SE ±{cand.se_imp:.3f}")
        m2.metric(
            "配对差 (相对最佳)",
            f"{cand.paired.diff_mean:.3f} IMP",
            f"SE ±{cand.paired.se:.3f} (p={cand.paired.p_value:.3f})",
        )
        m3.metric(
            "成约率 / 期望墩",
            f"{cand.make_prob:.1%}",
            f"{cand.expected_tricks:.2f} 墩",
        )

        dist_view = st.radio(
            "右侧分布图类型",
            options=["IMP 分布", "原始得分分布 (NS)"],
            horizontal=True,
            key=f"dist_view_{node_eval.step}",
            label_visibility="collapsed",
        )

        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(
                _make_bar_chart(
                    cand.tricks_distribution,
                    f"{cand.display_card} · 最终赢墩分布",
                    "庄家总赢墩",
                    "#38bdf8",
                ),
                use_container_width=True,
                key=f"tr_dist_{node_eval.step}_{selected_idx}",
            )
        with ch2:
            if dist_view == "IMP 分布":
                st.plotly_chart(
                    _make_bar_chart(
                        cand.imp_distribution,
                        f"{cand.display_card} · IMP 分布",
                        "庄家视角 IMP",
                        "#38bdf8",
                        highlight_zero=True,
                    ),
                    use_container_width=True,
                    key=f"imp_dist_{node_eval.step}_{selected_idx}",
                )
            else:
                st.plotly_chart(
                    _make_bar_chart(
                        cand.score_distribution,
                        f"{cand.display_card} · 原始得分分布 (NS)",
                        "NS 复式得分",
                        "#a78bfa",
                        highlight_zero=True,
                    ),
                    use_container_width=True,
                    key=f"score_dist_{node_eval.step}_{selected_idx}",
                )

    _render_telemetry(node_eval)


def _render_telemetry(node_eval: NodeEvaluation) -> None:
    is_infoset = "信息集" in node_eval.method_label
    note = (
        "注：当前启用一步信息集前瞻（对下一步庄家决策强制信息集一致，显著缓解 Strategy Fusion 偏差）。"
        if is_infoset
        else "⚠ 注：当前采用 PIMC+DDS 近似（存在 Strategy Fusion 偏差，并非真实单明手严格上界或最优值）。"
    )
    st.markdown(
        f"""
        <div class="bf-telemetry">
            算法: <b>{node_eval.method_label}</b><br>
            有效样本: <b>{node_eval.n_effective:.0f}</b> / {node_eval.n_requested}
            (接受率 {node_eval.acceptance_rate:.1%}) ·
            耗时: <b>{node_eval.elapsed_ms:.0f} ms</b> ·
            随机种子: <b>{node_eval.seed}</b> ·
            标准误: <b>±{node_eval.value_se:.3f} IMP</b><br>
            <span style="color:#fbbf24;">{note}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
