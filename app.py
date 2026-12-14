"""BridgeFish V0.2 — 桥牌期望 IMP 分析引擎 Streamlit 主程序."""

from __future__ import annotations

import threading
import streamlit as st

from engine.belief import (
    BeliefConstraints,
    DefenderConstraint,
    RestrictedChoiceWeighter,
    UniformWeighter,
    UnsatisfiableConstraintsError,
)
from engine.cards import (
    Card,
    Contract,
    Denom,
    DoubledState,
    Hand,
    SEATS_ORDER,
    SUITS_ORDER,
    Seat,
    Suit,
    Vulnerability,
    parse_card_sequence,
)
from engine.dds_adapter import OneStepInfoSetSolver, PIMCDDSAdapter
from engine.evaluator import (
    BenchmarkConfig,
    BridgeFishEvaluator,
    EvaluationConfig,
    NodeEvaluation,
    make_global_config_signature,
)
from engine.game_state import FullDealRecord, IllegalPlayError, PublicGameState
from engine.parsers import parse_lin_text_with_warnings, parse_pbn_text_with_warnings
from engine.sampler import CancelledError, SamplingError
from engine.statistics import EILThresholds, ValuationStepDecomposition
from examples.deals import get_example_deals
from ui.candidates_panel import render_candidates_panel
from ui.eval_bar import render_eval_bar
from ui.eval_curve import render_eval_curve
from ui.styles import inject_styles
from ui.table_view import render_bridge_table

st.set_page_config(
    page_title="BridgeFish V0.2 — 桥牌期望IMP分析引擎",
    page_icon="♠",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()

BIDDING_PRESETS: dict[str, dict] = {
    "无限制": {"hcp": (0, 37), "shape": ""},
    "1NT开叫 (15-17均型)": {"hcp": (15, 17), "shape": "balanced"},
    "自然一阶开叫 (12-20点)": {"hcp": (12, 20), "shape": ""},
    "弱二阻击 (6-10点)": {"hcp": (6, 10), "shape": ""},
    "Pass方 (0-11点)": {"hcp": (0, 11), "shape": ""},
}


@st.cache_resource
def get_evaluator(solver_mode: str = "pimc") -> BridgeFishEvaluator:
    if solver_mode == "infoset":
        return BridgeFishEvaluator(solver=OneStepInfoSetSolver(top_k=4), cache_capacity=512)
    return BridgeFishEvaluator(solver=PIMCDDSAdapter(), cache_capacity=512)


def _reset_constraint_widgets() -> None:
    """Clear all defender belief constraint widget keys so switching deals never leaks old constraints."""
    for seat in SEATS_ORDER:
        for prefix in ("hcp_", "fc_", "sh_", "preset_"):
            st.session_state.pop(f"{prefix}{seat.letter}", None)
        for suit in SUITS_ORDER:
            st.session_state.pop(f"sl_{seat.letter}_{suit.letter}", None)


def _apply_preset_for_seat(seat_letter: str) -> None:
    preset_name = st.session_state.get(f"preset_{seat_letter}", "无限制")
    cfg = BIDDING_PRESETS.get(preset_name, BIDDING_PRESETS["无限制"])
    st.session_state[f"hcp_{seat_letter}"] = cfg["hcp"]
    st.session_state[f"sh_{seat_letter}"] = cfg["shape"]
    for suit in SUITS_ORDER:
        st.session_state[f"sl_{seat_letter}_{suit.letter}"] = (0, 13)


def _init_session_state() -> None:
    if "initialized" in st.session_state:
        return
    examples = get_example_deals()
    first_name = next(iter(examples.keys()))
    first_rec = examples[first_name]
    st.session_state.initialized = True
    st.session_state.full_record = first_rec
    st.session_state.example_name = first_name
    st.session_state.public_state = first_rec.to_public_state(len(first_rec.play_sequence))
    st.session_state.benchmark = BenchmarkConfig(
        mode="manual",
        manual_ns_score=first_rec.benchmark_ns_score or 0,
        other_contract=first_rec.other_table_contract,
    )
    st.session_state.node_evals_by_step: dict[int, NodeEvaluation] = {}
    st.session_state.history_evals: list[NodeEvaluation] = []
    st.session_state.decompositions: list[ValuationStepDecomposition] = []
    st.session_state.last_global_config_sig: str = ""
    st.session_state.request_id = 0
    st.session_state.auto_eval = True
    st.session_state.last_error: str | None = None
    st.session_state.reveal_hidden = False
    st.session_state.imported_records: list[FullDealRecord] = []
    st.session_state.imported_index: int = 0
    st.session_state.import_notice: str | None = None
    st.session_state.import_warnings: list[str] = []


def _invalidate_evals() -> None:
    st.session_state.node_evals_by_step = {}
    st.session_state.history_evals = []
    st.session_state.decompositions = []
    st.session_state.request_id += 1
    st.session_state.last_error = None


def _load_record(rec: FullDealRecord, initial_step: int | None = None) -> None:
    step = len(rec.play_sequence) if initial_step is None else initial_step
    st.session_state.full_record = rec
    st.session_state.public_state = rec.to_public_state(step)
    st.session_state.benchmark = BenchmarkConfig(
        mode="manual",
        manual_ns_score=rec.benchmark_ns_score or 0,
        other_contract=rec.other_table_contract,
    )
    _reset_constraint_widgets()
    _invalidate_evals()


def _render_sidebar() -> tuple[EvaluationConfig, BenchmarkConfig, BeliefConstraints, str]:
    st.sidebar.markdown("### ♠ BridgeFish V0.2 控制台")

    # 1. Input Source Tabs
    tab_ex, tab_man, tab_imp = st.sidebar.tabs(["示例牌局", "手动输入", "PBN/LIN导入"])

    examples = get_example_deals()
    with tab_ex:
        ex_names = list(examples.keys())
        cur_idx = (
            ex_names.index(st.session_state.example_name)
            if st.session_state.example_name in ex_names
            else 0
        )
        chosen_ex = st.selectbox("选择内置理论/经典牌例", ex_names, index=cur_idx)
        rec_preview = examples[chosen_ex]
        st.caption(rec_preview.description)
        if st.button("载入此牌局", type="primary", use_container_width=True):
            st.session_state.example_name = chosen_ex
            _load_record(rec_preview)
            st.rerun()

    with tab_man:
        state_cur: PublicGameState = st.session_state.public_state
        with st.form("manual_deal_form"):
            dec_seat = st.selectbox(
                "庄家位置",
                options=[Seat.SOUTH, Seat.NORTH, Seat.EAST, Seat.WEST],
                index=[Seat.SOUTH, Seat.NORTH, Seat.EAST, Seat.WEST].index(state_cur.declarer_seat),
                format_func=lambda s: f"{s.zh_name} ({s.letter})",
            )
            c1, c2, c3 = st.columns(3)
            level = c1.number_input("阶数", min_value=1, max_value=7, value=state_cur.contract.level)
            denom = c2.selectbox(
                "将牌",
                options=[Denom.SPADES, Denom.HEARTS, Denom.DIAMONDS, Denom.CLUBS, Denom.NT],
                index=state_cur.contract.denom.value,
                format_func=lambda d: d.symbol,
            )
            doubled = c3.selectbox(
                "加倍",
                options=[DoubledState.UNDOUBLED, DoubledState.DOUBLED, DoubledState.REDOUBLED],
                index=state_cur.contract.doubled.value,
                format_func=lambda d: d.suffix or "无",
            )
            vul = st.selectbox(
                "局况",
                options=[Vulnerability.NONE, Vulnerability.NS, Vulnerability.EW, Vulnerability.BOTH],
                index=state_cur.contract.vulnerability.value,
                format_func=lambda v: v.label,
            )
            dec_pbn = st.text_input(
                "庄家13张手牌 (PBN: S.H.D.C)",
                value=state_cur.declarer_initial_hand.to_pbn(),
            )
            dum_pbn = st.text_input(
                "明手13张手牌 (PBN: S.H.D.C)",
                value=state_cur.dummy_initial_hand.to_pbn(),
            )
            existing_plays = " ".join(c.code for _, c in state_cur.play_history)
            plays_str = st.text_input(
                "首攻及已出牌序列 (空格分隔，如 HJ H3 H5 HA)",
                value=existing_plays,
            )
            submitted = st.form_submit_button("应用手动输入", use_container_width=True)
            if submitted:
                try:
                    d_hand = Hand.from_pbn(dec_pbn)
                    m_hand = Hand.from_pbn(dum_pbn)
                    contract = Contract(
                        level=int(level),
                        denom=denom,
                        declarer=dec_seat,
                        doubled=doubled,
                        vulnerability=vul,
                    )
                    new_state = PublicGameState(contract, d_hand, m_hand)
                    for card in parse_card_sequence(plays_str):
                        new_state = new_state.play(card)
                    st.session_state.full_record = None
                    st.session_state.public_state = new_state
                    _reset_constraint_widgets()
                    _invalidate_evals()
                    st.rerun()
                except Exception as exc:
                    st.error(f"输入验证失败：{exc}")

    with tab_imp:
        fmt = st.radio("文件格式", ["PBN", "LIN"], horizontal=True)
        uploaded = st.file_uploader("上传 PBN 或 LIN 文件", type=["pbn", "lin", "txt"])
        raw_text = st.text_area("或直接粘贴 PBN / LIN 文本（支持多副牌）", height=100)
        if st.button("解析并导入", use_container_width=True):
            content = uploaded.read().decode("utf-8", errors="ignore") if uploaded else raw_text
            try:
                recs, warns = (
                    parse_pbn_text_with_warnings(content)
                    if fmt == "PBN"
                    else parse_lin_text_with_warnings(content)
                )
                st.session_state.imported_records = recs
                st.session_state.imported_index = 0
                st.session_state.import_notice = (
                    f"已导入 {len(recs)} 副有效牌局（真实暗手已严格隔离）。"
                )
                st.session_state.import_warnings = warns
                rec0 = recs[0]
                start_step = 1 if len(rec0.play_sequence) >= 1 else 0
                _load_record(rec0, initial_step=start_step)
                st.rerun()
            except Exception as exc:
                st.error(f"解析失败：{exc}")

        if st.session_state.import_notice:
            st.success(st.session_state.import_notice)
        if st.session_state.import_warnings:
            with st.expander(f"导入跳过提示 ({len(st.session_state.import_warnings)} 条)"):
                for w in st.session_state.import_warnings:
                    st.caption(f"• {w}")

        imported: list[FullDealRecord] = st.session_state.imported_records
        if imported:
            board_idx = st.selectbox(
                f"切换已导入牌局（共 {len(imported)} 副）",
                options=list(range(len(imported))),
                index=min(st.session_state.imported_index, len(imported) - 1),
                format_func=lambda i: f"{imported[i].title or f'Board {i + 1}'} · {imported[i].contract.pretty}",
                key="imported_board_selector",
            )
            if st.button("载入所选牌号", use_container_width=True):
                st.session_state.imported_index = board_idx
                rec_sel = imported[board_idx]
                start_step = 1 if len(rec_sel.play_sequence) >= 1 else 0
                _load_record(rec_sel, initial_step=start_step)
                st.rerun()

    # 2. Benchmark Configuration
    st.sidebar.markdown("---")
    st.sidebar.markdown("#### 另一桌基准得分")
    bm_mode = st.sidebar.radio(
        "基准模式",
        options=["manual", "dds_contract"],
        index=0 if st.session_state.benchmark.mode == "manual" else 1,
        format_func=lambda m: (
            "手动输入基准分 (默认·赛后对比)" if m == "manual" else "研究模式 (另一桌定约 DDS)"
        ),
    )
    if bm_mode == "manual":
        manual_score = st.sidebar.number_input(
            "另一桌南北视角得分 (NS)",
            min_value=-4000,
            max_value=4000,
            step=10,
            value=int(st.session_state.benchmark.manual_ns_score),
            help="例如另一桌 4♠+2 (NS有局) 输入 680；若东西方做庄成约输入负数。",
        )
        benchmark = BenchmarkConfig(
            mode="manual",
            manual_ns_score=int(manual_score),
            other_contract=st.session_state.benchmark.other_contract,
        )
    else:
        cur_c = st.session_state.public_state.contract
        oc_prev = st.session_state.benchmark.other_contract or cur_c
        oc1, oc2, oc3, oc4 = st.sidebar.columns(4)
        o_lvl = oc1.number_input("阶", 1, 7, oc_prev.level, key="bm_olvl")
        o_den = oc2.selectbox(
            "将",
            options=[Denom.SPADES, Denom.HEARTS, Denom.DIAMONDS, Denom.CLUBS, Denom.NT],
            index=oc_prev.denom.value,
            format_func=lambda d: d.symbol,
            key="bm_oden",
        )
        o_dbl = oc3.selectbox(
            "倍",
            options=[DoubledState.UNDOUBLED, DoubledState.DOUBLED, DoubledState.REDOUBLED],
            index=oc_prev.doubled.value,
            format_func=lambda d: d.suffix or "无",
            key="bm_odbl",
        )
        o_dec = oc4.selectbox(
            "庄",
            options=[Seat.SOUTH, Seat.NORTH, Seat.EAST, Seat.WEST],
            index=[Seat.SOUTH, Seat.NORTH, Seat.EAST, Seat.WEST].index(oc_prev.declarer),
            format_func=lambda s: s.letter,
            key="bm_odec",
        )
        other_contract = Contract(
            level=int(o_lvl),
            denom=o_den,
            declarer=o_dec,
            doubled=o_dbl,
            vulnerability=cur_c.vulnerability,
        )
        benchmark = BenchmarkConfig(
            mode="dds_contract",
            manual_ns_score=st.session_state.benchmark.manual_ns_score,
            other_contract=other_contract,
        )
    st.session_state.benchmark = benchmark

    # 3. Belief Constraints & Bayesian Weighter
    st.sidebar.markdown("---")
    with st.sidebar.expander("贝叶斯信念与条件发牌约束", expanded=False):
        st_cur: PublicGameState = st.session_state.public_state
        lho = st_cur.left_defender
        rho = st_cur.right_defender
        st.caption("约束均作用于防守方**原始13张手牌**（未跟牌缺门已自动加入）。")

        weighter_mode = st.radio(
            "先验权重模型",
            options=["uniform", "restricted_choice"],
            format_func=lambda m: (
                "均匀先验 (Uniform)"
                if m == "uniform"
                else "限制性选择贝叶斯修正 (Restricted Choice)"
            ),
            key="weighter_mode_radio",
        )
        weighter = (
            RestrictedChoiceWeighter() if weighter_mode == "restricted_choice" else UniformWeighter()
        )

        if st.button("🔄 重置全部约束", use_container_width=True):
            _reset_constraint_widgets()
            _invalidate_evals()
            st.rerun()

        def _seat_constraint_ui(seat: Seat, tag: str) -> DefenderConstraint:
            st.markdown(f"**{seat.zh_name} ({seat.letter}) · {tag}**")
            st.selectbox(
                f"{seat.letter} 常见叫牌快速预设",
                options=list(BIDDING_PRESETS.keys()),
                key=f"preset_{seat.letter}",
                on_change=_apply_preset_for_seat,
                args=(seat.letter,),
            )
            hcp_rng = st.slider(
                f"{seat.letter} 大牌点 (HCP)", 0, 37, (0, 37), key=f"hcp_{seat.letter}"
            )
            suit_lens: dict[Suit, tuple[int, int]] = {}
            sc1, sc2 = st.columns(2)
            for idx, suit in enumerate(SUITS_ORDER):
                col = sc1 if idx % 2 == 0 else sc2
                suit_lens[suit] = col.slider(
                    f"{seat.letter} {suit.symbol}",
                    0,
                    13,
                    (0, 13),
                    key=f"sl_{seat.letter}_{suit.letter}",
                )
            fixed_str = st.text_input(
                f"{seat.letter} 必持关键牌 (如 HQ SK)", value="", key=f"fc_{seat.letter}"
            )
            shape_str = st.text_input(
                f"{seat.letter} 牌型限制 (如 5-3-3-2 或 balanced)",
                value="",
                key=f"sh_{seat.letter}",
            )
            fixed_cards = (
                frozenset(parse_card_sequence(fixed_str)) if fixed_str.strip() else frozenset()
            )
            shapes = tuple(s.strip() for s in shape_str.split(",") if s.strip())
            return DefenderConstraint(
                suit_lengths=suit_lens,
                hcp_range=hcp_rng,
                fixed_cards=fixed_cards,
                allowed_shapes=shapes,
            )

        try:
            c_lho = _seat_constraint_ui(lho, "LHO")
            st.markdown("---")
            c_rho = _seat_constraint_ui(rho, "RHO")
            constraints = BeliefConstraints(
                by_seat={lho: c_lho, rho: c_rho},
                weighter=weighter,
            )
        except Exception as exc:
            st.error(f"约束无效：{exc}")
            constraints = BeliefConstraints(weighter=weighter)

    # 4. Engine Settings
    st.sidebar.markdown("---")
    st.sidebar.markdown("#### 引擎与采样设置")
    solver_mode = st.sidebar.radio(
        "求解算法模式",
        options=["pimc", "infoset"],
        format_func=lambda m: (
            "PIMC + DDS (快速默认)"
            if m == "pimc"
            else "一步信息集前瞻 (缓解 Strategy Fusion)"
        ),
        key="solver_mode_radio",
    )
    mode_preset = st.sidebar.radio(
        "蒙特卡洛样本数",
        options=[500, 2000, 10000],
        index=0,
        format_func=lambda n: {
            500: "快速模式 (500 副)",
            2000: "标准模式 (2,000 副)",
            10000: "深度模式 (10,000 副)",
        }[n],
    )
    seed = int(st.sidebar.number_input("随机种子 (可复现)", min_value=0, max_value=999999, value=42))
    group_eq = st.sidebar.checkbox("合并完全等价出牌", value=True)

    with st.sidebar.expander("失误评价阈值 (EIL)", expanded=False):
        t_exc = st.number_input("Excellent 上限", 0.05, 1.0, 0.20, 0.05)
        t_good = st.number_input("Good 上限", 0.10, 2.0, 0.50, 0.05)
        t_inacc = st.number_input("Inaccuracy 上限", 0.20, 3.0, 1.00, 0.10)
        t_mis = st.number_input("Mistake 上限", 0.50, 10.0, 3.00, 0.25)

    thresholds = EILThresholds(
        excellent_max=float(t_exc),
        good_max=float(t_good),
        inaccuracy_max=float(t_inacc),
        mistake_max=float(t_mis),
    )

    full_rec: FullDealRecord | None = st.session_state.full_record
    cur_state: PublicGameState = st.session_state.public_state
    rec_compat = full_rec is not None and full_rec.is_compatible_with_play_history(cur_state)
    if full_rec is not None:
        if rec_compat:
            st.session_state.reveal_hidden = st.sidebar.checkbox(
                "显示真实暗手（仅复盘对照，严禁参与估值）",
                value=st.session_state.reveal_hidden,
            )
        else:
            st.session_state.reveal_hidden = False
            st.sidebar.caption("⚠ 当前变例已脱离原牌谱真实暗手，暗手展示已自动关闭。")

    eval_cfg = EvaluationConfig(
        n_samples=int(mode_preset),
        seed=seed,
        group_equivalents=group_eq,
        thresholds=thresholds,
    )
    return eval_cfg, benchmark, constraints, solver_mode


def _run_node_eval(
    evaluator: BridgeFishEvaluator,
    state: PublicGameState,
    benchmark: BenchmarkConfig,
    constraints: BeliefConstraints,
    config: EvaluationConfig,
) -> NodeEvaluation | None:
    req_id = st.session_state.request_id + 1
    st.session_state.request_id = req_id
    cancel_event = threading.Event()

    prog = st.progress(0.0, text="正在准备条件发牌与 DDS 批量求解...")
    try:
        res = evaluator.evaluate_node(
            state=state,
            benchmark=benchmark,
            constraints=constraints,
            config=config,
            request_id=req_id,
            cancel_event=cancel_event,
            progress_callback=lambda frac, msg: prog.progress(min(1.0, max(0.0, frac)), text=msg),
        )
        prog.empty()
        if res.request_id == st.session_state.request_id and res.state_key == state.cache_key():
            st.session_state.node_evals_by_step[state.step] = res
            st.session_state.last_error = None
            return res
        return None
    except (UnsatisfiableConstraintsError, SamplingError) as exc:
        prog.empty()
        st.session_state.last_error = str(exc)
        return None
    except CancelledError:
        prog.empty()
        st.session_state.last_error = "计算已被用户中止。"
        return None


def main() -> None:
    _init_session_state()
    eval_cfg, benchmark, constraints, solver_mode = _render_sidebar()
    evaluator = get_evaluator(solver_mode)
    state: PublicGameState = st.session_state.public_state
    full_rec: FullDealRecord | None = st.session_state.full_record
    record_compatible = full_rec is not None and full_rec.is_compatible_with_play_history(state)
    if not record_compatible:
        st.session_state.reveal_hidden = False

    # Global configuration signature guard: automatically invalidate stale node & curve evals
    global_cfg_sig = make_global_config_signature(
        state=state,
        benchmark=benchmark,
        constraints=constraints,
        config=eval_cfg,
        solver=evaluator.solver,
    )
    if st.session_state.last_global_config_sig != global_cfg_sig:
        st.session_state.last_global_config_sig = global_cfg_sig
        _invalidate_evals()

    algo_badge = (
        "一步信息集前瞻 (InfoSet)" if solver_mode == "infoset" else "PIMC 近似期望 IMP"
    )
    st.markdown(
        f"""
        <div class="bf-header">
            <div>
                <span class="bf-title">♠ BridgeFish V0.2</span>
                <span class="bf-badge bf-badge-pimc">{algo_badge}</span>
                <span class="bf-badge bf-badge-bm">{benchmark.label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if full_rec is not None and full_rec.notes:
        st.caption(f"📌 牌例说明：{full_rec.notes}")

    # Action callbacks
    def on_play_card(card: Card) -> None:
        try:
            st.session_state.public_state = state.play(card)
            st.session_state.request_id += 1
            st.session_state.last_error = None
            st.rerun()
        except IllegalPlayError as exc:
            st.error(f"非法出牌：{exc}")

    def on_undo() -> None:
        if state.step > 0:
            st.session_state.public_state = state.undo(1)
            st.session_state.request_id += 1
            st.rerun()

    def on_step_prev() -> None:
        if state.step > 0:
            st.session_state.public_state = state.at_step(state.step - 1)
            st.session_state.request_id += 1
            st.rerun()

    can_step_next = False
    next_replay_card: Card | None = None
    if full_rec is not None and state.step < len(full_rec.play_sequence):
        prefix_matches = all(
            c == full_rec.play_sequence[i] for i, (_, c) in enumerate(state.play_history)
        )
        if prefix_matches:
            can_step_next = True
            next_replay_card = full_rec.play_sequence[state.step]

    def on_step_next() -> None:
        if can_step_next and next_replay_card is not None:
            on_play_card(next_replay_card)

    def on_dds_defense_play() -> None:
        if full_rec is not None and record_compatible:
            try:
                def_card = full_rec.choose_dds_defense_card(state)
                on_play_card(def_card)
            except Exception as exc:
                st.error(f"DDS 自动防守失败：{exc}")

    def on_jump_start() -> None:
        target = 1 if state.step >= 1 else 0
        st.session_state.public_state = state.at_step(target)
        st.session_state.request_id += 1
        st.rerun()

    def on_jump_step(target_step: int) -> None:
        if target_step <= state.step:
            st.session_state.public_state = state.at_step(target_step)
        elif full_rec is not None and target_step <= len(full_rec.play_sequence):
            st.session_state.public_state = full_rec.to_public_state(target_step)
        st.session_state.request_id += 1
        st.rerun()

    # Check if we already have an up-to-date evaluation for this exact node & config signature
    cur_eval: NodeEvaluation | None = st.session_state.node_evals_by_step.get(state.step)
    needs_eval = (
        cur_eval is None
        or cur_eval.state_key != state.cache_key()
        or cur_eval.config_signature != global_cfg_sig
    )

    act1, act2, act3 = st.columns([1.2, 1.4, 3.0])
    force_eval = act1.button("⚡ 评估当前节点", type="primary", use_container_width=True)
    run_full_curve = act2.button("📈 分析整副牌估值曲线", use_container_width=True)
    if act3.button("清空缓存并重算", use_container_width=False):
        evaluator.clear_cache()
        _invalidate_evals()
        force_eval = True

    if (needs_eval and st.session_state.auto_eval and state.step >= 1) or force_eval:
        cur_eval = _run_node_eval(evaluator, state, benchmark, constraints, eval_cfg)

    if run_full_curve:
        prog = st.progress(0.0, text="正在逐节点分析整副牌估值曲线...")
        try:
            target_state = state
            if full_rec is not None and len(full_rec.play_sequence) > state.step:
                prefix_ok = all(
                    c == full_rec.play_sequence[i] for i, (_, c) in enumerate(state.play_history)
                )
                if prefix_ok:
                    target_state = full_rec.to_public_state(len(full_rec.play_sequence))
            evals, decomps = evaluator.evaluate_history(
                full_state=target_state,
                benchmark=benchmark,
                constraints=constraints,
                config=eval_cfg,
                start_step=1 if target_state.step >= 1 else 0,
                progress_callback=lambda f, m: prog.progress(min(1.0, max(0.0, f)), text=m),
            )
            prog.empty()
            st.session_state.history_evals = evals
            st.session_state.decompositions = decomps
            for ev in evals:
                st.session_state.node_evals_by_step[ev.step] = ev
            cur_eval = st.session_state.node_evals_by_step.get(state.step, cur_eval)
        except Exception as exc:
            prog.empty()
            st.session_state.last_error = str(exc)

    if st.session_state.last_error:
        st.error(f"计算错误：{st.session_state.last_error}")

    # Main 3-column layout: Left Eval Bar | Center Bridge Table | Right Candidates
    col_bar, col_table, col_cands = st.columns([0.55, 2.35, 2.30], gap="medium")

    with col_bar:
        render_eval_bar(cur_eval, clamp_limit=16.0)

    with col_table:
        render_bridge_table(
            state=state,
            full_record=full_rec,
            reveal_hidden=st.session_state.reveal_hidden,
            record_compatible=record_compatible,
            on_play_card=on_play_card,
            on_undo=on_undo,
            on_step_prev=on_step_prev,
            on_step_next=on_step_next,
            on_jump_start=on_jump_start,
            can_step_next=can_step_next,
            on_dds_defense_play=on_dds_defense_play,
        )

    with col_cands:
        render_candidates_panel(
            cur_eval,
            step=state.step,
            on_play_card=on_play_card if state.is_declarer_turn else None,
        )

    # Bottom: Full-hand valuation curve + Quality summary + Markdown export
    st.markdown("---")
    curve_evals = st.session_state.history_evals
    if not curve_evals and st.session_state.node_evals_by_step:
        curve_evals = [
            st.session_state.node_evals_by_step[k]
            for k in sorted(st.session_state.node_evals_by_step.keys())
        ]
    render_eval_curve(
        state=state,
        history_evals=curve_evals,
        decompositions=st.session_state.decompositions,
        current_step=state.step,
        on_jump_step=on_jump_step,
        deal_title=full_rec.title if full_rec is not None else "",
    )


if __name__ == "__main__":
    main()
