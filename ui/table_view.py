"""Interactive bridge table view with strict hidden-hand isolation and DDS variation defense."""

from __future__ import annotations

from typing import Callable

import streamlit as st

from engine.cards import Card, Hand, SUITS_ORDER, Seat
from engine.game_state import FullDealRecord, PublicGameState


def _card_html(card: Card) -> str:
    cls = "bf-card-red" if card.suit.is_red else "bf-card-black"
    return f'<span class="bf-card-face {cls}">{card.pretty}</span>'


def _hand_html(hand: Hand) -> str:
    lines: list[str] = []
    for suit in SUITS_ORDER:
        cards = hand.suit_cards(suit)
        ranks_str = " ".join(c.rank.letter for c in cards) if cards else "—"
        color = "#f87171" if suit.is_red else "#e2e8f0"
        lines.append(
            f'<div><span style="color:{color};font-weight:700;">{suit.symbol}</span> {ranks_str}</div>'
        )
    return f'<div class="bf-hand-line">{"".join(lines)}</div>'


def _render_clickable_hand(
    seat: Seat,
    hand: Hand,
    legal_set: set[Card],
    is_active: bool,
    on_play_card: Callable[[Card], None],
    key_prefix: str,
) -> None:
    """Render a visible hand (Declarer or Dummy) with clickable legal card buttons."""
    if not is_active:
        st.markdown(_hand_html(hand), unsafe_allow_html=True)
        return

    for suit in SUITS_ORDER:
        suit_cards = hand.suit_cards(suit)
        if not suit_cards:
            continue
        cols = st.columns([0.6] + [1.0] * len(suit_cards) + [max(0.1, 8.0 - len(suit_cards))])
        suit_color = "#f87171" if suit.is_red else "#e2e8f0"
        cols[0].markdown(
            f'<div style="color:{suit_color};font-weight:700;padding-top:0.25rem;font-size:1.0rem;">{suit.symbol}</div>',
            unsafe_allow_html=True,
        )
        for idx, card in enumerate(suit_cards):
            is_legal = card in legal_set
            btn_type = "primary" if is_legal else "secondary"
            if cols[idx + 1].button(
                card.rank.letter,
                key=f"{key_prefix}_{seat.letter}_{card.code}",
                disabled=not is_legal,
                type=btn_type,
                use_container_width=True,
                help=f"打出 {card.pretty}" if is_legal else "不满足跟牌规则",
            ):
                on_play_card(card)


def _render_defender_box(
    seat: Seat,
    state: PublicGameState,
    full_record: FullDealRecord | None,
    reveal_hidden: bool,
    record_compatible: bool,
) -> None:
    is_active = state.current_seat == seat
    role = "首攻/左防 (LHO)" if seat == state.left_defender else "右防 (RHO)"
    active_cls = "bf-seat-active" if is_active else ""
    turn_tag = " ● 出牌" if is_active else ""
    st.markdown(
        f'<div class="bf-seat-label {active_cls}">{seat.zh_name} ({seat.letter}) · {role}{turn_tag}</div>',
        unsafe_allow_html=True,
    )

    voids = state.inferred_voids[seat]
    void_str = " ".join(s.symbol for s in SUITS_ORDER if s in voids) if voids else "无"
    rem_cnt = state.remaining_count(seat)

    if reveal_hidden and full_record is not None and record_compatible:
        true_rem = full_record.true_remaining_hand(seat, state)
        st.markdown(_hand_html(true_rem), unsafe_allow_html=True)
        st.caption(f"⚠ 真实暗手（仅复盘显示，未参与估值）· 已知缺门: {void_str}")
    else:
        backs = "🂠" * min(rem_cnt, 13)
        st.markdown(
            f'<div class="bf-hidden-hand">'
            f'<div>暗牌隐藏 ({rem_cnt} 张)</div>'
            f'<div style="letter-spacing:1px;font-size:0.9rem;color:#64748b;">{backs}</div>'
            f'<div>推断缺门: <span style="color:#fbbf24;">{void_str}</span></div>'
            f"</div>",
            unsafe_allow_html=True,
        )


def render_bridge_table(
    state: PublicGameState,
    full_record: FullDealRecord | None,
    reveal_hidden: bool,
    record_compatible: bool,
    on_play_card: Callable[[Card], None],
    on_undo: Callable[[], None],
    on_step_prev: Callable[[], None],
    on_step_next: Callable[[], None],
    on_jump_start: Callable[[], None],
    can_step_next: bool,
    on_dds_defense_play: Callable[[], None] | None = None,
) -> None:
    """Render the central N/E/S/W bridge table, current trick, status bar, and controls."""
    c = state.contract
    ns_tricks = state.declarer_tricks if c.is_declarer_ns else state.defense_tricks
    ew_tricks = state.defense_tricks if c.is_declarer_ns else state.declarer_tricks
    cur_str = (
        "牌局已结束"
        if state.is_finished
        else f"轮到 {state.current_seat.zh_name} ({state.current_seat.letter})"  # type: ignore[union-attr]
    )

    st.markdown(
        f"""
        <div class="bf-status-strip">
            <span>定约: <b>{c.pretty}</b></span>
            <span>局况: <b>{c.vulnerability.label}</b></span>
            <span>已赢墩: <b>NS {ns_tricks}</b> / <b>EW {ew_tricks}</b> (剩余 {state.remaining_tricks_total})</span>
            <span style="color:#4ade80;"><b>{cur_str}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if full_record is not None and not record_compatible:
        st.warning("⚠ 当前分支已脱离原牌谱真实暗手分布，已自动隐藏真实暗手并停用原牌谱自动防守。")

    legal_set = set(state.legal_moves())

    def render_seat(seat: Seat) -> None:
        known = state.known_hand_remaining(seat)
        if known is not None:
            role = "庄家 (Declarer)" if seat == state.declarer_seat else "明手 (Dummy)"
            is_active = state.current_seat == seat
            active_cls = "bf-seat-active" if is_active else ""
            turn_tag = " ● 点击出牌" if is_active else ""
            st.markdown(
                f'<div class="bf-seat-label {active_cls}">{seat.zh_name} ({seat.letter}) · {role}{turn_tag}</div>',
                unsafe_allow_html=True,
            )
            _render_clickable_hand(
                seat=seat,
                hand=known,
                legal_set=legal_set,
                is_active=is_active,
                on_play_card=on_play_card,
                key_prefix=f"card_step{state.step}",
            )
        else:
            _render_defender_box(seat, state, full_record, reveal_hidden, record_compatible)

    # Top: North
    render_seat(Seat.NORTH)

    # Middle row: West | Trick Center | East
    col_w, col_mid, col_e = st.columns([1.15, 1.1, 1.15])
    with col_w:
        render_seat(Seat.WEST)

    with col_mid:
        trick_map: dict[Seat, Card] = dict(state.current_trick.plays)
        showing_prev = False
        if not trick_map and state.completed_tricks:
            trick_map = dict(state.completed_tricks[-1].plays)
            showing_prev = True

        n_c = _card_html(trick_map[Seat.NORTH]) if Seat.NORTH in trick_map else ""
        w_c = _card_html(trick_map[Seat.WEST]) if Seat.WEST in trick_map else ""
        e_c = _card_html(trick_map[Seat.EAST]) if Seat.EAST in trick_map else ""
        s_c = _card_html(trick_map[Seat.SOUTH]) if Seat.SOUTH in trick_map else ""
        mid_label = (
            f"上一墩 ({len(state.completed_tricks)})"
            if showing_prev
            else f"第 {len(state.completed_tricks) + 1} 墩"
        )
        st.markdown(
            f"""
            <div class="bf-trick-grid">
                <div></div><div>{n_c}</div><div></div>
                <div>{w_c}</div>
                <div style="font-size:0.74rem;color:#64748b;font-family:monospace;">{mid_label}</div>
                <div>{e_c}</div>
                <div></div><div>{s_c}</div><div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_e:
        render_seat(Seat.EAST)

    # Bottom: South
    render_seat(Seat.SOUTH)

    # Defender manual input + replay / DDS defense simulator when it is a defender's turn
    if not state.is_finished and not state.is_declarer_turn:
        cur_seat = state.current_seat
        assert cur_seat is not None
        st.markdown("---")
        d_cols = st.columns([2.0, 1.0, 1.4])
        legal_def = state.legal_moves()
        options = [c.code for c in legal_def]
        labels = {c.code: c.pretty for c in legal_def}
        chosen_code = d_cols[0].selectbox(
            f"输入防守方 {cur_seat.zh_name}({cur_seat.letter}) 实际出牌",
            options=options,
            format_func=lambda code: labels[code],
            key=f"def_select_{state.step}",
        )
        if d_cols[1].button("确认出牌", key=f"def_play_btn_{state.step}", use_container_width=True):
            on_play_card(Card.from_str(chosen_code))
        if can_step_next:
            if d_cols[2].button(
                "▶ 按复盘记录出牌",
                key=f"def_replay_btn_{state.step}",
                type="primary",
                use_container_width=True,
            ):
                on_step_next()
        elif full_record is not None and record_compatible and on_dds_defense_play is not None:
            if d_cols[2].button(
                "🤖 按真实牌局 DDS 最优防守出牌",
                key=f"def_dds_btn_{state.step}",
                type="primary",
                use_container_width=True,
                help="仅在牌桌模拟器层使用四家真实牌通过 DDS 选出防守方应对牌，严禁传入庄家估值引擎。",
            ):
                on_dds_defense_play()

        # Also offer DDS optimal defense when on prefix if user wants to compare against recorded defense
        if can_step_next and full_record is not None and record_compatible and on_dds_defense_play is not None:
            if st.button(
                "🤖 改用真实牌局 DDS 最优防守出牌（变例探索）",
                key=f"def_dds_alt_btn_{state.step}",
                use_container_width=True,
            ):
                on_dds_defense_play()

    # Navigation bar
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    nav1, nav2, nav3, nav4 = st.columns(4)
    nav1.button("⏮ 首攻后", on_click=on_jump_start, disabled=state.step <= 1, use_container_width=True)
    nav2.button("◀ 上一张", on_click=on_step_prev, disabled=state.step == 0, use_container_width=True)
    nav3.button("↩ 撤销", on_click=on_undo, disabled=state.step == 0, use_container_width=True)
    nav4.button("下一张 ▶", on_click=on_step_next, disabled=not can_step_next, use_container_width=True)
