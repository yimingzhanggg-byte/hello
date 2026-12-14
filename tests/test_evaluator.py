"""Unit tests for PIMC evaluator: EIL, declarer sign, hidden-hand isolation, and DDS trick stitching."""

from __future__ import annotations

import pytest

from engine.cards import Card, Contract, Denom, Hand, Seat, Vulnerability, parse_card_sequence
from engine.evaluator import BenchmarkConfig, BridgeFishEvaluator, EvaluationConfig
from engine.game_state import FullDealRecord, PublicGameState


def test_hidden_information_isolation():
    """Two FullDealRecords with completely different East/West hands MUST produce
    bit-for-bit identical PublicGameState and identical evaluation outputs."""
    south = Hand.from_pbn("AQ654.AK2.A32.A2")
    north = Hand.from_pbn("873.Q54.KQ4.K543")
    contract = Contract(level=6, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.BOTH)

    rec_a = FullDealRecord(
        hands={
            Seat.SOUTH: south,
            Seat.NORTH: north,
            Seat.WEST: Hand.from_pbn("KT2.JT98.JT9.QJ9"),
            Seat.EAST: Hand.from_pbn("J9.763.8765.T876"),
        },
        contract=contract,
        play_sequence=tuple(parse_card_sequence("CQ C3 C6 CA")),
    )
    # Swap almost all remaining cards between West and East (keeping CQ in West and C6 in East)
    rec_b = FullDealRecord(
        hands={
            Seat.SOUTH: south,
            Seat.NORTH: north,
            Seat.WEST: Hand.from_pbn("J9.763.8765.QT87"),
            Seat.EAST: Hand.from_pbn("KT2.JT98.JT9.J96"),
        },
        contract=contract,
        play_sequence=tuple(parse_card_sequence("CQ C3 C6 CA")),
    )

    pub_a = rec_a.to_public_state(4)
    pub_b = rec_b.to_public_state(4)
    assert pub_a.cache_key() == pub_b.cache_key()

    ev = BridgeFishEvaluator()
    bm = BenchmarkConfig(mode="manual", manual_ns_score=680)
    cfg = EvaluationConfig(n_samples=60, seed=42)
    res_a = ev.evaluate_node(pub_a, benchmark=bm, config=cfg, use_cache=False)
    res_b = ev.evaluate_node(pub_b, benchmark=bm, config=cfg, use_cache=False)

    assert res_a.value_imp == res_b.value_imp
    assert [(c.card, c.expected_imp, c.eil) for c in res_a.candidates] == [
        (c.card, c.expected_imp, c.eil) for c in res_b.candidates
    ]


def test_candidate_eil_and_dds_trick_stitching():
    """Verify DDS remaining tricks + already-won tricks = exact total tricks,
    and EIL = V(I) - Q(I, a) >= 0 with best move having EIL == 0."""
    # Endgame-like state: 4 tricks already played (3 won by NS, 1 by EW)
    south = Hand.from_pbn("AKQJ5.Q32.A43.A3")
    north = Hand.from_pbn("842.754.K2.K7652")
    contract = Contract(level=4, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.NONE)
    st = PublicGameState(contract, south, north)
    # 3 heart tricks won by EW (3 defense tricks), then trick 4 won by South?
    # Actually HK, HA, HJ: West wins 2, South wins 3rd (HQ) -> 1 declarer trick, 2 defense tricks
    for c in parse_card_sequence("HK H4 H6 H2 HA H5 H9 H3 HJ H7 HT HQ"):
        st = st.play(c)

    assert st.declarer_tricks == 1
    assert st.defense_tricks == 2
    assert st.remaining_tricks_total == 10

    ev = BridgeFishEvaluator()
    res = ev.evaluate_node(
        st,
        benchmark=BenchmarkConfig(mode="manual", manual_ns_score=420),
        config=EvaluationConfig(n_samples=80, seed=42),
    )

    assert len(res.candidates) > 1
    # Best candidate has EIL == 0 and expected_imp == value_imp
    best = res.candidates[0]
    assert best.eil == pytest.approx(0.0)
    assert best.expected_imp == pytest.approx(res.value_imp)

    # Every candidate's tricks distribution must lie in [declarer_tricks, declarer_tricks + remaining_tricks_total]
    for cand in res.candidates:
        assert cand.eil == pytest.approx(max(0.0, res.value_imp - cand.expected_imp))
        for t in cand.tricks_distribution:
            assert 1 <= t <= 11


def test_ew_declarer_sign_symmetry():
    """Rotating the exact same deal so East is declarer (and flipping benchmark NS sign)
    MUST produce identical declarer-perspective Expected IMPs."""
    dec_hand = Hand.from_pbn("AKQJ5.Q32.A43.A3")
    dum_hand = Hand.from_pbn("842.754.K2.K7652")

    # South declarer, West leads HK -> East wins? Wait: replay 3 tricks identically
    c_south = Contract(level=4, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.BOTH)
    st_s = PublicGameState(c_south, dec_hand, dum_hand)
    for c in parse_card_sequence("HK H4 H6 H2 HA H5 H9 H3 HJ H7 HT HQ"):
        st_s = st_s.play(c)

    # East declarer, South leads HK (same relative LHO/Dummy/RHO/Declarer sequence!)
    c_east = Contract(level=4, denom=Denom.SPADES, declarer=Seat.EAST, vulnerability=Vulnerability.BOTH)
    st_e = PublicGameState(c_east, dec_hand, dum_hand)
    for c in parse_card_sequence("HK H4 H6 H2 HA H5 H9 H3 HJ H7 HT HQ"):
        st_e = st_e.play(c)

    ev = BridgeFishEvaluator()
    # Benchmark: other table made 4S (+620 for NS when South declares; -620 NS when East declares)
    res_s = ev.evaluate_node(
        st_s,
        benchmark=BenchmarkConfig(mode="manual", manual_ns_score=620),
        config=EvaluationConfig(n_samples=60, seed=77),
    )
    res_e = ev.evaluate_node(
        st_e,
        benchmark=BenchmarkConfig(mode="manual", manual_ns_score=-620),
        config=EvaluationConfig(n_samples=60, seed=77),
    )
    assert res_s.value_imp == pytest.approx(res_e.value_imp, abs=0.05)


def test_research_mode_dds_other_table_benchmark():
    """Verify Research Mode evaluates another contract via DDS on the same samples."""
    south = Hand.from_pbn("AKQJ5.Q32.A43.A3")
    north = Hand.from_pbn("842.754.K2.K7652")
    c_main = Contract(level=4, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.NONE)
    c_other = Contract(level=3, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.NONE)
    st = PublicGameState(c_main, south, north)
    for c in parse_card_sequence("HK H4 H6 H2 HA H5 H9 H3 HJ H7 HT HQ"):
        st = st.play(c)

    ev = BridgeFishEvaluator()
    bm = BenchmarkConfig(mode="dds_contract", other_contract=c_other)
    res = ev.evaluate_node(st, benchmark=bm, config=EvaluationConfig(n_samples=50, seed=11))
    assert res.n_accepted == 50
    assert len(res.candidates) > 0
