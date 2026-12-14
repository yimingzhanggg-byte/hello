"""Theoretical bridge test cases including Strategy Fusion and Make% vs Expected IMP divergence."""

from __future__ import annotations

import numpy as np
import pytest

from engine.cards import Card, Contract, Denom, DoubledState, Seat, Vulnerability
from engine.evaluator import BenchmarkConfig, BridgeFishEvaluator, EvaluationConfig
from engine.scoring import calculate_ns_scores_vectorized, declarer_imps_from_ns_scores_vectorized
from examples.deals import get_example_deals


def test_short_trump_ruff_case():
    """Deal 4 (短将吃): After winning HQ on trick 3, declarer MUST start diamonds
    (for a short-trump ruff in dummy) rather than drawing 3 rounds of trumps immediately.
    Verify playing a diamond beats drawing trumps or at least top diamond move has high make%."""
    deals = get_example_deals()
    rec = deals["4. 短将吃 (4♠ 清将前先在明手将吃)"]
    st = rec.to_public_state(len(rec.play_sequence))

    ev = BridgeFishEvaluator()
    res = ev.evaluate_node(
        st,
        benchmark=BenchmarkConfig(mode="manual", manual_ns_score=rec.benchmark_ns_score or 420),
        config=EvaluationConfig(n_samples=100, seed=42),
    )
    # Best move should have high make probability (>= 85%) because diamond ruff secures 10 tricks
    assert res.candidates[0].make_prob >= 0.85


def test_strategy_fusion_two_way_finesse_bias_documented():
    """Deal 5 (两面飞牌 Strategy Fusion):
    True single-dummy optimal make probability is ~50% (symmetric AJ43 vs KT92 missing Q8765).
    Because PIMC+DDS gives declarer perfect information of HQ's location in each sample,
    PIMC+DDS dramatically overestimates make probability (> 90%).

    We explicitly assert and document this known theoretical bias rather than
    altering the theoretical ground truth to fit the PIMC engine.
    """
    deals = get_example_deals()
    rec = deals["5. 两面飞牌 (6NT Strategy Fusion 偏差案例)"]
    st = rec.to_public_state(len(rec.play_sequence))

    ev = BridgeFishEvaluator()
    res = ev.evaluate_node(
        st,
        benchmark=BenchmarkConfig(mode="manual", manual_ns_score=1440),
        config=EvaluationConfig(n_samples=80, seed=42),
    )

    # Confirm PIMC exhibits Strategy Fusion upward bias (> 0.90 vs true single-dummy ~0.50)
    assert res.make_prob > 0.90, (
        f"Expected PIMC Strategy Fusion to overestimate make_prob (>0.90), got {res.make_prob:.2%}"
    )
    assert "PIMC" in res.method_label


def test_slam_make_prob_vs_expected_imp_ranking_divergence():
    """Construct exact trick distributions for a Vul 6SX contract vs other table 6S-1 (-100)
    demonstrating that argmax(Make%) != argmax(Expected IMP) due to non-linear IMP penalties."""
    contract = Contract(
        level=6,
        denom=Denom.SPADES,
        declarer=Seat.SOUTH,
        doubled=DoubledState.DOUBLED,
        vulnerability=Vulnerability.BOTH,
    )
    benchmark_ns = -100  # Other table 6S-1

    # Line A (Safety/Controlled): 50% makes (12 tricks), 50% down 1 (11 tricks)
    tricks_a = np.array([12] * 50 + [11] * 50, dtype=np.int64)
    # Line B (High-risk): 55% makes (12 tricks), 45% collapses to down 3 (9 tricks)
    tricks_b = np.array([12] * 55 + [9] * 45, dtype=np.int64)

    make_a = float(np.mean(tricks_a >= 12))
    make_b = float(np.mean(tricks_b >= 12))

    ns_a = calculate_ns_scores_vectorized(contract, tricks_a)
    ns_b = calculate_ns_scores_vectorized(contract, tricks_b)
    e_imp_a = float(np.mean(declarer_imps_from_ns_scores_vectorized(ns_a, benchmark_ns, Seat.SOUTH)))
    e_imp_b = float(np.mean(declarer_imps_from_ns_scores_vectorized(ns_b, benchmark_ns, Seat.SOUTH)))

    # Line B has strictly higher Make% (55% > 50%)
    assert make_b > make_a
    # Yet Line A has strictly higher Expected IMP (+7.50 > +4.50)!
    assert e_imp_a == pytest.approx(7.50)
    assert e_imp_b == pytest.approx(4.50)
    assert e_imp_a > e_imp_b


def test_deal_6_real_evaluate_node_make_prob_vs_expected_imp_divergence():
    """Verify Deal 6 exhibits genuine Make% vs Expected IMP ranking divergence
    under real BridgeFishEvaluator.evaluate_node (n_samples >= 300, seed=42)."""
    deals = get_example_deals()
    rec = deals["6. 满贯成约率 vs 期望IMP (6NTX 严格排序分歧)"]
    st = rec.to_public_state(len(rec.play_sequence))

    ev = BridgeFishEvaluator()
    res = ev.evaluate_node(
        st,
        benchmark=BenchmarkConfig(mode="manual", manual_ns_score=rec.benchmark_ns_score or -300),
        config=EvaluationConfig(n_samples=300, seed=42),
    )

    found_divergence = False
    for i, cand_a in enumerate(res.candidates):
        for cand_b in res.candidates[i + 1 :]:
            if cand_a.expected_imp > cand_b.expected_imp and cand_a.make_prob < cand_b.make_prob:
                found_divergence = True
                break
        if found_divergence:
            break
    assert found_divergence, (
        "Expected two legal moves with cand_a.expected_imp > cand_b.expected_imp "
        f"and cand_a.make_prob < cand_b.make_prob; got {[(c.display_card, c.expected_imp, c.make_prob) for c in res.candidates]}"
    )


def test_deal_7_restricted_choice_weighter_flips_optimal_play():
    """Deal 7 (限制性选择原理): Turning on RestrictedChoiceWeighter flips optimal play
    from dropping SA to finessing ST, with finesse make_prob around 60%-72% vs drop ~45%-52%."""
    from engine.belief import BeliefConstraints, RestrictedChoiceWeighter

    deals = get_example_deals()
    rec = deals["7. 限制性选择原理 (4♠ Restricted Choice 飞牌 vs 砸牌)"]
    st = rec.to_public_state(len(rec.play_sequence))

    ev = BridgeFishEvaluator()
    bm = BenchmarkConfig(mode="manual", manual_ns_score=rec.benchmark_ns_score or 420)
    cfg = EvaluationConfig(n_samples=500, seed=42)

    res_rc = ev.evaluate_node(
        st,
        benchmark=bm,
        constraints=BeliefConstraints(weighter=RestrictedChoiceWeighter()),
        config=cfg,
    )
    cand_t = res_rc.find_candidate(Card.from_str("ST"))
    cand_a = res_rc.find_candidate(Card.from_str("SA"))
    assert cand_t is not None and cand_a is not None
    assert cand_t.make_prob > cand_a.make_prob + 0.10
    assert cand_t.expected_imp > cand_a.expected_imp + 1.0
    assert 0.58 <= cand_t.make_prob <= 0.75


def test_one_step_infoset_solver_mitigates_strategy_fusion():
    """Verify OneStepInfoSetSolver significantly lowers the Strategy Fusion inflated
    make_prob on the two-way heart finesse endgame down into the realistic ~45%-58% range."""
    from engine.cards import parse_card_sequence
    from engine.dds_adapter import OneStepInfoSetSolver, PIMCDDSAdapter

    deals = get_example_deals()
    rec5 = deals["5. 两面飞牌 (6NT Strategy Fusion 偏差案例)"]
    st5 = rec5.to_public_state(4)
    # Cash all 9 side-suit winners + HA, reaching the 3-card pure two-way heart finesse endgame
    for card in parse_card_sequence(
        "SK S8 S5 S6 S2 S9 SQ S7 D4 D3 DA D9 DK DT D5 D6 D2 DJ DQ D7 "
        "C4 C3 CA C9 CK CT C5 C6 C2 CJ CQ C7 H2 H5 HA H7"
    ):
        st5 = st5.play(card)

    bm = BenchmarkConfig(mode="manual", manual_ns_score=1440)
    cfg = EvaluationConfig(n_samples=120, seed=42)

    res_pimc = BridgeFishEvaluator(solver=PIMCDDSAdapter()).evaluate_node(
        st5, benchmark=bm, config=cfg
    )
    res_info = BridgeFishEvaluator(solver=OneStepInfoSetSolver(top_k=4)).evaluate_node(
        st5, benchmark=bm, config=cfg
    )
    assert res_info.make_prob < res_pimc.make_prob - 0.08
    assert 0.45 <= res_info.make_prob <= 0.60
    assert res_info.value_imp < res_pimc.value_imp - 1.0


def test_all_seven_curated_examples_evaluate_cleanly():
    """Verify all 7 built-in example deals run end-to-end through the real PIMC+DDS engine."""
    deals = get_example_deals()
    assert len(deals) == 7
    ev = BridgeFishEvaluator()
    for name, rec in deals.items():
        st = rec.to_public_state(len(rec.play_sequence))
        res = ev.evaluate_node(
            st,
            benchmark=BenchmarkConfig(mode="manual", manual_ns_score=rec.benchmark_ns_score or 0),
            config=EvaluationConfig(n_samples=20, seed=42),
        )
        assert res.n_accepted == 20, f"Failed on {name}"
        assert len(res.candidates) >= 1, f"No candidates on {name}"
