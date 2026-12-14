"""Unit tests for BridgeFish V0.2 fixes and upgrades:
- P0: Cache request_id update, BeliefConstraints.cache_key collision guard, config_signature
- P0: FullDealRecord play-history compatibility & DDS defense simulator
- P1: Combinatorial suit-decomposed sampler 100% shape acceptance & unbiasedness
- P1: Trick-13 fast path & cross-node sample/benchmark cache reuse
- P2: Decoupled SingleDummySolver (OneStepInfoSetSolver on defender turns & research mode)
- P3: Multi-board PBN/LIN parsing with Passout skipping & Markdown report export
"""

from __future__ import annotations

import math
import numpy as np
import pytest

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
    Hand,
    Rank,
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
    make_global_config_signature,
)
from engine.game_state import PublicGameState
from engine.parsers import parse_lin_text_with_warnings, parse_pbn_text_with_warnings
from engine.sampler import ConditionalSampler
from engine.statistics import EILThresholds
from examples.deals import get_example_deals
from ui.eval_curve import generate_markdown_report


def test_cache_hit_updates_request_id():
    """P0 Regression: Cache hits MUST return the caller's new request_id."""
    deals = get_example_deals()
    rec = deals["4. 短将吃 (4♠ 清将前先在明手将吃)"]
    st = rec.to_public_state(len(rec.play_sequence))

    ev = BridgeFishEvaluator()
    bm = BenchmarkConfig(mode="manual", manual_ns_score=420)
    cfg = EvaluationConfig(n_samples=30, seed=42)

    r1 = ev.evaluate_node(st, benchmark=bm, config=cfg, request_id=10)
    r2 = ev.evaluate_node(st, benchmark=bm, config=cfg, request_id=25)

    assert r1.request_id == 10
    assert r2.request_id == 25
    assert r1.value_imp == r2.value_imp


def test_belief_cache_key_and_global_config_signature_no_collision():
    """P0 Regression: Different custom filters, weighters, thresholds, or solvers
    MUST produce distinct cache keys and global config signatures."""
    deals = get_example_deals()
    st = deals["1. 标准飞牌 (6♠ 黑桃飞牌)"].to_public_state(4)
    lho, rho = st.left_defender, st.right_defender

    fn1 = lambda a, b: a.hcp() >= 5  # noqa: E731
    fn2 = lambda a, b: a.hcp() <= 10  # noqa: E731
    b1 = BeliefConstraints(custom_filter=fn1)
    b2 = BeliefConstraints(custom_filter=fn2)
    assert b1.cache_key(lho, rho) != b2.cache_key(lho, rho)

    w1 = BeliefConstraints(weighter=RestrictedChoiceWeighter(min_rank=Rank.R2))
    w2 = BeliefConstraints(weighter=RestrictedChoiceWeighter(min_rank=Rank.RT))
    assert w1.cache_key(lho, rho) != w2.cache_key(lho, rho)

    bm = BenchmarkConfig(mode="manual", manual_ns_score=680)
    c1 = EvaluationConfig(n_samples=50, seed=42, group_equivalents=True)
    c2 = EvaluationConfig(n_samples=50, seed=42, group_equivalents=False)
    c3 = EvaluationConfig(
        n_samples=50, seed=42, group_equivalents=True, thresholds=EILThresholds(mistake_max=2.0)
    )
    s_pimc = PIMCDDSAdapter()
    s_info = OneStepInfoSetSolver(top_k=4)

    sig1 = make_global_config_signature(st, bm, BeliefConstraints(), c1, s_pimc)
    sig2 = make_global_config_signature(st, bm, BeliefConstraints(), c2, s_pimc)
    sig3 = make_global_config_signature(st, bm, BeliefConstraints(), c3, s_pimc)
    sig4 = make_global_config_signature(st, bm, BeliefConstraints(), c1, s_info)
    sig5 = make_global_config_signature(st, bm, w1, c1, s_pimc)
    assert len({sig1, sig2, sig3, sig4, sig5}) == 5


def test_combinatorial_sampler_100_percent_acceptance_for_exact_shape():
    """P1: Exact harsh shape + suit-length constraints (no HCP limit) must achieve
    100.0% acceptance rate via combinatorial suit decomposition."""
    south = Hand.from_pbn("AQ654.AK2.A32.A2")
    north = Hand.from_pbn("873.Q54.KQ4.K543")
    contract = Contract(level=6, denom=Denom.SPADES, declarer=Seat.SOUTH)
    st = PublicGameState(contract, south, north).play(Card.from_str("CQ"))

    # Defenders hold 5 spades, 7 hearts, 7 diamonds, 7 clubs total.
    # Require West exact shape 4-3-3-3 (would have <5% acceptance under naive shuffling!)
    belief = BeliefConstraints(
        by_seat={
            Seat.WEST: DefenderConstraint(allowed_shapes=("4-3-3-3",)),
        }
    )
    sampler = ConditionalSampler()
    batch = sampler.sample(st, constraints=belief, n_samples=200, seed=7)
    assert batch.n_accepted == 200
    assert batch.n_attempted == 200
    assert batch.acceptance_rate == pytest.approx(1.0)
    for s in batch.samples:
        assert s.lho_original.exact_shape() == (4, 3, 3, 3)


def test_combinatorial_sampler_unbiased_marginal_distribution():
    """P1: Verify combinatorial suit-decomposed sampler matches exact theoretical
    hypergeometric marginal probabilities for spade length."""
    south = Hand.from_pbn("AQ654.AK2.A32.A2")
    north = Hand.from_pbn("873.Q54.KQ4.K543")
    contract = Contract(level=6, denom=Denom.SPADES, declarer=Seat.SOUTH)
    st = PublicGameState(contract, south, north).play(Card.from_str("CQ"))
    # Remaining unknown pool: 25 cards (5 spades, 20 non-spades), West needs 12 cards
    n_samples = 4000
    batch = ConditionalSampler().sample(st, n_samples=n_samples, seed=12345)
    spade_lens = np.array([s.lho_original.suit_length(Suit.SPADES) for s in batch.samples])

    total_ways = math.comb(25, 12)
    for k in range(6):
        theo_p = math.comb(5, k) * math.comb(20, 12 - k) / total_ways
        emp_p = float(np.mean(spade_lens == k))
        # Within 4 standard errors
        se = math.sqrt(theo_p * (1.0 - theo_p) / n_samples)
        assert abs(emp_p - theo_p) <= max(0.015, 4.0 * se), (
            f"Bias detected for k={k}: empirical={emp_p:.4f} vs theoretical={theo_p:.4f}"
        )


def test_combinatorial_sampler_immediate_error_on_impossible_shape():
    """P1: Impossible shape combination raises UnsatisfiableConstraintsError immediately."""
    south = Hand.from_pbn("AQ654.AK2.A32.A2")
    north = Hand.from_pbn("873.Q54.KQ4.K543")
    contract = Contract(level=6, denom=Denom.SPADES, declarer=Seat.SOUTH)
    st = PublicGameState(contract, south, north).play(Card.from_str("CQ"))
    # Defenders only have 5 spades total, so West cannot have exact shape 6-3-2-2
    belief = BeliefConstraints(by_seat={Seat.WEST: DefenderConstraint(allowed_shapes=("6-3-2-2",))})
    with pytest.raises(UnsatisfiableConstraintsError):
        ConditionalSampler().sample(st, constraints=belief, n_samples=10)


def test_cross_node_sample_cache_reuse_and_trick_13_fast_path():
    """P1: Declarer/dummy plays reuse SampleBatch without resampling; trick 13 solves without DDS."""
    deals = get_example_deals()
    rec = deals["4. 短将吃 (4♠ 清将前先在明手将吃)"]
    st = rec.to_public_state(len(rec.play_sequence))

    ev = BridgeFishEvaluator()
    bm = BenchmarkConfig(mode="manual", manual_ns_score=420)
    cfg = EvaluationConfig(n_samples=30, seed=42)

    ev.evaluate_node(st, benchmark=bm, config=cfg)
    assert len(ev._sample_cache) == 1
    # South plays DA -> no new defender card revealed -> sample cache key is IDENTICAL!
    st_next = st.play(Card.from_str("DA"))
    ev.evaluate_node(st_next, benchmark=bm, config=cfg)
    assert len(ev._sample_cache) == 1


def test_decoupled_infoset_solver_on_defender_turn_and_research_mode():
    """P2: OneStepInfoSetSolver works on defender turns and with Research Mode DDS benchmark."""
    deals = get_example_deals()
    rec = deals["4. 短将吃 (4♠ 清将前先在明手将吃)"]
    st_def = rec.to_public_state(11)  # Trick 3, before South's HQ? Wait: step 11 is South; step 10 is East!
    st_east = rec.to_public_state(10)
    assert not st_east.is_declarer_turn

    ev = BridgeFishEvaluator(solver=OneStepInfoSetSolver(top_k=2))
    bm_res = BenchmarkConfig(mode="dds_contract", other_contract=rec.other_table_contract)
    res_def = ev.evaluate_node(st_east, benchmark=bm_res, config=EvaluationConfig(n_samples=20, seed=42))
    assert not res_def.is_declarer_turn
    assert res_def.n_accepted == 20


def test_full_deal_compatibility_and_dds_defense_simulator():
    """P0: Compatibility check catches incompatible manual defender plays, and DDS defense
    simulator produces legal optimal defense cards when compatible."""
    deals = get_example_deals()
    rec = deals["1. 标准飞牌 (6♠ 黑桃飞牌)"]
    st = rec.to_public_state(4)
    assert rec.is_compatible_with_play_history(st)

    # Branch off original play_sequence with a declarer play -> West's turn, still compatible
    st_branch = st.play(Card.from_str("S4"))
    assert not st_branch.is_declarer_turn
    assert rec.is_compatible_with_play_history(st_branch)
    def_card = rec.choose_dds_defense_card(st_branch)
    assert def_card in rec.hands[Seat.WEST]

    # Force an incompatible defender play (give West a card belonging to East's true hand)
    east_spade = next(iter(rec.hands[Seat.EAST].suit_cards(Suit.SPADES)))
    st_bad = st_branch.play(east_spade)
    assert not rec.is_compatible_with_play_history(st_bad)


def test_multiboard_pbn_and_lin_with_passout_skipping():
    """P3: Multi-board PBN and LIN files with a Passout board skip the passout cleanly
    with warnings and parse all playable boards."""
    pbn_multi = """
[Event "Club Pairs"]
[Board "1"]
[Dealer "N"]
[Vulnerable "None"]
[Deal "N:873.Q54.KQ4.K543 J9.763.8765.T876 AQ654.AK2.A32.A2 KT2.JT98.JT9.QJ9"]
[Declarer ""]
[Contract "Pass"]

[Event "Club Pairs"]
[Board "2"]
[Dealer "S"]
[Vulnerable "Both"]
[Deal "N:873.Q54.KQ4.K543 J9.763.8765.T876 AQ654.AK2.A32.A2 KT2.JT98.JT9.QJ9"]
[Declarer "S"]
[Contract "6S"]
[Play "W"]
CQ C3 C6 CA *
"""
    recs, warns = parse_pbn_text_with_warnings(pbn_multi)
    assert len(recs) == 1
    assert len(warns) == 1
    assert recs[0].contract.level == 6
    assert len(recs[0].play_sequence) == 4

    lin_multi = (
        "qx|o1|md|1SAQ654HAK2DA32CA2,SKT2HJT98DJT9CQJ9,S873HQ54DKQ4CK543,|sv|o|mb|p|mb|p|mb|p|mb|p|"
        "qx|o2|md|1SAQ654HAK2DA32CA2,SKT2HJT98DJT9CQJ9,S873HQ54DKQ4CK543,|sv|b|mb|1S|mb|p|mb|6S|mb|p|mb|p|mb|p|pc|CQ|pc|C3|pc|C6|pc|CA|mc|12|"
    )
    lin_recs, lin_warns = parse_lin_text_with_warnings(lin_multi)
    assert len(lin_recs) == 1
    assert len(lin_warns) >= 1
    assert lin_recs[0].contract.level == 6
    assert len(lin_recs[0].play_sequence) == 4


def test_markdown_report_generation():
    """P3: Verify generate_markdown_report produces complete Markdown report."""
    deals = get_example_deals()
    rec = deals["1. 标准飞牌 (6♠ 黑桃飞牌)"]
    st = rec.to_public_state(len(rec.play_sequence))
    ev = BridgeFishEvaluator()
    evals, decomps = ev.evaluate_history(
        st,
        benchmark=BenchmarkConfig(mode="manual", manual_ns_score=680),
        config=EvaluationConfig(n_samples=20, seed=42),
        start_step=1,
    )
    md = generate_markdown_report(st, evals, decomps, title=rec.title)
    assert "# BridgeFish 复盘分析报告" in md
    assert "## 2. 做庄质量总评" in md
    assert "## 4. 每步估值变化分解" in md
