"""Unit tests for Bayesian belief constraints, void/HCP/shape sampling, and reproducibility."""

from __future__ import annotations

import pytest

from engine.belief import (
    BeliefConstraints,
    DefenderConstraint,
    UnsatisfiableConstraintsError,
)
from engine.cards import (
    Card,
    Contract,
    Denom,
    FULL_DECK_SET,
    Hand,
    Seat,
    Suit,
    parse_card_sequence,
)
from engine.game_state import PublicGameState
from engine.sampler import ConditionalSampler, SamplingError


def _base_state() -> PublicGameState:
    south = Hand.from_pbn("AQ654.AK2.A32.A2")
    north = Hand.from_pbn("873.Q54.KQ4.K543")
    contract = Contract(level=6, denom=Denom.SPADES, declarer=Seat.SOUTH)
    return PublicGameState(contract, south, north).play(Card.from_str("CQ"))


def test_monte_carlo_sample_validity():
    state = _base_state()
    sampler = ConditionalSampler()
    batch = sampler.sample(state, n_samples=100, seed=123)
    assert batch.n_accepted == 100

    known_all = state.declarer_initial_hand.cards | state.dummy_initial_hand.cards | state.played_cards
    for sample in batch.samples:
        # Remaining sizes: West played CQ (12 rem), East played 0 (13 rem)
        assert len(sample.lho_remaining) == 12
        assert len(sample.rho_remaining) == 13
        lho_set = set(sample.lho_remaining)
        rho_set = set(sample.rho_remaining)
        assert lho_set.isdisjoint(rho_set)
        assert lho_set.isdisjoint(known_all)
        assert rho_set.isdisjoint(known_all)
        assert (lho_set | rho_set | known_all) == FULL_DECK_SET
        assert len(sample.lho_original) == 13
        assert len(sample.rho_original) == 13


def test_inferred_void_constraint_from_play():
    south = Hand.from_pbn("AQ654.AK2.A32.A2")
    north = Hand.from_pbn("873.Q54.KQ4.K543")
    contract = Contract(level=6, denom=Denom.SPADES, declarer=Seat.SOUTH)
    st = PublicGameState(contract, south, north)
    # Trick 1: W leads CQ, N C3, E discards D5 (East is VOID in clubs!), S wins CA
    for c in parse_card_sequence("CQ C3 D5 CA"):
        st = st.play(c)

    assert Suit.CLUBS in st.inferred_voids[Seat.EAST]
    sampler = ConditionalSampler()
    batch = sampler.sample(st, n_samples=100, seed=7)
    for s in batch.samples:
        # East must hold ZERO remaining clubs!
        assert all(c.suit != Suit.CLUBS for c in s.rho_remaining)
        assert s.rho_original.suit_length(Suit.CLUBS) == 0


def test_hcp_shape_suit_length_and_fixed_card_constraints():
    state = _base_state()
    c_west = DefenderConstraint(
        suit_lengths={
            Suit.SPADES: (3, 5),
            Suit.HEARTS: (2, 5),
            Suit.DIAMONDS: (0, 13),
            Suit.CLUBS: (1, 13),
        },
        hcp_range=(8, 12),
        fixed_cards=frozenset({Card.from_str("SK")}),
        allowed_shapes=("balanced",),
    )
    belief = BeliefConstraints(by_seat={Seat.WEST: c_west})
    sampler = ConditionalSampler()
    batch = sampler.sample(state, constraints=belief, n_samples=60, seed=99)
    assert batch.n_accepted == 60

    for s in batch.samples:
        w = s.lho_original
        assert Card.from_str("SK") in w
        assert 8 <= w.hcp() <= 12
        assert 3 <= w.suit_length(Suit.SPADES) <= 5
        assert 2 <= w.suit_length(Suit.HEARTS) <= 5
        assert w.sorted_shape() in {(4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2)}


def test_unsatisfiable_constraints_raise_explicitly():
    state = _base_state()
    sampler = ConditionalSampler()

    # Contradictory fixed card (SA is in South's hand)
    b1 = BeliefConstraints(
        by_seat={Seat.WEST: DefenderConstraint(fixed_cards=frozenset({Card.from_str("SA")}))}
    )
    with pytest.raises(UnsatisfiableConstraintsError):
        sampler.sample(state, constraints=b1, n_samples=10)

    # Combined min HCP exceeds total remaining defender HCP (South 19 + North 10 = 29, defenders only have 11 HCP total!)
    b2 = BeliefConstraints(
        by_seat={
            Seat.WEST: DefenderConstraint(hcp_range=(8, 11)),
            Seat.EAST: DefenderConstraint(hcp_range=(8, 11)),
        }
    )
    with pytest.raises(UnsatisfiableConstraintsError):
        sampler.sample(state, constraints=b2, n_samples=10)


def test_same_seed_reproducibility():
    state = _base_state()
    sampler = ConditionalSampler()
    b1 = sampler.sample(state, n_samples=50, seed=2026)
    b2 = sampler.sample(state, n_samples=50, seed=2026)
    assert [s.lho_remaining for s in b1.samples] == [s.lho_remaining for s in b2.samples]
    assert [s.rho_remaining for s in b1.samples] == [s.rho_remaining for s in b2.samples]
