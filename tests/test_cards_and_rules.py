"""Unit tests for 52-card uniqueness, PBN/LIN parsing, follow-suit, trick winners, opening lead, and undo."""

from __future__ import annotations

import pytest

from engine.cards import (
    Card,
    Contract,
    Denom,
    FULL_DECK,
    Hand,
    Seat,
    Suit,
    Vulnerability,
    parse_card_sequence,
    validate_four_hands,
    validate_two_hands,
)
from engine.game_state import FullDealRecord, IllegalPlayError, PublicGameState, Trick
from engine.parsers import parse_lin_text, parse_pbn_deal_string, parse_pbn_text


def test_52_card_uniqueness():
    assert len(FULL_DECK) == 52
    assert len(set(FULL_DECK)) == 52

    # Duplicate card inside one hand raises
    with pytest.raises(ValueError, match="Duplicate card"):
        Hand.from_pbn("AAJ85.K73.A6.Q84")

    # Duplicate card across declarer and dummy raises
    h1 = Hand.from_pbn("AQJ85.K73.A6.Q84")
    h2 = Hand.from_pbn("AK432.Q62.K5.J73")  # SA overlaps
    with pytest.raises(ValueError, match="Duplicate cards"):
        validate_two_hands(h1, h2)

    # Wrong hand length raises
    short = Hand.from_pbn("AQJ8.K73.A6.Q84")
    assert len(short) == 12
    with pytest.raises(ValueError, match="13 cards"):
        validate_two_hands(short, Hand.from_pbn("K9762.Q62.K5.J73"))


def test_pbn_hand_and_deal_parsing():
    h = Hand.from_pbn("AQJ85.K73.A6.Q84")
    assert len(h) == 13
    assert h.to_pbn() == "AQJ85.K73.A6.Q84"
    assert h.hcp() == 16
    assert h.exact_shape() == (5, 3, 2, 3)

    # Void suit in PBN
    h_void = Hand.from_pbn(".AKQJ98.AKQ98.AK")
    assert len(h_void) == 13
    assert h_void.suit_length(Suit.SPADES) == 0

    # Full 4-hand PBN deal string
    deal_str = "N:873.Q54.KQ4.K543 J9.763.8765.T876 AQ654.AK2.A32.A2 KT2.JT98.JT9.QJ9"
    hands = parse_pbn_deal_string(deal_str)
    validate_four_hands(hands)
    assert hands[Seat.SOUTH].to_pbn() == "AQ654.AK2.A32.A2"


def test_pbn_and_lin_file_import():
    pbn = """
[Event "Test Event"]
[Board "1"]
[Dealer "S"]
[Vulnerable "Both"]
[Deal "N:873.Q54.KQ4.K543 J9.763.8765.T876 AQ654.AK2.A32.A2 KT2.JT98.JT9.QJ9"]
[Declarer "S"]
[Contract "6S"]
[Play "W"]
CQ C3 C6 CA
"""
    recs = parse_pbn_text(pbn)
    assert len(recs) == 1
    rec = recs[0]
    assert rec.contract.level == 6
    assert rec.contract.denom == Denom.SPADES
    assert rec.contract.declarer == Seat.SOUTH
    assert rec.contract.vulnerability == Vulnerability.BOTH
    assert len(rec.play_sequence) == 4
    assert rec.play_sequence[0] == Card.from_str("CQ")

    lin = (
        "pn|S,W,N,E|md|1SAQ654HAK2DA32CA2,SKT2HJT98DJT9CQJ9,S873HQ54DKQ4CK543,|"
        "sv|b|mb|1S|mb|p|mb|2S|mb|p|mb|6S|mb|p|mb|p|mb|p|pc|CQ|pc|C3|pc|C6|pc|CA|"
    )
    lin_recs = parse_lin_text(lin)
    assert len(lin_recs) == 1
    assert lin_recs[0].contract.level == 6
    assert lin_recs[0].contract.denom == Denom.SPADES
    assert len(lin_recs[0].play_sequence) == 4


def test_opening_lead_direction_all_four_seats():
    expected = {
        Seat.SOUTH: Seat.WEST,
        Seat.WEST: Seat.NORTH,
        Seat.NORTH: Seat.EAST,
        Seat.EAST: Seat.SOUTH,
    }
    for dec, leader in expected.items():
        c = Contract(level=4, denom=Denom.SPADES, declarer=dec)
        assert c.opening_leader == leader
        assert c.left_defender == leader
        assert c.right_defender == dec.rho()


def test_follow_suit_and_illegal_plays():
    south = Hand.from_pbn("AQ654.AK2.A32.A2")
    north = Hand.from_pbn("873.Q54.KQ4.K543")
    contract = Contract(level=6, denom=Denom.SPADES, declarer=Seat.SOUTH)
    st = PublicGameState(contract, south, north)

    # Opening leader is West
    assert st.current_seat == Seat.WEST
    # West cannot play a card held by South or North
    with pytest.raises(IllegalPlayError):
        st.play(Card.from_str("SA"))

    st1 = st.play(Card.from_str("CQ"))
    assert st1.current_seat == Seat.NORTH

    # North holds clubs -> MUST follow suit; playing a spade must raise IllegalPlayError
    with pytest.raises(IllegalPlayError, match="follow suit"):
        st1.play(Card.from_str("S8"))

    # Legal moves for North are strictly North's 4 clubs
    legal_n = st1.legal_moves()
    assert len(legal_n) == 4
    assert all(c.suit == Suit.CLUBS for c in legal_n)


def test_trick_winner_nt_and_trump():
    # NT: off-suit high card does NOT win
    t_nt = Trick(
        leader=Seat.WEST,
        plays=(
            (Seat.WEST, Card.from_str("H7")),
            (Seat.NORTH, Card.from_str("H9")),
            (Seat.EAST, Card.from_str("SA")),
            (Seat.SOUTH, Card.from_str("H2")),
        ),
        trump=None,
    )
    assert t_nt.winner == Seat.NORTH

    # Spades trump: low trump beats Ace of led suit, higher trump beats lower trump
    t_trump = Trick(
        leader=Seat.WEST,
        plays=(
            (Seat.WEST, Card.from_str("HA")),
            (Seat.NORTH, Card.from_str("S2")),
            (Seat.EAST, Card.from_str("S5")),
            (Seat.SOUTH, Card.from_str("H3")),
        ),
        trump=Suit.SPADES,
    )
    assert t_trump.winner == Seat.EAST


def test_undo_and_history_node_restoration():
    south = Hand.from_pbn("AQ654.AK2.A32.A2")
    north = Hand.from_pbn("873.Q54.KQ4.K543")
    contract = Contract(level=6, denom=Denom.SPADES, declarer=Seat.SOUTH)
    st0 = PublicGameState(contract, south, north)
    st = st0
    for card in parse_card_sequence("CQ C3 C6 CA"):
        st = st.play(card)

    assert st.step == 4
    assert st.declarer_tricks == 1
    assert st.current_seat == Seat.SOUTH

    # Undo 1 card -> back to step 3 (South to play on trick 1)
    st3 = st.undo(1)
    assert st3.step == 3
    assert st3.declarer_tricks == 0
    assert st3.current_seat == Seat.SOUTH
    assert len(st3.current_trick.plays) == 3

    # Jump to step 1 -> right after opening lead
    st1 = st.at_step(1)
    assert st1.step == 1
    assert st1.current_seat == Seat.NORTH
    assert st1.cache_key() == st0.play(Card.from_str("CQ")).cache_key()
