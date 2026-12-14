"""PBN and BBO LIN parsers producing validated FullDealRecord objects."""

from __future__ import annotations

import re
from typing import Any

import endplay.parsers.lin as endplay_lin
import endplay.parsers.pbn as endplay_pbn

from engine.cards import (
    Card,
    Contract,
    Denom,
    DoubledState,
    Hand,
    SEATS_ORDER,
    Seat,
    Vulnerability,
    validate_four_hands,
)
from engine.game_state import FullDealRecord


def parse_pbn_deal_string(deal_str: str) -> dict[Seat, Hand]:
    """Parse a 4-hand PBN deal string like 'N:AKQ... ... ... ...'."""
    text = deal_str.strip()
    if ":" not in text:
        raise ValueError(f"PBN deal string must start with '<Seat>:', got {deal_str!r}")
    first_str, rest = text.split(":", 1)
    first_seat = Seat.from_str(first_str)
    hand_strs = rest.strip().split()
    if len(hand_strs) != 4:
        raise ValueError(f"PBN deal must contain 4 hands, got {len(hand_strs)}")
    hands: dict[Seat, Hand] = {}
    for idx, hs in enumerate(hand_strs):
        seat = first_seat.next(idx)
        hands[seat] = Hand.from_pbn(hs)
    validate_four_hands(hands)
    return hands


def _convert_endplay_board(board: Any, index: int = 0) -> FullDealRecord:
    hands = {
        Seat.NORTH: Hand.from_endplay(board.deal.north),
        Seat.EAST: Hand.from_endplay(board.deal.east),
        Seat.SOUTH: Hand.from_endplay(board.deal.south),
        Seat.WEST: Hand.from_endplay(board.deal.west),
    }
    vul_map = {
        0: Vulnerability.NONE,
        1: Vulnerability.BOTH,
        2: Vulnerability.NS,
        3: Vulnerability.EW,
    }
    # endplay Vul: none=0, both=1, ns=2, ew=3 (check via name for safety)
    vul_name = getattr(board.vul, "name", "none").upper()
    vul = Vulnerability.from_str(vul_name) if vul_name else vul_map.get(int(board.vul), Vulnerability.NONE)

    ep_contract = board.contract
    if ep_contract is None or ep_contract.is_passout():
        raise ValueError(f"Board {index + 1} has no valid played contract (or is a passout)")

    contract = Contract(
        level=ep_contract.level,
        denom=Denom.from_endplay(ep_contract.denom),
        declarer=Seat.from_endplay(ep_contract.declarer),
        doubled=DoubledState.from_endplay(ep_contract.penalty),
        vulnerability=vul,
    )
    play_cards = tuple(Card.from_endplay(c) for c in (board.play or []))
    title = ""
    if hasattr(board, "info") and board.info:
        event = board.info.get("Event", "")
        bnum = board.board_num or (index + 1)
        title = f"{event} Board {bnum}".strip() if event else f"Board {bnum}"
    else:
        title = f"Board {index + 1}"

    return FullDealRecord(
        hands=hands,
        contract=contract,
        play_sequence=play_cards,
        title=title,
    )


def parse_pbn_text(pbn_text: str) -> list[FullDealRecord]:
    """Parse one or more boards from standard PBN text."""
    boards = endplay_pbn.loads(pbn_text)
    if not boards:
        raise ValueError("No valid PBN boards found in input")
    records: list[FullDealRecord] = []
    for i, board in enumerate(boards):
        records.append(_convert_endplay_board(board, i))
    return records


def parse_lin_text(lin_text: str) -> list[FullDealRecord]:
    """Parse one or more boards from BBO LIN format."""
    cleaned = lin_text.strip()
    if not cleaned:
        raise ValueError("Empty LIN input")
    try:
        boards = endplay_lin.loads(cleaned)
        if boards:
            return [_convert_endplay_board(b, i) for i, b in enumerate(boards)]
    except Exception:
        # Fallback lightweight LIN parser for partial/single-line LIN snippets
        pass
    return [_parse_lin_fallback(cleaned)]


def _parse_lin_fallback(lin_line: str) -> FullDealRecord:
    """Minimal fallback parser for standard single-board BBO LIN strings."""
    tokens = lin_line.strip().split("|")
    kv: list[tuple[str, str]] = []
    for i in range(0, len(tokens) - 1, 2):
        kv.append((tokens[i].strip().lower(), tokens[i + 1].strip()))

    md_val = next((v for k, v in kv if k == "md"), None)
    if not md_val:
        raise ValueError("LIN string missing 'md' (make deal) tag")

    # md starts with dealer digit (1=S, 2=W, 3=N, 4=E) then S, W, N hands (E is remainder)
    hand_part = md_val[1:]
    raw_hands = hand_part.split(",")
    if len(raw_hands) < 3:
        raise ValueError(f"Invalid LIN md tag: {md_val!r}")

    def parse_lin_hand(s: str) -> Hand:
        # Format like S...H...D...C...
        m = re.match(r"S([^H]*)H([^D]*)D([^C]*)C(.*)", s.upper())
        if not m:
            raise ValueError(f"Invalid LIN hand: {s!r}")
        pbn = ".".join(m.groups())
        return Hand.from_pbn(pbn)

    south = parse_lin_hand(raw_hands[0])
    west = parse_lin_hand(raw_hands[1])
    north = parse_lin_hand(raw_hands[2])
    from engine.cards import FULL_DECK_SET

    east_cards = FULL_DECK_SET - (south.cards | west.cards | north.cards)
    east = Hand(east_cards)
    hands = {Seat.NORTH: north, Seat.EAST: east, Seat.SOUTH: south, Seat.WEST: west}
    validate_four_hands(hands)

    sv_val = next((v for k, v in kv if k == "sv"), "o").lower()
    vul_map = {"o": Vulnerability.NONE, "n": Vulnerability.NS, "e": Vulnerability.EW, "b": Vulnerability.BOTH}
    vul = vul_map.get(sv_val, Vulnerability.NONE)

    # Extract played cards
    plays = tuple(Card.from_str(v) for k, v in kv if k == "pc" and v)

    # Infer contract from mb tags
    dealer_digit = md_val[0]
    dealer_map = {"1": Seat.SOUTH, "2": Seat.WEST, "3": Seat.NORTH, "4": Seat.EAST}
    dealer = dealer_map.get(dealer_digit, Seat.SOUTH)
    bids = [v.rstrip("!").upper() for k, v in kv if k == "mb"]

    last_bid = None
    last_bid_seat = None
    doubled = DoubledState.UNDOUBLED
    first_denom_by_side: dict[tuple[int, Denom], Seat] = {}
    cur_seat = dealer
    for b in bids:
        if b in ("P", "PASS"):
            pass
        elif b in ("D", "X"):
            doubled = DoubledState.DOUBLED
        elif b in ("R", "XX"):
            doubled = DoubledState.REDOUBLED
        elif len(b) >= 2 and b[0].isdigit():
            lvl = int(b[0])
            denom = Denom.from_str(b[1:])
            last_bid = (lvl, denom)
            last_bid_seat = cur_seat
            doubled = DoubledState.UNDOUBLED
            key = (cur_seat.side.value, denom)
            if key not in first_denom_by_side:
                first_denom_by_side[key] = cur_seat
        cur_seat = cur_seat.next()

    if last_bid is None or last_bid_seat is None:
        raise ValueError("Could not determine contract from LIN auction")

    declarer = first_denom_by_side[(last_bid_seat.side.value, last_bid[1])]
    contract = Contract(
        level=last_bid[0],
        denom=last_bid[1],
        declarer=declarer,
        doubled=doubled,
        vulnerability=vul,
    )
    return FullDealRecord(hands=hands, contract=contract, play_sequence=plays, title="LIN Deal")
