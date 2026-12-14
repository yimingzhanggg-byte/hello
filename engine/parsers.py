"""PBN and BBO LIN parsers producing validated FullDealRecord objects with multi-board fault tolerance."""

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
    FULL_DECK_SET,
    Hand,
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
    vul_name = getattr(board.vul, "name", "none").upper()
    vul = (
        Vulnerability.from_str(vul_name)
        if vul_name
        else vul_map.get(int(board.vul), Vulnerability.NONE)
    )

    ep_contract = board.contract
    if ep_contract is None or ep_contract.is_passout():
        raise ValueError(f"Board {index + 1} is a passout or has no valid contract")

    contract = Contract(
        level=ep_contract.level,
        denom=Denom.from_endplay(ep_contract.denom),
        declarer=Seat.from_endplay(ep_contract.declarer),
        doubled=DoubledState.from_endplay(ep_contract.penalty),
        vulnerability=vul,
    )
    play_cards_list: list[Card] = []
    for c in board.play or []:
        if c is None:
            continue
        try:
            play_cards_list.append(Card.from_endplay(c))
        except Exception:
            break
    play_cards = tuple(play_cards_list)

    bnum = getattr(board, "board_num", None) or (index + 1)
    event = ""
    if hasattr(board, "info") and board.info:
        event = str(board.info.get("Event", "") or "").strip()
    title = f"{event} Board {bnum}".strip() if event else f"Board {bnum}"

    return FullDealRecord(
        hands=hands,
        contract=contract,
        play_sequence=play_cards,
        title=title,
    )


def _sanitize_pbn_text(pbn_text: str) -> str:
    """Clean common claim/placeholder artifacts in PBN Play sections."""
    lines = pbn_text.splitlines()
    out: list[str] = []
    in_play = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            in_play = stripped.upper().startswith("[PLAY ")
            out.append(line)
        elif in_play:
            # Remove trailing '*' claim marker or '-' placeholders cleanly
            tokens = [tok for tok in stripped.split() if tok not in ("*", "-")]
            if tokens:
                out.append(" ".join(tokens))
        else:
            out.append(line)
    return "\n".join(out)


def parse_pbn_text_with_warnings(pbn_text: str) -> tuple[list[FullDealRecord], list[str]]:
    """Parse one or more boards from standard PBN text, skipping passouts/broken boards
    in multi-board files and returning ``(records, warnings)``."""
    cleaned = _sanitize_pbn_text(pbn_text.strip())
    if not cleaned:
        raise ValueError("Empty PBN input")

    boards = endplay_pbn.loads(cleaned)
    if not boards:
        raise ValueError("No valid PBN boards found in input")

    records: list[FullDealRecord] = []
    warnings: list[str] = []
    for i, board in enumerate(boards):
        bnum = getattr(board, "board_num", None) or (i + 1)
        try:
            records.append(_convert_endplay_board(board, i))
        except Exception as exc:
            warnings.append(f"跳过第 {bnum} 副牌 ({exc})")

    if not records:
        detail = "; ".join(warnings) if warnings else "No playable boards"
        raise ValueError(f"未能解析出任何有效定约牌局: {detail}")
    return records, warnings


def parse_pbn_text(pbn_text: str) -> list[FullDealRecord]:
    """Parse one or more boards from standard PBN text."""
    records, _warnings = parse_pbn_text_with_warnings(pbn_text)
    return records


def _split_lin_boards(lin_text: str) -> list[str]:
    """Split a multi-board LIN string into individual board segments by qx| or md|."""
    text = lin_text.strip()
    if not text:
        return []
    # Prefer splitting on qx| (standard BBO multi-board delimiter)
    if re.search(r"(?i)(?:^|\|)qx\|", text):
        parts = re.split(r"(?i)(?=(?:^|\|)qx\|)", text)
        segs = [p.strip().lstrip("|") for p in parts if "md|" in p.lower()]
        if segs:
            return segs
    # Otherwise split on md| if multiple md| tags appear
    md_matches = list(re.finditer(r"(?i)(?:^|\|)md\|", text))
    if len(md_matches) > 1:
        segs = []
        for idx, m in enumerate(md_matches):
            start = m.start()
            end = md_matches[idx + 1].start() if idx + 1 < len(md_matches) else len(text)
            seg = text[start:end].strip().lstrip("|")
            if seg:
                segs.append(seg)
        return segs
    return [text]


def parse_lin_text_with_warnings(lin_text: str) -> tuple[list[FullDealRecord], list[str]]:
    """Parse one or more boards from BBO LIN format with multi-board fault tolerance."""
    cleaned = lin_text.strip()
    if not cleaned:
        raise ValueError("Empty LIN input")

    records: list[FullDealRecord] = []
    warnings: list[str] = []

    # Try endplay LIN parser first for single/multi-board LIN files
    try:
        boards = endplay_lin.loads(cleaned)
        if boards:
            for i, b in enumerate(boards):
                bnum = getattr(b, "board_num", None) or (i + 1)
                try:
                    records.append(_convert_endplay_board(b, i))
                except Exception as exc:
                    warnings.append(f"跳过第 {bnum} 副牌 ({exc})")
            if records:
                return records, warnings
    except Exception:
        pass

    # Fallback: split by qx| / md| and parse each segment independently
    segments = _split_lin_boards(cleaned)
    warnings = []
    records = []
    for idx, seg in enumerate(segments):
        try:
            records.append(_parse_lin_fallback(seg, board_index=idx))
        except Exception as exc:
            warnings.append(f"跳过 LIN 第 {idx + 1} 段 ({exc})")

    if not records:
        detail = "; ".join(warnings) if warnings else "Invalid LIN format"
        raise ValueError(f"未能解析出任何有效 LIN 牌局: {detail}")
    return records, warnings


def parse_lin_text(lin_text: str) -> list[FullDealRecord]:
    """Parse one or more boards from BBO LIN format."""
    records, _warnings = parse_lin_text_with_warnings(lin_text)
    return records


def _parse_lin_fallback(lin_line: str, board_index: int = 0) -> FullDealRecord:
    """Fallback parser for a single BBO LIN board segment."""
    tokens = lin_line.strip().split("|")
    kv: list[tuple[str, str]] = []
    for i in range(0, len(tokens) - 1, 2):
        kv.append((tokens[i].strip().lower(), tokens[i + 1].strip()))

    qx_val = next((v for k, v in kv if k == "qx"), "")
    md_val = next((v for k, v in kv if k == "md"), None)
    if not md_val:
        raise ValueError("LIN segment missing 'md' (make deal) tag")

    hand_part = md_val[1:]
    raw_hands = hand_part.split(",")
    if len(raw_hands) < 3:
        raise ValueError(f"Invalid LIN md tag: {md_val!r}")

    def parse_lin_hand(s: str) -> Hand:
        m = re.match(r"S([^H]*)H([^D]*)D([^C]*)C(.*)", s.upper())
        if not m:
            raise ValueError(f"Invalid LIN hand: {s!r}")
        pbn = ".".join(m.groups())
        return Hand.from_pbn(pbn)

    south = parse_lin_hand(raw_hands[0])
    west = parse_lin_hand(raw_hands[1])
    north = parse_lin_hand(raw_hands[2])
    east_cards = FULL_DECK_SET - (south.cards | west.cards | north.cards)
    east = Hand(east_cards)
    hands = {Seat.NORTH: north, Seat.EAST: east, Seat.SOUTH: south, Seat.WEST: west}
    validate_four_hands(hands)

    sv_val = next((v for k, v in kv if k == "sv"), "o").lower()
    vul_map = {
        "o": Vulnerability.NONE,
        "0": Vulnerability.NONE,
        "n": Vulnerability.NS,
        "e": Vulnerability.EW,
        "b": Vulnerability.BOTH,
    }
    vul = vul_map.get(sv_val, Vulnerability.NONE)

    # Extract played cards (ignore mc| claim tags and non-card placeholders like '*' or '-')
    plays_list: list[Card] = []
    for k, v in kv:
        if k == "pc":
            val = v.strip()
            if not val or val in ("*", "-"):
                continue
            try:
                plays_list.append(Card.from_str(val))
            except ValueError:
                break
    plays = tuple(plays_list)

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
        raise ValueError("Passout or no valid contract in LIN auction")

    declarer = first_denom_by_side[(last_bid_seat.side.value, last_bid[1])]
    contract = Contract(
        level=last_bid[0],
        denom=last_bid[1],
        declarer=declarer,
        doubled=doubled,
        vulnerability=vul,
    )
    title = f"LIN {qx_val}" if qx_val else f"LIN Board {board_index + 1}"
    return FullDealRecord(hands=hands, contract=contract, play_sequence=plays, title=title)
