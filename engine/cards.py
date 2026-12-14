"""Core bridge domain types: suits, ranks, cards, hands, seats, contracts.

Interoperates cleanly with ``endplay.types`` while keeping the BridgeFish
domain model explicit, immutable, and strongly validated.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Sequence

from endplay.types import (
    Card as EndplayCard,
    Contract as EndplayContract,
    Denom as EndplayDenom,
    Hand as EndplayHand,
    Penalty as EndplayPenalty,
    Player as EndplayPlayer,
    Rank as EndplayRank,
)


class Suit(IntEnum):
    """Four bridge suits in standard PBN order (S, H, D, C)."""

    SPADES = 0
    HEARTS = 1
    DIAMONDS = 2
    CLUBS = 3

    @property
    def letter(self) -> str:
        return ("S", "H", "D", "C")[self.value]

    @property
    def symbol(self) -> str:
        return ("♠", "♥", "♦", "♣")[self.value]

    @property
    def is_red(self) -> bool:
        return self in (Suit.HEARTS, Suit.DIAMONDS)

    @property
    def is_major(self) -> bool:
        return self in (Suit.SPADES, Suit.HEARTS)

    def to_endplay(self) -> EndplayDenom:
        return (
            EndplayDenom.spades,
            EndplayDenom.hearts,
            EndplayDenom.diamonds,
            EndplayDenom.clubs,
        )[self.value]

    @classmethod
    def from_endplay(cls, denom: EndplayDenom) -> "Suit":
        mapping = {
            EndplayDenom.spades: cls.SPADES,
            EndplayDenom.hearts: cls.HEARTS,
            EndplayDenom.diamonds: cls.DIAMONDS,
            EndplayDenom.clubs: cls.CLUBS,
        }
        if denom not in mapping:
            raise ValueError(f"Denom {denom!r} is not a suit")
        return mapping[denom]

    @classmethod
    def from_str(cls, s: str) -> "Suit":
        key = s.strip().upper()
        mapping = {
            "S": cls.SPADES,
            "♠": cls.SPADES,
            "SPADES": cls.SPADES,
            "H": cls.HEARTS,
            "♥": cls.HEARTS,
            "HEARTS": cls.HEARTS,
            "D": cls.DIAMONDS,
            "♦": cls.DIAMONDS,
            "DIAMONDS": cls.DIAMONDS,
            "C": cls.CLUBS,
            "♣": cls.CLUBS,
            "CLUBS": cls.CLUBS,
        }
        if key not in mapping:
            raise ValueError(f"Invalid suit: {s!r}")
        return mapping[key]


class Denom(IntEnum):
    """Contract denomination: four suits or Notrump."""

    SPADES = 0
    HEARTS = 1
    DIAMONDS = 2
    CLUBS = 3
    NT = 4

    @property
    def letter(self) -> str:
        return ("S", "H", "D", "C", "NT")[self.value]

    @property
    def symbol(self) -> str:
        return ("♠", "♥", "♦", "♣", "NT")[self.value]

    @property
    def trump_suit(self) -> Suit | None:
        if self == Denom.NT:
            return None
        return Suit(self.value)

    def to_endplay(self) -> EndplayDenom:
        return (
            EndplayDenom.spades,
            EndplayDenom.hearts,
            EndplayDenom.diamonds,
            EndplayDenom.clubs,
            EndplayDenom.nt,
        )[self.value]

    @classmethod
    def from_endplay(cls, denom: EndplayDenom) -> "Denom":
        mapping = {
            EndplayDenom.spades: cls.SPADES,
            EndplayDenom.hearts: cls.HEARTS,
            EndplayDenom.diamonds: cls.DIAMONDS,
            EndplayDenom.clubs: cls.CLUBS,
            EndplayDenom.nt: cls.NT,
        }
        if denom not in mapping:
            raise ValueError(f"Invalid endplay denom: {denom!r}")
        return mapping[denom]

    @classmethod
    def from_str(cls, s: str) -> "Denom":
        key = s.strip().upper()
        if key in ("NT", "N", "NOTRUMP"):
            return cls.NT
        return cls(Suit.from_str(key).value)


class Rank(IntEnum):
    """Card ranks from 2 (2) through Ace (14)."""

    R2 = 2
    R3 = 3
    R4 = 4
    R5 = 5
    R6 = 6
    R7 = 7
    R8 = 8
    R9 = 9
    RT = 10
    RJ = 11
    RQ = 12
    RK = 13
    RA = 14

    @property
    def letter(self) -> str:
        return {
            2: "2",
            3: "3",
            4: "4",
            5: "5",
            6: "6",
            7: "7",
            8: "8",
            9: "9",
            10: "T",
            11: "J",
            12: "Q",
            13: "K",
            14: "A",
        }[self.value]

    @property
    def hcp(self) -> int:
        if self.value >= 11:
            return self.value - 10
        return 0

    def to_endplay(self) -> EndplayRank:
        return _RANK_TO_ENDPLAY[self]

    @classmethod
    def from_endplay(cls, rank: EndplayRank) -> "Rank":
        return _ENDPLAY_TO_RANK[rank]

    @classmethod
    def from_str(cls, s: str) -> "Rank":
        key = s.strip().upper()
        if key == "10":
            return cls.RT
        mapping = {
            "2": cls.R2,
            "3": cls.R3,
            "4": cls.R4,
            "5": cls.R5,
            "6": cls.R6,
            "7": cls.R7,
            "8": cls.R8,
            "9": cls.R9,
            "T": cls.RT,
            "J": cls.RJ,
            "Q": cls.RQ,
            "K": cls.RK,
            "A": cls.RA,
        }
        if key not in mapping:
            raise ValueError(f"Invalid rank: {s!r}")
        return mapping[key]


_RANK_TO_ENDPLAY: dict[Rank, EndplayRank] = {
    Rank.R2: EndplayRank.R2,
    Rank.R3: EndplayRank.R3,
    Rank.R4: EndplayRank.R4,
    Rank.R5: EndplayRank.R5,
    Rank.R6: EndplayRank.R6,
    Rank.R7: EndplayRank.R7,
    Rank.R8: EndplayRank.R8,
    Rank.R9: EndplayRank.R9,
    Rank.RT: EndplayRank.RT,
    Rank.RJ: EndplayRank.RJ,
    Rank.RQ: EndplayRank.RQ,
    Rank.RK: EndplayRank.RK,
    Rank.RA: EndplayRank.RA,
}
_ENDPLAY_TO_RANK: dict[EndplayRank, Rank] = {v: k for k, v in _RANK_TO_ENDPLAY.items()}

RANKS_DESC: tuple[Rank, ...] = tuple(reversed(list(Rank)))
SUITS_ORDER: tuple[Suit, ...] = (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS)


class Side(IntEnum):
    NS = 0
    EW = 1

    @property
    def opposite(self) -> "Side":
        return Side.EW if self == Side.NS else Side.NS


class Seat(IntEnum):
    """Compass seats in clockwise order: N, E, S, W."""

    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3

    @property
    def letter(self) -> str:
        return ("N", "E", "S", "W")[self.value]

    @property
    def zh_name(self) -> str:
        return ("北", "东", "南", "西")[self.value]

    @property
    def side(self) -> Side:
        return Side.NS if self in (Seat.NORTH, Seat.SOUTH) else Side.EW

    def next(self, steps: int = 1) -> "Seat":
        return Seat((self.value + steps) % 4)

    def lho(self) -> "Seat":
        return self.next(1)

    def partner(self) -> "Seat":
        return self.next(2)

    def rho(self) -> "Seat":
        return self.next(3)

    def to_endplay(self) -> EndplayPlayer:
        return (
            EndplayPlayer.north,
            EndplayPlayer.east,
            EndplayPlayer.south,
            EndplayPlayer.west,
        )[self.value]

    @classmethod
    def from_endplay(cls, player: EndplayPlayer) -> "Seat":
        mapping = {
            EndplayPlayer.north: cls.NORTH,
            EndplayPlayer.east: cls.EAST,
            EndplayPlayer.south: cls.SOUTH,
            EndplayPlayer.west: cls.WEST,
        }
        return mapping[player]

    @classmethod
    def from_str(cls, s: str) -> "Seat":
        key = s.strip().upper()
        mapping = {
            "N": cls.NORTH,
            "NORTH": cls.NORTH,
            "北": cls.NORTH,
            "E": cls.EAST,
            "EAST": cls.EAST,
            "东": cls.EAST,
            "S": cls.SOUTH,
            "SOUTH": cls.SOUTH,
            "南": cls.SOUTH,
            "W": cls.WEST,
            "WEST": cls.WEST,
            "西": cls.WEST,
        }
        if key not in mapping:
            raise ValueError(f"Invalid seat: {s!r}")
        return mapping[key]


SEATS_ORDER: tuple[Seat, ...] = (Seat.NORTH, Seat.EAST, Seat.SOUTH, Seat.WEST)


@dataclass(frozen=True, order=True)
class Card:
    """Immutable playing card. Ordered by suit (S, H, D, C) then rank ascending."""

    suit: Suit
    rank: Rank

    @property
    def hcp(self) -> int:
        return self.rank.hcp

    @property
    def code(self) -> str:
        """Standard two-character PBN card code, e.g. 'SA', 'HT'."""
        return f"{self.suit.letter}{self.rank.letter}"

    @property
    def pretty(self) -> str:
        """Unicode display string, e.g. '♠A', '♥T'."""
        return f"{self.suit.symbol}{self.rank.letter}"

    def to_endplay(self) -> EndplayCard:
        return EndplayCard(suit=self.suit.to_endplay(), rank=self.rank.to_endplay())

    @classmethod
    def from_endplay(cls, card: EndplayCard) -> "Card":
        return cls(suit=Suit.from_endplay(card.suit), rank=Rank.from_endplay(card.rank))

    @classmethod
    def from_str(cls, s: str) -> "Card":
        text = s.strip()
        if len(text) < 2:
            raise ValueError(f"Invalid card string: {s!r}")
        # Support both 'SA'/'♠A'/'S10' and 'AS'/'A♠'/'10S'
        try:
            suit = Suit.from_str(text[0])
            rank = Rank.from_str(text[1:])
            return cls(suit=suit, rank=rank)
        except ValueError:
            pass
        try:
            suit = Suit.from_str(text[-1])
            rank = Rank.from_str(text[:-1])
            return cls(suit=suit, rank=rank)
        except ValueError as exc:
            raise ValueError(f"Invalid card string: {s!r}") from exc

    def __str__(self) -> str:
        return self.pretty


FULL_DECK: tuple[Card, ...] = tuple(
    Card(suit=s, rank=r) for s in SUITS_ORDER for r in RANKS_DESC
)
FULL_DECK_SET: frozenset[Card] = frozenset(FULL_DECK)


class Hand:
    """Validated collection of unique bridge cards."""

    def __init__(self, cards: Iterable[Card] = ()):
        seen: set[Card] = set()
        for c in cards:
            if not isinstance(c, Card):
                raise TypeError(f"Expected Card, got {type(c).__name__}")
            if c in seen:
                raise ValueError(f"Duplicate card in hand: {c.code}")
            seen.add(c)
        self._cards: frozenset[Card] = frozenset(seen)

    @classmethod
    def from_pbn(cls, pbn: str) -> "Hand":
        """Parse a single hand in PBN format, e.g. 'AQJ85.K73.A6.Q84'."""
        cleaned = pbn.strip().replace(" ", "")
        parts = cleaned.split(".")
        if len(parts) != 4:
            raise ValueError(
                f"PBN hand must have 4 dot-separated suits (S.H.D.C), got: {pbn!r}"
            )
        cards: list[Card] = []
        for suit, suit_str in zip(SUITS_ORDER, parts):
            if suit_str in ("", "-"):
                continue
            i = 0
            while i < len(suit_str):
                ch = suit_str[i]
                if ch == "1" and i + 1 < len(suit_str) and suit_str[i + 1] == "0":
                    rank = Rank.RT
                    i += 2
                else:
                    rank = Rank.from_str(ch)
                    i += 1
                card = Card(suit=suit, rank=rank)
                if card in cards:
                    raise ValueError(f"Duplicate card {card.code} in PBN hand {pbn!r}")
                cards.append(card)
        return cls(cards)

    def to_pbn(self) -> str:
        suit_strs: list[str] = []
        for suit in SUITS_ORDER:
            ranks = sorted(
                (c.rank for c in self._cards if c.suit == suit), reverse=True
            )
            suit_strs.append("".join(r.letter for r in ranks))
        return ".".join(suit_strs)

    def to_endplay(self) -> EndplayHand:
        return EndplayHand(self.to_pbn())

    @classmethod
    def from_endplay(cls, hand: EndplayHand) -> "Hand":
        return cls(Card.from_endplay(c) for c in hand)

    @property
    def cards(self) -> frozenset[Card]:
        return self._cards

    def suit_cards(self, suit: Suit) -> list[Card]:
        return sorted((c for c in self._cards if c.suit == suit), key=lambda c: -c.rank)

    def suit_length(self, suit: Suit) -> int:
        return sum(1 for c in self._cards if c.suit == suit)

    def exact_shape(self) -> tuple[int, int, int, int]:
        return tuple(self.suit_length(s) for s in SUITS_ORDER)  # type: ignore[return-value]

    def sorted_shape(self) -> tuple[int, int, int, int]:
        return tuple(sorted(self.exact_shape(), reverse=True))  # type: ignore[return-value]

    def hcp(self) -> int:
        return sum(c.hcp for c in self._cards)

    def without(self, cards_to_remove: Iterable[Card]) -> "Hand":
        rem = set(cards_to_remove)
        return Hand(self._cards - rem)

    def with_cards(self, cards_to_add: Iterable[Card]) -> "Hand":
        return Hand(list(self._cards) + list(cards_to_add))

    def __len__(self) -> int:
        return len(self._cards)

    def __contains__(self, item: object) -> bool:
        return item in self._cards

    def __iter__(self):
        return iter(sorted(self._cards, key=lambda c: (c.suit.value, -c.rank.value)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Hand):
            return NotImplemented
        return self._cards == other._cards

    def __hash__(self) -> int:
        return hash(self._cards)

    def __repr__(self) -> str:
        return f"Hand({self.to_pbn()!r})"


class Vulnerability(IntEnum):
    NONE = 0
    NS = 1
    EW = 2
    BOTH = 3

    def is_vulnerable(self, seat: Seat) -> bool:
        if self == Vulnerability.BOTH:
            return True
        if self == Vulnerability.NONE:
            return False
        if self == Vulnerability.NS:
            return seat.side == Side.NS
        return seat.side == Side.EW

    @property
    def label(self) -> str:
        return {
            Vulnerability.NONE: "None (双方无局)",
            Vulnerability.NS: "NS (南北有局)",
            Vulnerability.EW: "EW (东西有局)",
            Vulnerability.BOTH: "Both (双方有局)",
        }[self]

    @classmethod
    def from_str(cls, s: str) -> "Vulnerability":
        key = s.strip().upper()
        mapping = {
            "NONE": cls.NONE,
            "LOVE": cls.NONE,
            "0": cls.NONE,
            "-": cls.NONE,
            "O": cls.NONE,
            "NS": cls.NS,
            "N-S": cls.NS,
            "EW": cls.EW,
            "E-W": cls.EW,
            "BOTH": cls.BOTH,
            "ALL": cls.BOTH,
            "B": cls.BOTH,
        }
        if key not in mapping:
            raise ValueError(f"Invalid vulnerability: {s!r}")
        return mapping[key]


class DoubledState(IntEnum):
    UNDOUBLED = 0
    DOUBLED = 1
    REDOUBLED = 2

    @property
    def suffix(self) -> str:
        return ("", "X", "XX")[self.value]

    def to_endplay(self) -> EndplayPenalty:
        return (
            EndplayPenalty.passed,
            EndplayPenalty.doubled,
            EndplayPenalty.redoubled,
        )[self.value]

    @classmethod
    def from_endplay(cls, pen: EndplayPenalty) -> "DoubledState":
        mapping = {
            EndplayPenalty.passed: cls.UNDOUBLED,
            EndplayPenalty.doubled: cls.DOUBLED,
            EndplayPenalty.redoubled: cls.REDOUBLED,
        }
        return mapping[pen]


@dataclass(frozen=True)
class Contract:
    """Bridge contract after the auction has finished."""

    level: int
    denom: Denom
    declarer: Seat
    doubled: DoubledState = DoubledState.UNDOUBLED
    vulnerability: Vulnerability = Vulnerability.NONE

    def __post_init__(self) -> None:
        if not 1 <= self.level <= 7:
            raise ValueError(f"Contract level must be 1..7, got {self.level}")

    @property
    def dummy(self) -> Seat:
        return self.declarer.partner()

    @property
    def opening_leader(self) -> Seat:
        return self.declarer.lho()

    @property
    def left_defender(self) -> Seat:
        return self.declarer.lho()

    @property
    def right_defender(self) -> Seat:
        return self.declarer.rho()

    @property
    def target_tricks(self) -> int:
        return 6 + self.level

    @property
    def declarer_vulnerable(self) -> bool:
        return self.vulnerability.is_vulnerable(self.declarer)

    @property
    def is_declarer_ns(self) -> bool:
        return self.declarer.side == Side.NS

    def is_declarer_side(self, seat: Seat) -> bool:
        return seat.side == self.declarer.side

    @property
    def code(self) -> str:
        return f"{self.level}{self.denom.letter}{self.doubled.suffix}"

    @property
    def pretty(self) -> str:
        return f"{self.level}{self.denom.symbol}{self.doubled.suffix} ({self.declarer.letter})"

    def to_endplay(self, result: int = 0) -> EndplayContract:
        return EndplayContract(
            level=self.level,
            denom=self.denom.to_endplay(),
            declarer=self.declarer.to_endplay(),
            penalty=self.doubled.to_endplay(),
            result=result,
        )

    @classmethod
    def from_str(
        cls,
        text: str,
        declarer: Seat,
        vulnerability: Vulnerability = Vulnerability.NONE,
    ) -> "Contract":
        s = text.strip().upper().replace(" ", "")
        if not s or not s[0].isdigit():
            raise ValueError(f"Invalid contract string: {text!r}")
        level = int(s[0])
        rest = s[1:]
        doubled = DoubledState.UNDOUBLED
        if rest.endswith("XX"):
            doubled = DoubledState.REDOUBLED
            rest = rest[:-2]
        elif rest.endswith("X"):
            doubled = DoubledState.DOUBLED
            rest = rest[:-1]
        denom = Denom.from_str(rest)
        return cls(
            level=level,
            denom=denom,
            declarer=declarer,
            doubled=doubled,
            vulnerability=vulnerability,
        )


def validate_four_hands(hands: dict[Seat, Hand]) -> None:
    """Validate that all 4 hands exist, each has 13 cards, and all 52 cards are unique."""
    if set(hands.keys()) != set(SEATS_ORDER):
        raise ValueError(f"Expected all 4 seats {SEATS_ORDER}, got {list(hands.keys())}")
    seen: dict[Card, Seat] = {}
    for seat in SEATS_ORDER:
        hand = hands[seat]
        if len(hand) != 13:
            raise ValueError(
                f"Seat {seat.letter} must have exactly 13 cards, got {len(hand)}"
            )
        for card in hand:
            if card in seen:
                raise ValueError(
                    f"Duplicate card {card.code} found in both {seen[card].letter} and {seat.letter}"
                )
            seen[card] = seat
    if len(seen) != 52:
        missing = FULL_DECK_SET - set(seen.keys())
        raise ValueError(f"Deck incomplete; missing {len(missing)} cards")


def validate_two_hands(hand_a: Hand, hand_b: Hand, name_a: str = "Declarer", name_b: str = "Dummy") -> None:
    """Validate declarer + dummy 26 cards have no duplicates and 13 cards each."""
    if len(hand_a) != 13:
        raise ValueError(f"{name_a} must have 13 cards, got {len(hand_a)}")
    if len(hand_b) != 13:
        raise ValueError(f"{name_b} must have 13 cards, got {len(hand_b)}")
    overlap = hand_a.cards & hand_b.cards
    if overlap:
        codes = ", ".join(sorted(c.code for c in overlap))
        raise ValueError(f"Duplicate cards between {name_a} and {name_b}: {codes}")


def parse_card_sequence(text: str) -> list[Card]:
    """Parse whitespace/comma separated card codes like 'S3 SA S7 S4'."""
    if not text or not text.strip():
        return []
    tokens = text.replace(",", " ").replace(";", " ").split()
    return [Card.from_str(tok) for tok in tokens]
