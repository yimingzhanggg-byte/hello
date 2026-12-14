"""Public game state (strictly isolated from hidden defender hands) and replay records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from engine.cards import (
    Card,
    Contract,
    FULL_DECK_SET,
    Hand,
    SEATS_ORDER,
    Seat,
    Suit,
    validate_four_hands,
    validate_two_hands,
)


class IllegalPlayError(ValueError):
    """Raised when an attempted card play violates bridge rules."""


@dataclass(frozen=True)
class Trick:
    """A single trick (in progress or completed)."""

    leader: Seat
    plays: tuple[tuple[Seat, Card], ...]
    trump: Suit | None

    @property
    def is_complete(self) -> bool:
        return len(self.plays) == 4

    @property
    def led_suit(self) -> Suit | None:
        return self.plays[0][1].suit if self.plays else None

    @property
    def winner(self) -> Seat | None:
        if not self.is_complete:
            return None
        led = self.plays[0][1].suit
        best_seat, best_card = self.plays[0]
        for seat, card in self.plays[1:]:
            if self._beats(card, best_card, led, self.trump):
                best_seat, best_card = seat, card
        return best_seat

    @staticmethod
    def _beats(challenger: Card, current_best: Card, led: Suit, trump: Suit | None) -> bool:
        if trump is not None:
            c_trump = challenger.suit == trump
            b_trump = current_best.suit == trump
            if c_trump and not b_trump:
                return True
            if b_trump and not c_trump:
                return False
            if c_trump and b_trump:
                return challenger.rank > current_best.rank
        if challenger.suit == current_best.suit:
            return challenger.rank > current_best.rank
        return False


class PublicGameState:
    """Declarer's strictly isolated information state at a point in the play.

    Contains ONLY:
    - The contract (level, denom, declarer, doubled, vulnerability)
    - Declarer's initial 13 cards
    - Dummy's initial 13 cards
    - The chronological play history up to the current node

    NEVER holds hidden defender hands. All derived properties (tricks,
    current_seat, inferred voids, remaining known cards) are computed purely
    from this public information.
    """

    def __init__(
        self,
        contract: Contract,
        declarer_hand: Hand,
        dummy_hand: Hand,
        play_history: Sequence[tuple[Seat, Card]] = (),
    ) -> None:
        validate_two_hands(declarer_hand, dummy_hand, "Declarer", "Dummy")
        self._contract = contract
        self._declarer_initial = declarer_hand
        self._dummy_initial = dummy_hand
        self._play_history: list[tuple[Seat, Card]] = []

        # Track state incrementally
        self._played_cards: set[Card] = set()
        self._played_by_seat: dict[Seat, list[Card]] = {s: [] for s in SEATS_ORDER}
        self._inferred_voids: dict[Seat, set[Suit]] = {s: set() for s in SEATS_ORDER}
        self._completed_tricks: list[Trick] = []
        self._current_trick_leader: Seat = contract.opening_leader
        self._current_trick_plays: list[tuple[Seat, Card]] = []
        self._declarer_tricks: int = 0
        self._defense_tricks: int = 0

        for seat, card in play_history:
            self._apply_play_inplace(seat, card)

    @property
    def contract(self) -> Contract:
        return self._contract

    @property
    def declarer_seat(self) -> Seat:
        return self._contract.declarer

    @property
    def dummy_seat(self) -> Seat:
        return self._contract.dummy

    @property
    def left_defender(self) -> Seat:
        return self._contract.left_defender

    @property
    def right_defender(self) -> Seat:
        return self._contract.right_defender

    @property
    def declarer_initial_hand(self) -> Hand:
        return self._declarer_initial

    @property
    def dummy_initial_hand(self) -> Hand:
        return self._dummy_initial

    @property
    def play_history(self) -> tuple[tuple[Seat, Card], ...]:
        return tuple(self._play_history)

    @property
    def step(self) -> int:
        """Number of cards played so far (0..52)."""
        return len(self._play_history)

    @property
    def is_finished(self) -> bool:
        return len(self._completed_tricks) == 13

    @property
    def completed_tricks(self) -> tuple[Trick, ...]:
        return tuple(self._completed_tricks)

    @property
    def current_trick(self) -> Trick:
        return Trick(
            leader=self._current_trick_leader,
            plays=tuple(self._current_trick_plays),
            trump=self._contract.denom.trump_suit,
        )

    @property
    def current_trick_leader(self) -> Seat:
        return self._current_trick_leader

    @property
    def current_seat(self) -> Seat | None:
        if self.is_finished:
            return None
        return self._current_trick_leader.next(len(self._current_trick_plays))

    @property
    def is_declarer_turn(self) -> bool:
        seat = self.current_seat
        if seat is None:
            return False
        return seat in (self.declarer_seat, self.dummy_seat)

    @property
    def declarer_tricks(self) -> int:
        return self._declarer_tricks

    @property
    def defense_tricks(self) -> int:
        return self._defense_tricks

    @property
    def remaining_tricks_total(self) -> int:
        return 13 - len(self._completed_tricks)

    @property
    def played_cards(self) -> frozenset[Card]:
        return frozenset(self._played_cards)

    def played_by(self, seat: Seat) -> tuple[Card, ...]:
        return tuple(self._played_by_seat[seat])

    def remaining_count(self, seat: Seat) -> int:
        return 13 - len(self._played_by_seat[seat])

    def known_hand_initial(self, seat: Seat) -> Hand | None:
        if seat == self.declarer_seat:
            return self._declarer_initial
        if seat == self.dummy_seat:
            return self._dummy_initial
        return None

    def known_hand_remaining(self, seat: Seat) -> Hand | None:
        init = self.known_hand_initial(seat)
        if init is None:
            return None
        return init.without(self._played_by_seat[seat])

    @property
    def unknown_cards(self) -> frozenset[Card]:
        """Cards currently held by the two defenders (unplayed and not in declarer/dummy)."""
        known_all = (
            self._declarer_initial.cards
            | self._dummy_initial.cards
            | self._played_cards
        )
        return FULL_DECK_SET - known_all

    @property
    def inferred_voids(self) -> dict[Seat, frozenset[Suit]]:
        return {s: frozenset(v) for s, v in self._inferred_voids.items()}

    def legal_moves(self) -> list[Card]:
        """Return all legal cards for ``current_seat`` based on public information.

        For declarer/dummy: exact legal cards from their remaining hand, enforcing follow-suit.
        For defenders: all unknown cards consistent with follow-suit & previously inferred voids.
        """
        seat = self.current_seat
        if seat is None:
            return []
        led_suit = self._current_trick_plays[0][1].suit if self._current_trick_plays else None

        known_rem = self.known_hand_remaining(seat)
        if known_rem is not None:
            if led_suit is not None:
                in_suit = known_rem.suit_cards(led_suit)
                if in_suit:
                    return in_suit
            return list(known_rem)

        # Defender turn: any unknown card not in an already-inferred void suit for this defender
        voids = self._inferred_voids[seat]
        candidates = [c for c in self.unknown_cards if c.suit not in voids]
        # Note: if defender still has unknown cards in led_suit, they could follow OR show out
        # (since we don't know their exact holding unless they are known void).
        return sorted(candidates, key=lambda c: (c.suit.value, -c.rank.value))

    def _apply_play_inplace(self, seat: Seat, card: Card) -> None:
        if self.is_finished:
            raise IllegalPlayError("Hand is already finished (52 cards played)")
        expected_seat = self.current_seat
        if seat != expected_seat:
            raise IllegalPlayError(
                f"It is {expected_seat.letter}'s turn, not {seat.letter}'s"
            )
        if card in self._played_cards:
            raise IllegalPlayError(f"Card {card.code} has already been played")

        known_rem = self.known_hand_remaining(seat)
        led_suit = self._current_trick_plays[0][1].suit if self._current_trick_plays else None

        if known_rem is not None:
            if card not in known_rem:
                raise IllegalPlayError(
                    f"{seat.letter} does not hold {card.code}"
                )
            if led_suit is not None and card.suit != led_suit and known_rem.suit_length(led_suit) > 0:
                raise IllegalPlayError(
                    f"{seat.letter} must follow suit {led_suit.letter}; cannot play {card.code}"
                )
        else:
            # Defender: cannot play a card belonging to declarer or dummy
            if card in self._declarer_initial or card in self._dummy_initial:
                raise IllegalPlayError(
                    f"Defender {seat.letter} cannot play {card.code} (held by declarer/dummy)"
                )
            # Defender cannot play a suit they already showed out of
            if card.suit in self._inferred_voids[seat]:
                raise IllegalPlayError(
                    f"Defender {seat.letter} already showed void in {card.suit.letter}; cannot play {card.code}"
                )
            # Record inferred void if defender failed to follow suit
            if led_suit is not None and card.suit != led_suit:
                self._inferred_voids[seat].add(led_suit)

        self._play_history.append((seat, card))
        self._played_cards.add(card)
        self._played_by_seat[seat].append(card)
        self._current_trick_plays.append((seat, card))

        if len(self._current_trick_plays) == 4:
            trick = Trick(
                leader=self._current_trick_leader,
                plays=tuple(self._current_trick_plays),
                trump=self._contract.denom.trump_suit,
            )
            winner = trick.winner
            assert winner is not None
            self._completed_tricks.append(trick)
            if self._contract.is_declarer_side(winner):
                self._declarer_tricks += 1
            else:
                self._defense_tricks += 1
            self._current_trick_leader = winner
            self._current_trick_plays = []

    def play(self, card: Card, seat: Seat | None = None) -> "PublicGameState":
        """Return a new PublicGameState after playing ``card`` (immutable transition)."""
        target_seat = self.current_seat if seat is None else seat
        if target_seat is None:
            raise IllegalPlayError("Hand is already finished")
        new_history = list(self._play_history) + [(target_seat, card)]
        return PublicGameState(
            contract=self._contract,
            declarer_hand=self._declarer_initial,
            dummy_hand=self._dummy_initial,
            play_history=new_history,
        )

    def undo(self, steps: int = 1) -> "PublicGameState":
        """Return a new PublicGameState rolled back by ``steps`` cards."""
        if steps < 0:
            raise ValueError("steps must be >= 0")
        keep = max(0, len(self._play_history) - steps)
        return self.at_step(keep)

    def at_step(self, step: int) -> "PublicGameState":
        """Return a new PublicGameState truncated to ``step`` plays."""
        if not 0 <= step <= len(self._play_history):
            raise ValueError(f"step must be in 0..{len(self._play_history)}, got {step}")
        return PublicGameState(
            contract=self._contract,
            declarer_hand=self._declarer_initial,
            dummy_hand=self._dummy_initial,
            play_history=self._play_history[:step],
        )

    def cache_key(self) -> str:
        """Canonical cache key representing the exact public information state."""
        plays = ",".join(f"{s.letter}:{c.code}" for s, c in self._play_history)
        return (
            f"{self._contract.code}|{self._contract.declarer.letter}|"
            f"{self._contract.vulnerability.value}|"
            f"D:{self._declarer_initial.to_pbn()}|"
            f"M:{self._dummy_initial.to_pbn()}|"
            f"P:{plays}"
        )


@dataclass(frozen=True)
class FullDealRecord:
    """Complete 4-hand deal for PBN/LIN import and post-mortem replay.

    IMPORTANT: True defender hands are kept ONLY in this replay container and
    are NEVER passed into ``PublicGameState`` or the evaluation engine.
    """

    hands: dict[Seat, Hand]
    contract: Contract
    play_sequence: tuple[Card, ...] = ()
    title: str = ""
    description: str = ""
    benchmark_ns_score: int | None = None
    other_table_contract: Contract | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        validate_four_hands(self.hands)
        # Validate play_sequence if provided
        if self.play_sequence:
            state = self.to_public_state(0)
            rem = {s: set(self.hands[s].cards) for s in SEATS_ORDER}
            for card in self.play_sequence:
                seat = state.current_seat
                assert seat is not None
                if card not in rem[seat]:
                    raise IllegalPlayError(
                        f"Replay card {card.code} is not in {seat.letter}'s true hand"
                    )
                led = state.current_trick.led_suit
                if led is not None and card.suit != led:
                    if any(c.suit == led for c in rem[seat]):
                        raise IllegalPlayError(
                            f"Replay card {card.code} revokes for {seat.letter} (must follow {led.letter})"
                        )
                rem[seat].remove(card)
                state = state.play(card, seat=seat)

    def to_public_state(self, step: int = 0) -> PublicGameState:
        """Project into a strictly isolated PublicGameState at ``step`` cards played."""
        if not 0 <= step <= len(self.play_sequence):
            raise ValueError(
                f"step must be in 0..{len(self.play_sequence)}, got {step}"
            )
        state = PublicGameState(
            contract=self.contract,
            declarer_hand=self.hands[self.contract.declarer],
            dummy_hand=self.hands[self.contract.dummy],
        )
        for card in self.play_sequence[:step]:
            state = state.play(card)
        return state

    def true_remaining_hand(self, seat: Seat, public_state: PublicGameState) -> Hand:
        """Return a seat's true remaining cards (for post-mortem UI toggle ONLY)."""
        return self.hands[seat].without(public_state.played_by(seat))

    def is_compatible_with_play_history(self, public_state: PublicGameState) -> bool:
        """Return True iff every card in ``public_state.play_history`` belongs to its
        seat's true initial hand and obeys true follow-suit rules."""
        if (
            self.hands[self.contract.declarer] != public_state.declarer_initial_hand
            or self.hands[self.contract.dummy] != public_state.dummy_initial_hand
            or self.contract != public_state.contract
        ):
            return False
        rem = {s: set(self.hands[s].cards) for s in SEATS_ORDER}
        cur_trick_len = 0
        led_suit: Suit | None = None
        for seat, card in public_state.play_history:
            if card not in rem[seat]:
                return False
            if cur_trick_len == 0:
                led_suit = card.suit
            elif led_suit is not None and card.suit != led_suit:
                if any(c.suit == led_suit for c in rem[seat]):
                    return False
            rem[seat].remove(card)
            cur_trick_len += 1
            if cur_trick_len == 4:
                cur_trick_len = 0
                led_suit = None
        return True

    def choose_dds_defense_card(self, public_state: PublicGameState) -> Card:
        """UI-layer table simulator ONLY: choose an optimal DDS defense card using the
        true 4 hands when exploring a variation branch.

        NEVER called by ``BridgeFishEvaluator`` or any declarer valuation code.
        """
        if public_state.is_finished or public_state.is_declarer_turn:
            raise IllegalPlayError("Not a defender turn")
        if not self.is_compatible_with_play_history(public_state):
            raise IllegalPlayError("Current play history is incompatible with true deal hands")

        from endplay.dds.solve import SolveMode, solve_board
        from endplay.types import Deal as EndplayDeal

        seat_cards: dict[Seat, set[Card]] = {
            s: set(self.true_remaining_hand(s, public_state).cards) for s in SEATS_ORDER
        }
        cur_plays = public_state.current_trick.plays
        for seat, card in cur_plays:
            seat_cards[seat].add(card)

        pbn = (
            f"N:{Hand(seat_cards[Seat.NORTH]).to_pbn()} "
            f"{Hand(seat_cards[Seat.EAST]).to_pbn()} "
            f"{Hand(seat_cards[Seat.SOUTH]).to_pbn()} "
            f"{Hand(seat_cards[Seat.WEST]).to_pbn()}"
        )
        deal = EndplayDeal(pbn)
        deal.trump = public_state.contract.denom.to_endplay()
        deal.first = public_state.current_trick_leader.to_endplay()
        for _seat, card in cur_plays:
            deal.play(card.to_endplay())

        solved = solve_board(deal, mode=SolveMode.OptimalOne)
        first_pair = next(iter(solved), None)
        if first_pair is None:
            raise RuntimeError("DDS failed to produce a legal defense card")
        return Card.from_endplay(first_pair[0])

