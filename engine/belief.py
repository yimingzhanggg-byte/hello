"""Bayesian belief constraints and deal-weighting interfaces for unknown defender hands."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Iterable

from engine.cards import Card, Hand, SUITS_ORDER, Seat, Suit
from engine.game_state import PublicGameState


class UnsatisfiableConstraintsError(ValueError):
    """Raised when belief constraints contradict public state or each other."""


class DealWeighter(ABC):
    """Interface for assigning Bayesian prior/likelihood weights to sampled deals.

    V0.1 uses ``UniformWeighter`` (weight = 1.0 for all deals satisfying hard
    constraints). Future versions can plug in bidding-system or carding
    likelihood models here without modifying the sampler or evaluator.
    """

    @abstractmethod
    def weight(
        self,
        lho_original: Hand,
        rho_original: Hand,
        state: PublicGameState,
    ) -> float:
        """Return a non-negative weight for the given original 13-card defender hands."""

    @property
    def cache_id(self) -> str:
        return self.__class__.__name__


class UniformWeighter(DealWeighter):
    """Uniform prior over all deals satisfying the hard constraints."""

    def weight(
        self,
        lho_original: Hand,
        rho_original: Hand,
        state: PublicGameState,
    ) -> float:
        return 1.0


BALANCED_SORTED_SHAPES: frozenset[tuple[int, int, int, int]] = frozenset(
    {(4, 3, 3, 3), (4, 4, 3, 2), (5, 3, 3, 2)}
)


def parse_shape_spec(spec: str) -> tuple[str, tuple[int, int, int, int]]:
    """Parse a shape specification string.

    Supported formats:
    - Exact suit order (S-H-D-C): ``'5-3-3-2'`` -> ``('exact', (5, 3, 3, 2))``
    - Unordered pattern (sorted): ``'5332'`` or ``'4333'`` -> ``('sorted', (5, 3, 3, 2))``
    """
    s = spec.strip().lower()
    if "-" in s:
        parts = s.split("-")
        if len(parts) != 4 or not all(p.isdigit() for p in parts):
            raise ValueError(f"Invalid exact shape spec: {spec!r}")
        nums = tuple(int(p) for p in parts)
        if sum(nums) != 13:
            raise ValueError(f"Shape lengths must sum to 13, got {spec!r}")
        return ("exact", nums)  # type: ignore[return-value]
    if len(s) == 4 and s.isdigit():
        nums = tuple(sorted((int(ch) for ch in s), reverse=True))
        if sum(nums) != 13:
            raise ValueError(f"Shape lengths must sum to 13, got {spec!r}")
        return ("sorted", nums)  # type: ignore[return-value]
    raise ValueError(
        f"Invalid shape spec {spec!r}. Use '5-3-3-2' (exact S-H-D-C) or '5332' (any suit order) or 'balanced'."
    )


def hand_matches_shapes(hand: Hand, shape_specs: Iterable[str]) -> bool:
    """Return True if ``hand`` (13 cards) matches at least one shape spec."""
    specs = [s.strip().lower() for s in shape_specs if s.strip()]
    if not specs:
        return True
    exact = hand.exact_shape()
    sorted_sh = hand.sorted_shape()
    for spec in specs:
        if spec in ("balanced", "bal", "均型"):
            if sorted_sh in BALANCED_SORTED_SHAPES:
                return True
        else:
            kind, target = parse_shape_spec(spec)
            if kind == "exact" and exact == target:
                return True
            if kind == "sorted" and sorted_sh == target:
                return True
    return False


@dataclass(frozen=True)
class DefenderConstraint:
    """Hard constraints on a single defender's ORIGINAL 13-card hand."""

    suit_lengths: dict[Suit, tuple[int, int]] = field(
        default_factory=lambda: {s: (0, 13) for s in SUITS_ORDER}
    )
    hcp_range: tuple[int, int] = (0, 37)
    fixed_cards: frozenset[Card] = frozenset()
    allowed_shapes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Ensure all 4 suits are present and bounds are valid
        normalized: dict[Suit, tuple[int, int]] = {}
        for s in SUITS_ORDER:
            lo, hi = self.suit_lengths.get(s, (0, 13))
            if not (0 <= lo <= hi <= 13):
                raise UnsatisfiableConstraintsError(
                    f"Invalid suit length bounds for {s.letter}: ({lo}, {hi})"
                )
            normalized[s] = (lo, hi)
        object.__setattr__(self, "suit_lengths", normalized)

        h_lo, h_hi = self.hcp_range
        if not (0 <= h_lo <= h_hi <= 37):
            raise UnsatisfiableConstraintsError(
                f"Invalid HCP bounds: ({h_lo}, {h_hi})"
            )

        min_sum = sum(lo for lo, _ in normalized.values())
        max_sum = sum(hi for _, hi in normalized.values())
        if min_sum > 13:
            raise UnsatisfiableConstraintsError(
                f"Sum of minimum suit lengths ({min_sum}) exceeds 13"
            )
        if max_sum < 13:
            raise UnsatisfiableConstraintsError(
                f"Sum of maximum suit lengths ({max_sum}) is less than 13"
            )

        # Validate shape specs eagerly
        for spec in self.allowed_shapes:
            s = spec.strip().lower()
            if s and s not in ("balanced", "bal", "均型"):
                parse_shape_spec(s)

    def matches_original_hand(self, hand: Hand) -> bool:
        if len(hand) != 13:
            return False
        if self.fixed_cards and not self.fixed_cards.issubset(hand.cards):
            return False
        hcp = hand.hcp()
        if not (self.hcp_range[0] <= hcp <= self.hcp_range[1]):
            return False
        for s in SUITS_ORDER:
            lo, hi = self.suit_lengths[s]
            slen = hand.suit_length(s)
            if not (lo <= slen <= hi):
                return False
        if self.allowed_shapes and not hand_matches_shapes(hand, self.allowed_shapes):
            return False
        return True

    def cache_key(self) -> str:
        sl = ",".join(
            f"{s.letter}:{self.suit_lengths[s][0]}-{self.suit_lengths[s][1]}"
            for s in SUITS_ORDER
        )
        fc = ",".join(sorted(c.code for c in self.fixed_cards))
        sh = ",".join(sorted(self.allowed_shapes))
        return f"SL[{sl}]|HCP[{self.hcp_range[0]}-{self.hcp_range[1]}]|FC[{fc}]|SH[{sh}]"


@dataclass
class BeliefConstraints:
    """Complete belief specification for unknown defender hands."""

    by_seat: dict[Seat, DefenderConstraint] = field(default_factory=dict)
    custom_filter: Callable[[Hand, Hand], bool] | None = None
    custom_filter_id: str = ""
    weighter: DealWeighter = field(default_factory=UniformWeighter)

    def for_seat(self, seat: Seat) -> DefenderConstraint:
        return self.by_seat.get(seat, DefenderConstraint())

    def validate_against_state(self, state: PublicGameState) -> None:
        """Strictly validate that constraints are consistent with the current PublicGameState.

        Raises ``UnsatisfiableConstraintsError`` immediately on any contradiction;
        never silently relaxes constraints.
        """
        lho = state.left_defender
        rho = state.right_defender
        c_lho = self.for_seat(lho)
        c_rho = self.for_seat(rho)

        # Check overlap in fixed cards
        overlap = c_lho.fixed_cards & c_rho.fixed_cards
        if overlap:
            codes = ", ".join(sorted(c.code for c in overlap))
            raise UnsatisfiableConstraintsError(
                f"Same key card(s) assigned to both {lho.letter} and {rho.letter}: {codes}"
            )

        decl_dummy = state.declarer_initial_hand.cards | state.dummy_initial_hand.cards
        unknown = state.unknown_cards

        for seat, other, constr in ((lho, rho, c_lho), (rho, lho, c_rho)):
            played_self = set(state.played_by(seat))
            played_other = set(state.played_by(other))
            voids_self = state.inferred_voids[seat]

            for card in constr.fixed_cards:
                if card in decl_dummy:
                    raise UnsatisfiableConstraintsError(
                        f"Fixed card {card.code} for {seat.letter} is already in declarer/dummy hand"
                    )
                if card in played_other:
                    raise UnsatisfiableConstraintsError(
                        f"Fixed card {card.code} for {seat.letter} was already played by {other.letter}"
                    )
                if card in unknown and card.suit in voids_self:
                    raise UnsatisfiableConstraintsError(
                        f"Fixed card {card.code} for {seat.letter} contradicts inferred void in {card.suit.letter}"
                    )

            # Check suit length feasibility against already played cards & available unknown cards
            for suit in SUITS_ORDER:
                lo, hi = constr.suit_lengths[suit]
                played_in_suit = sum(1 for c in played_self if c.suit == suit)
                fixed_rem_in_suit = sum(
                    1 for c in constr.fixed_cards if c.suit == suit and c in unknown
                )
                avail_unknown_in_suit = sum(1 for c in unknown if c.suit == suit)

                if played_in_suit > hi:
                    raise UnsatisfiableConstraintsError(
                        f"{seat.letter} already played {played_in_suit} cards in {suit.letter}, exceeding max length {hi}"
                    )
                if suit in voids_self and lo > played_in_suit:
                    raise UnsatisfiableConstraintsError(
                        f"{seat.letter} showed void in {suit.letter} after playing {played_in_suit}, contradicting min length {lo}"
                    )
                max_possible = played_in_suit + (0 if suit in voids_self else avail_unknown_in_suit)
                if lo > max_possible:
                    raise UnsatisfiableConstraintsError(
                        f"{seat.letter} requires at least {lo} cards in {suit.letter}, but at most {max_possible} are available"
                    )
                if played_in_suit + fixed_rem_in_suit > hi:
                    raise UnsatisfiableConstraintsError(
                        f"{seat.letter} has {played_in_suit + fixed_rem_in_suit} fixed/played cards in {suit.letter}, exceeding max length {hi}"
                    )

            # Check HCP feasibility
            played_hcp = sum(c.hcp for c in played_self)
            unknown_hcp_total = sum(c.hcp for c in unknown)
            if played_hcp > constr.hcp_range[1]:
                raise UnsatisfiableConstraintsError(
                    f"{seat.letter} already played {played_hcp} HCP, exceeding max HCP {constr.hcp_range[1]}"
                )
            if played_hcp + unknown_hcp_total < constr.hcp_range[0]:
                raise UnsatisfiableConstraintsError(
                    f"{seat.letter} requires at least {constr.hcp_range[0]} HCP, but at most {played_hcp + unknown_hcp_total} remain"
                )

        # Check joint suit availability (sum of mins <= total defender cards in suit, sum of maxes >= total)
        for suit in SUITS_ORDER:
            total_def_suit = (
                sum(1 for c in state.played_by(lho) if c.suit == suit)
                + sum(1 for c in state.played_by(rho) if c.suit == suit)
                + sum(1 for c in unknown if c.suit == suit)
            )
            min_l, max_l = c_lho.suit_lengths[suit]
            min_r, max_r = c_rho.suit_lengths[suit]
            # Adjust effective max if inferred void
            if suit in state.inferred_voids[lho]:
                max_l = min(max_l, sum(1 for c in state.played_by(lho) if c.suit == suit))
            if suit in state.inferred_voids[rho]:
                max_r = min(max_r, sum(1 for c in state.played_by(rho) if c.suit == suit))
            if min_l + min_r > total_def_suit:
                raise UnsatisfiableConstraintsError(
                    f"Combined minimum lengths in {suit.letter} ({min_l}+{min_r}) exceed defender total ({total_def_suit})"
                )
            if max_l + max_r < total_def_suit:
                raise UnsatisfiableConstraintsError(
                    f"Combined maximum lengths in {suit.letter} ({max_l}+{max_r}) are less than defender total ({total_def_suit})"
                )

        # Check joint HCP feasibility
        total_def_hcp = (
            sum(c.hcp for c in state.played_by(lho))
            + sum(c.hcp for c in state.played_by(rho))
            + sum(c.hcp for c in unknown)
        )
        if c_lho.hcp_range[0] + c_rho.hcp_range[0] > total_def_hcp:
            raise UnsatisfiableConstraintsError(
                f"Combined minimum HCP ({c_lho.hcp_range[0]}+{c_rho.hcp_range[0]}) exceeds remaining defender HCP ({total_def_hcp})"
            )
        if c_lho.hcp_range[1] + c_rho.hcp_range[1] < total_def_hcp:
            raise UnsatisfiableConstraintsError(
                f"Combined maximum HCP ({c_lho.hcp_range[1]}+{c_rho.hcp_range[1]}) is less than defender HCP ({total_def_hcp})"
            )

    def cache_key(self, lho: Seat, rho: Seat) -> str:
        cf = self.custom_filter_id if self.custom_filter is not None else "none"
        return (
            f"L({lho.letter}):{self.for_seat(lho).cache_key()}|"
            f"R({rho.letter}):{self.for_seat(rho).cache_key()}|"
            f"CF:{cf}|W:{self.weighter.cache_id}"
        )
