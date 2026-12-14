"""Conditional Monte Carlo deal sampler using exact combinatorial suit decomposition."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from engine.belief import (
    BeliefConstraints,
    UnsatisfiableConstraintsError,
    shape_tuple_matches_specs,
)
from engine.cards import Card, Hand, SUITS_ORDER, Seat, Suit
from engine.game_state import PublicGameState


class SamplingError(RuntimeError):
    """Raised when conditional sampling cannot produce enough valid deals."""


class CancelledError(RuntimeError):
    """Raised when an evaluation or sampling job is cancelled by the user."""


@dataclass(frozen=True)
class SampledDeal:
    """One sampled assignment of remaining defender hands (plus reconstructed originals)."""

    lho_remaining: tuple[Card, ...]
    rho_remaining: tuple[Card, ...]
    lho_original: Hand
    rho_original: Hand
    weight: float = 1.0


@dataclass(frozen=True)
class SampleBatch:
    """Collection of valid sampled deals with telemetry."""

    lho_seat: Seat
    rho_seat: Seat
    samples: tuple[SampledDeal, ...]
    weights: np.ndarray
    seed: int
    n_requested: int
    n_attempted: int
    elapsed_ms: float

    @property
    def n_accepted(self) -> int:
        return len(self.samples)

    @property
    def acceptance_rate(self) -> float:
        return self.n_accepted / self.n_attempted if self.n_attempted > 0 else 0.0

    @property
    def effective_sample_size(self) -> float:
        if len(self.weights) == 0:
            return 0.0
        w_sum = float(np.sum(self.weights))
        w_sq_sum = float(np.sum(self.weights ** 2))
        return (w_sum * w_sum) / w_sq_sum if w_sq_sum > 0 else 0.0


class ConditionalSampler:
    """Generates strictly unbiased conditional Monte Carlo samples of unknown defender hands.

    Algorithm:
    1. Constructive pre-assignment for fixed key cards and known/inferred voids.
    2. Exact enumeration of all valid 4-suit length tuples ``k = (k0, k1, k2, k3)``
       summing to ``need_lho`` that satisfy both defenders' suit-length bounds
       and allowed-shape specs, weighted by ``prod(comb(F_i, k_i))``.
       If no valid tuple exists, raises ``UnsatisfiableConstraintsError`` immediately.
    3. Exact marginal sampling of tuple ``k`` followed by uniform without-replacement
       card selection inside each suit, then fast array-level HCP & optional
       custom_filter / Bayesian weighter evaluation.
    """

    def __init__(self, max_attempts_multiplier: int = 200, min_max_attempts: int = 25_000) -> None:
        self.max_attempts_multiplier = max_attempts_multiplier
        self.min_max_attempts = min_max_attempts

    def sample(
        self,
        state: PublicGameState,
        constraints: BeliefConstraints | None = None,
        n_samples: int = 500,
        seed: int = 42,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> SampleBatch:
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")

        t0 = time.perf_counter()
        belief = constraints if constraints is not None else BeliefConstraints()
        belief.validate_against_state(state)

        lho = state.left_defender
        rho = state.right_defender
        c_lho = belief.for_seat(lho)
        c_rho = belief.for_seat(rho)

        lho_played = state.played_by(lho)
        rho_played = state.played_by(rho)
        lho_rem_target = state.remaining_count(lho)
        rho_rem_target = state.remaining_count(rho)

        unknown_sorted = sorted(state.unknown_cards, key=lambda c: (c.suit.value, -c.rank.value))

        # Constructive pre-assignment for fixed cards and known/inferred voids
        lho_forced: list[Card] = []
        rho_forced: list[Card] = []
        free_pool: list[Card] = []

        lho_void_rem: set[Suit] = set(state.inferred_voids[lho])
        rho_void_rem: set[Suit] = set(state.inferred_voids[rho])
        for s in SUITS_ORDER:
            lho_played_s = sum(1 for c in lho_played if c.suit == s)
            rho_played_s = sum(1 for c in rho_played if c.suit == s)
            if lho_played_s >= c_lho.suit_lengths[s][1]:
                lho_void_rem.add(s)
            if rho_played_s >= c_rho.suit_lengths[s][1]:
                rho_void_rem.add(s)

        for card in unknown_sorted:
            in_lho_fixed = card in c_lho.fixed_cards
            in_rho_fixed = card in c_rho.fixed_cards
            lho_cannot = card.suit in lho_void_rem
            rho_cannot = card.suit in rho_void_rem

            if in_lho_fixed or (rho_cannot and not lho_cannot):
                if lho_cannot:
                    raise UnsatisfiableConstraintsError(
                        f"Card {card.code} cannot be placed in either {lho.letter} or {rho.letter}"
                    )
                lho_forced.append(card)
            elif in_rho_fixed or (lho_cannot and not rho_cannot):
                if rho_cannot:
                    raise UnsatisfiableConstraintsError(
                        f"Card {card.code} cannot be placed in either {lho.letter} or {rho.letter}"
                    )
                rho_forced.append(card)
            elif lho_cannot and rho_cannot:
                raise UnsatisfiableConstraintsError(
                    f"Both {lho.letter} and {rho.letter} are constrained void in {card.suit.letter}, "
                    f"but {card.code} is still unplayed"
                )
            else:
                free_pool.append(card)

        need_lho = lho_rem_target - len(lho_forced)
        need_rho = rho_rem_target - len(rho_forced)
        if need_lho < 0 or need_rho < 0 or need_lho + need_rho != len(free_pool):
            raise UnsatisfiableConstraintsError(
                f"Forced cards exceed defender hand capacity: "
                f"{lho.letter} needs {need_lho} more, {rho.letter} needs {need_rho} more, "
                f"free pool has {len(free_pool)} cards"
            )

        # Deterministic case: 0 free cards
        if len(free_pool) == 0:
            lho_orig = Hand(list(lho_played) + lho_forced)
            rho_orig = Hand(list(rho_played) + rho_forced)
            if not (
                c_lho.matches_original_hand(lho_orig)
                and c_rho.matches_original_hand(rho_orig)
                and (belief.custom_filter is None or belief.custom_filter(lho_orig, rho_orig))
            ):
                raise UnsatisfiableConstraintsError(
                    "Unique remaining defender assignment violates the specified constraints"
                )
            w = float(belief.weighter.weight(lho_orig, rho_orig, state))
            if w <= 0:
                raise UnsatisfiableConstraintsError("Weighter returned non-positive weight for unique deal")
            sd = SampledDeal(
                lho_remaining=tuple(lho_forced),
                rho_remaining=tuple(rho_forced),
                lho_original=lho_orig,
                rho_original=rho_orig,
                weight=w,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SampleBatch(
                lho_seat=lho,
                rho_seat=rho,
                samples=(sd,),
                weights=np.array([w], dtype=np.float64),
                seed=seed,
                n_requested=n_samples,
                n_attempted=1,
                elapsed_ms=elapsed_ms,
            )

        # Group free pool by suit
        suit_free_cards: list[tuple[Card, ...]] = [
            tuple(c for c in free_pool if c.suit.value == s_i) for s_i in range(4)
        ]
        suit_free_hcps: list[np.ndarray] = [
            np.array([c.hcp for c in suit_free_cards[s_i]], dtype=np.int16)
            for s_i in range(4)
        ]
        F = [len(suit_free_cards[s_i]) for s_i in range(4)]

        # Base counts from played + forced cards
        lho_base_suit = [0, 0, 0, 0]
        rho_base_suit = [0, 0, 0, 0]
        for c in lho_played:
            lho_base_suit[c.suit.value] += 1
        for c in lho_forced:
            lho_base_suit[c.suit.value] += 1
        for c in rho_played:
            rho_base_suit[c.suit.value] += 1
        for c in rho_forced:
            rho_base_suit[c.suit.value] += 1

        lho_base_hcp = sum(c.hcp for c in lho_played) + sum(c.hcp for c in lho_forced)
        rho_base_hcp = sum(c.hcp for c in rho_played) + sum(c.hcp for c in rho_forced)
        total_free_hcp = sum(int(arr.sum()) for arr in suit_free_hcps)

        # Effective suit bounds on free cards assigned to LHO
        lho_free_suit_lo = [0, 0, 0, 0]
        lho_free_suit_hi = [0, 0, 0, 0]
        for i, s in enumerate(SUITS_ORDER):
            l_lo, l_hi = c_lho.suit_lengths[s]
            r_lo, r_hi = c_rho.suit_lengths[s]
            lo_from_l = l_lo - lho_base_suit[i]
            hi_from_l = l_hi - lho_base_suit[i]
            lo_from_r = F[i] - (r_hi - rho_base_suit[i])
            hi_from_r = F[i] - (r_lo - rho_base_suit[i])
            lo_eff = max(0, lo_from_l, lo_from_r)
            hi_eff = min(F[i], hi_from_l, hi_from_r)
            if lo_eff > hi_eff:
                raise UnsatisfiableConstraintsError(
                    f"Contradictory suit-length constraints in {s.letter}"
                )
            lho_free_suit_lo[i] = lo_eff
            lho_free_suit_hi[i] = hi_eff

        lho_free_hcp_lo = max(
            0,
            c_lho.hcp_range[0] - lho_base_hcp,
            total_free_hcp - (c_rho.hcp_range[1] - rho_base_hcp),
        )
        lho_free_hcp_hi = min(
            total_free_hcp,
            c_lho.hcp_range[1] - lho_base_hcp,
            total_free_hcp - (c_rho.hcp_range[0] - rho_base_hcp),
        )
        if lho_free_hcp_lo > lho_free_hcp_hi:
            raise UnsatisfiableConstraintsError("Contradictory HCP constraints between defenders")

        # Phase 1: Exact enumeration of valid 4-suit length tuples (k0, k1, k2, k3)
        valid_tuples: list[tuple[int, int, int, int]] = []
        tuple_weights: list[int] = []
        has_lho_shapes = bool(c_lho.allowed_shapes)
        has_rho_shapes = bool(c_rho.allowed_shapes)

        for k0 in range(lho_free_suit_lo[0], lho_free_suit_hi[0] + 1):
            for k1 in range(lho_free_suit_lo[1], lho_free_suit_hi[1] + 1):
                if k0 + k1 > need_lho:
                    break
                for k2 in range(lho_free_suit_lo[2], lho_free_suit_hi[2] + 1):
                    k3 = need_lho - k0 - k1 - k2
                    if not (lho_free_suit_lo[3] <= k3 <= lho_free_suit_hi[3]):
                        continue
                    if has_lho_shapes:
                        lho_shape = (
                            lho_base_suit[0] + k0,
                            lho_base_suit[1] + k1,
                            lho_base_suit[2] + k2,
                            lho_base_suit[3] + k3,
                        )
                        if not shape_tuple_matches_specs(lho_shape, c_lho.allowed_shapes):
                            continue
                    if has_rho_shapes:
                        rho_shape = (
                            rho_base_suit[0] + F[0] - k0,
                            rho_base_suit[1] + F[1] - k1,
                            rho_base_suit[2] + F[2] - k2,
                            rho_base_suit[3] + F[3] - k3,
                        )
                        if not shape_tuple_matches_specs(rho_shape, c_rho.allowed_shapes):
                            continue
                    comb_w = (
                        math.comb(F[0], k0)
                        * math.comb(F[1], k1)
                        * math.comb(F[2], k2)
                        * math.comb(F[3], k3)
                    )
                    if comb_w > 0:
                        valid_tuples.append((k0, k1, k2, k3))
                        tuple_weights.append(comb_w)

        if not valid_tuples:
            raise UnsatisfiableConstraintsError(
                "No valid suit-length / shape distribution satisfies both defenders' constraints"
            )

        w_arr = np.array(tuple_weights, dtype=np.float64)
        probs = w_arr / float(np.sum(w_arr))
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0  # avoid float rounding overshoot

        # Phase 2: Exact marginal tuple sampling + within-suit uniform selection + HCP/filter
        rng = np.random.Generator(np.random.PCG64(seed))
        suit_idx_templates = [np.arange(F[s_i], dtype=np.int32) for s_i in range(4)]
        need_hcp_check = not (lho_free_hcp_lo <= 0 and lho_free_hcp_hi >= total_free_hcp)
        lho_forced_tuple = tuple(lho_forced)
        rho_forced_tuple = tuple(rho_forced)

        max_attempts = max(self.min_max_attempts, n_samples * self.max_attempts_multiplier)
        samples: list[SampledDeal] = []
        weights_list: list[float] = []
        attempted = 0
        report_every = max(1, n_samples // 20)
        n_tuples = len(valid_tuples)

        while len(samples) < n_samples and attempted < max_attempts:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Sampling cancelled by user")

            attempted += 1
            if n_tuples == 1:
                ks = valid_tuples[0]
            else:
                u = rng.random()
                t_idx = int(np.searchsorted(cdf, u, side="right"))
                if t_idx >= n_tuples:
                    t_idx = n_tuples - 1
                ks = valid_tuples[t_idx]

            # Sample within each suit independently and uniformly without replacement
            lho_sel_indices: list[np.ndarray | None] = [None, None, None, None]
            lho_f_hcp = 0
            for s_i in range(4):
                ki = ks[s_i]
                fi = F[s_i]
                if ki == 0:
                    continue
                if ki == fi:
                    lho_sel_indices[s_i] = suit_idx_templates[s_i]
                    if need_hcp_check:
                        lho_f_hcp += int(suit_free_hcps[s_i].sum())
                else:
                    perm = rng.permutation(suit_idx_templates[s_i])
                    sel = perm[:ki]
                    lho_sel_indices[s_i] = sel
                    if need_hcp_check:
                        lho_f_hcp += int(suit_free_hcps[s_i][sel].sum())

            if need_hcp_check and not (lho_free_hcp_lo <= lho_f_hcp <= lho_free_hcp_hi):
                continue

            lho_rem_list: list[Card] = list(lho_forced_tuple)
            rho_rem_list: list[Card] = list(rho_forced_tuple)
            for s_i in range(4):
                fi = F[s_i]
                if fi == 0:
                    continue
                cards_i = suit_free_cards[s_i]
                ki = ks[s_i]
                if ki == 0:
                    rho_rem_list.extend(cards_i)
                elif ki == fi:
                    lho_rem_list.extend(cards_i)
                else:
                    sel = lho_sel_indices[s_i]
                    assert sel is not None
                    sel_set = set(int(x) for x in sel)
                    for idx_c, card in enumerate(cards_i):
                        if idx_c in sel_set:
                            lho_rem_list.append(card)
                        else:
                            rho_rem_list.append(card)

            lho_rem_cards = tuple(lho_rem_list)
            rho_rem_cards = tuple(rho_rem_list)
            lho_orig = Hand(lho_played + lho_rem_cards)
            rho_orig = Hand(rho_played + rho_rem_cards)

            if belief.custom_filter is not None and not belief.custom_filter(lho_orig, rho_orig):
                continue

            w = float(belief.weighter.weight(lho_orig, rho_orig, state))
            if w <= 0.0:
                continue

            samples.append(
                SampledDeal(
                    lho_remaining=lho_rem_cards,
                    rho_remaining=rho_rem_cards,
                    lho_original=lho_orig,
                    rho_original=rho_orig,
                    weight=w,
                )
            )
            weights_list.append(w)

            if progress_callback is not None and len(samples) % report_every == 0:
                progress_callback(
                    0.25 * (len(samples) / n_samples),
                    f"条件采样中: {len(samples)}/{n_samples} (接受率 {len(samples)/attempted:.1%})",
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if len(samples) < n_samples:
            rate = len(samples) / attempted if attempted > 0 else 0.0
            raise SamplingError(
                f"条件发牌采样效率过低或约束无法满足：尝试 {attempted:,} 次仅获得 "
                f"{len(samples):,}/{n_samples:,} 副有效样本（接受率 {rate:.3%}）。"
                f"请检查东西家花色长度、大牌点、牌型或关键牌约束是否过于苛刻或相互矛盾。"
            )

        return SampleBatch(
            lho_seat=lho,
            rho_seat=rho,
            samples=tuple(samples),
            weights=np.array(weights_list, dtype=np.float64),
            seed=seed,
            n_requested=n_samples,
            n_attempted=attempted,
            elapsed_ms=elapsed_ms,
        )
