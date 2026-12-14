"""Conditional Monte Carlo deal sampler respecting public state and belief constraints."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from engine.belief import BeliefConstraints, UnsatisfiableConstraintsError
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
    """Generates conditional Monte Carlo samples of unknown defender hands.

    Uses constructive pre-assignment for fixed cards and known/inferred voids
    (zero-card suits), followed by uniform shuffling of remaining unknown cards
    and strict rejection checks against all hard constraints.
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

        # Constructive pre-assignment:
        # 1) Fixed cards still in unknown pool
        # 2) Suits where one defender cannot hold any more cards (inferred void or played == max_len)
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

        # Deterministic case: 0 free cards (e.g. end of hand or all remaining cards forced)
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

        # Fast precomputed arrays for rejection checks before building Hand objects
        rng = np.random.Generator(np.random.PCG64(seed))
        n_free = len(free_pool)
        free_suits = np.array([c.suit.value for c in free_pool], dtype=np.int8)
        free_hcps = np.array([c.hcp for c in free_pool], dtype=np.int16)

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
        total_free_hcp = int(np.sum(free_hcps))
        total_free_suit = [int(np.sum(free_suits == i)) for i in range(4)]

        # Effective bounds on free cards assigned to LHO (automatically checks both LHO and RHO!)
        lho_free_suit_lo = [0, 0, 0, 0]
        lho_free_suit_hi = [0, 0, 0, 0]
        for i, s in enumerate(SUITS_ORDER):
            l_lo, l_hi = c_lho.suit_lengths[s]
            r_lo, r_hi = c_rho.suit_lengths[s]
            lo_from_l = l_lo - lho_base_suit[i]
            hi_from_l = l_hi - lho_base_suit[i]
            lo_from_r = total_free_suit[i] - (r_hi - rho_base_suit[i])
            hi_from_r = total_free_suit[i] - (r_lo - rho_base_suit[i])
            lo_eff = max(0, lo_from_l, lo_from_r)
            hi_eff = min(total_free_suit[i], hi_from_l, hi_from_r)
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

        need_shape_or_custom = bool(
            c_lho.allowed_shapes or c_rho.allowed_shapes or belief.custom_filter is not None
        )

        max_attempts = max(self.min_max_attempts, n_samples * self.max_attempts_multiplier)
        samples: list[SampledDeal] = []
        weights_list: list[float] = []
        attempted = 0
        idx_arr = np.arange(n_free, dtype=np.int32)

        # Progress reporting cadence
        report_every = max(1, n_samples // 20)

        while len(samples) < n_samples and attempted < max_attempts:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Sampling cancelled by user")

            attempted += 1
            perm = rng.permutation(idx_arr)
            lho_idx = perm[:need_lho]

            # Fast HCP check
            lho_f_hcp = int(free_hcps[lho_idx].sum())
            if not (lho_free_hcp_lo <= lho_f_hcp <= lho_free_hcp_hi):
                continue

            # Fast suit length check
            lho_f_suits = free_suits[lho_idx]
            ok_suits = True
            for s_i in range(4):
                cnt = int(np.count_nonzero(lho_f_suits == s_i))
                if not (lho_free_suit_lo[s_i] <= cnt <= lho_free_suit_hi[s_i]):
                    ok_suits = False
                    break
            if not ok_suits:
                continue

            rho_idx = perm[need_lho:]
            lho_rem_cards = tuple(lho_forced) + tuple(free_pool[i] for i in lho_idx)
            rho_rem_cards = tuple(rho_forced) + tuple(free_pool[i] for i in rho_idx)
            lho_orig = Hand(lho_played + lho_rem_cards)
            rho_orig = Hand(rho_played + rho_rem_cards)

            if need_shape_or_custom:
                if not c_lho.matches_original_hand(lho_orig):
                    continue
                if not c_rho.matches_original_hand(rho_orig):
                    continue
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
