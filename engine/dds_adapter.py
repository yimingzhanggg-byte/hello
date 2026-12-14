"""DDS adapter wrapping endplay's batch double-dummy solver + single-dummy solver interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
import threading
from typing import Callable, Sequence

import numpy as np
import endplay._dds as _dds
from endplay.dds.solve import SolveMode, solve_all_boards
from endplay.types import Deal as EndplayDeal

from engine.cards import Card, Contract, Hand, Seat
from engine.game_state import PublicGameState
from engine.sampler import CancelledError, SampleBatch, SampledDeal

# endplay's solve_all_boards checks `if i > MAXNOOFBOARDS`, so <= 200 boards is safe.
DDS_MAX_BATCH = min(200, int(_dds.MAXNOOFBOARDS))


class SingleDummySolver(ABC):
    """Reserved interface for future true single-dummy / decision-tree solvers.

    Unlike PIMC (which delegates to DDS with perfect information per sample and
    therefore suffers from Strategy Fusion), a true single-dummy solver enforces
    that declarer's future choices depend only on information sets.
    """

    @property
    @abstractmethod
    def method_label(self) -> str:
        """Human-readable label identifying the solving algorithm."""

    @abstractmethod
    def solve_candidates(
        self,
        state: PublicGameState,
        batch: SampleBatch,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> tuple[list[Card], np.ndarray]:
        """Return ``(legal_moves, tricks_matrix)`` where ``tricks_matrix[m, s]`` is
        total declarer tricks (0..13) when playing ``legal_moves[m]`` in sample ``s``.
        """


def build_endplay_deal_for_state(
    state: PublicGameState,
    sample: SampledDeal,
) -> EndplayDeal:
    """Construct an ``endplay.types.Deal`` positioned at ``state.current_seat``.

    Cards already played in the *current* incomplete trick are placed back into
    their owners' hands and then replayed via ``deal.play(...)`` so DDS sees the
    exact ``curtrick``, ``first``, and ``curplayer``.
    """
    lho = state.left_defender
    rho = state.right_defender
    dec = state.declarer_seat
    dum = state.dummy_seat

    dec_rem = state.known_hand_remaining(dec)
    dum_rem = state.known_hand_remaining(dum)
    assert dec_rem is not None and dum_rem is not None

    seat_cards: dict[Seat, set[Card]] = {
        dec: set(dec_rem.cards),
        dum: set(dum_rem.cards),
        lho: set(sample.lho_remaining),
        rho: set(sample.rho_remaining),
    }

    # Include cards from the current incomplete trick before replaying them
    cur_plays = state.current_trick.plays
    for seat, card in cur_plays:
        seat_cards[seat].add(card)

    pbn = (
        f"N:{Hand(seat_cards[Seat.NORTH]).to_pbn()} "
        f"{Hand(seat_cards[Seat.EAST]).to_pbn()} "
        f"{Hand(seat_cards[Seat.SOUTH]).to_pbn()} "
        f"{Hand(seat_cards[Seat.WEST]).to_pbn()}"
    )
    deal = EndplayDeal(pbn)
    deal.trump = state.contract.denom.to_endplay()
    deal.first = state.current_trick_leader.to_endplay()

    for _seat, card in cur_plays:
        deal.play(card.to_endplay())

    return deal


def build_original_endplay_deal(
    state: PublicGameState,
    sample: SampledDeal,
    target_contract: Contract,
) -> EndplayDeal:
    """Construct the original 52-card ``endplay.types.Deal`` for another contract."""
    hands_by_seat: dict[Seat, Hand] = {
        state.declarer_seat: state.declarer_initial_hand,
        state.dummy_seat: state.dummy_initial_hand,
        state.left_defender: sample.lho_original,
        state.right_defender: sample.rho_original,
    }
    pbn = (
        f"N:{hands_by_seat[Seat.NORTH].to_pbn()} "
        f"{hands_by_seat[Seat.EAST].to_pbn()} "
        f"{hands_by_seat[Seat.SOUTH].to_pbn()} "
        f"{hands_by_seat[Seat.WEST].to_pbn()}"
    )
    deal = EndplayDeal(pbn)
    deal.trump = target_contract.denom.to_endplay()
    deal.first = target_contract.opening_leader.to_endplay()
    return deal


class PIMCDDSAdapter(SingleDummySolver):
    """Perfect Information Monte Carlo (PIMC) solver backed by endplay/DDS.

    Uses ``solve_all_boards(..., SolveMode.Default)`` to evaluate ALL legal
    candidate moves in a single multithreaded C++ DDS pass per batch of 200 deals.
    """

    @property
    def method_label(self) -> str:
        return "PIMC近似期望IMP (Perfect Information Monte Carlo + DDS)"

    def solve_candidates(
        self,
        state: PublicGameState,
        batch: SampleBatch,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> tuple[list[Card], np.ndarray]:
        """Solve all legal moves for ``state.current_seat`` across all samples."""
        if state.is_finished:
            raise ValueError("Cannot solve candidates on a finished hand")
        cur_seat = state.current_seat
        assert cur_seat is not None
        legal = state.legal_moves()
        if not legal:
            raise ValueError("No legal moves available")

        card_to_idx = {c: i for i, c in enumerate(legal)}
        n_moves = len(legal)
        n_samples = batch.n_accepted
        tricks_matrix = np.empty((n_moves, n_samples), dtype=np.int8)

        cur_is_declarer_side = state.contract.is_declarer_side(cur_seat)
        declarer_won_so_far = state.declarer_tricks
        rem_tricks_total = state.remaining_tricks_total

        for start in range(0, n_samples, DDS_MAX_BATCH):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("DDS solving cancelled by user")

            end = min(start + DDS_MAX_BATCH, n_samples)
            chunk_deals = [
                build_endplay_deal_for_state(state, batch.samples[i])
                for i in range(start, end)
            ]
            solved_list = solve_all_boards(chunk_deals, mode=SolveMode.Default)

            for offset, solved_board in enumerate(solved_list):
                sample_idx = start + offset
                seen_moves = 0
                for ep_card, score in solved_board:
                    card = Card.from_endplay(ep_card)
                    m_idx = card_to_idx.get(card)
                    if m_idx is None:
                        continue
                    # DDS returns remaining tricks for curplayer's side (including curtrick)
                    dec_rem_tricks = score if cur_is_declarer_side else (rem_tricks_total - score)
                    tricks_matrix[m_idx, sample_idx] = declarer_won_so_far + dec_rem_tricks
                    seen_moves += 1
                if seen_moves != n_moves:
                    raise RuntimeError(
                        f"DDS returned {seen_moves} moves, expected {n_moves} for sample {sample_idx}"
                    )

            if progress_callback is not None:
                frac = 0.25 + 0.70 * (end / n_samples)
                progress_callback(frac, f"DDS批量求解中: {end}/{n_samples} 副")

        return legal, tricks_matrix

    def solve_state_tricks(
        self,
        state: PublicGameState,
        batch: SampleBatch,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> np.ndarray:
        """Solve optimal double-dummy total declarer tricks from the current node.

        Used on defender turns (where declarer does not choose a card) to track
        the valuation curve smoothly across every ply.
        """
        if state.is_finished:
            return np.full(batch.n_accepted, state.declarer_tricks, dtype=np.int8)

        cur_seat = state.current_seat
        assert cur_seat is not None
        cur_is_declarer_side = state.contract.is_declarer_side(cur_seat)
        declarer_won_so_far = state.declarer_tricks
        rem_tricks_total = state.remaining_tricks_total

        n_samples = batch.n_accepted
        out = np.empty(n_samples, dtype=np.int8)

        for start in range(0, n_samples, DDS_MAX_BATCH):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("DDS solving cancelled by user")

            end = min(start + DDS_MAX_BATCH, n_samples)
            chunk_deals = [
                build_endplay_deal_for_state(state, batch.samples[i])
                for i in range(start, end)
            ]
            solved_list = solve_all_boards(chunk_deals, mode=SolveMode.OptimalOne)
            for offset, solved_board in enumerate(solved_list):
                sample_idx = start + offset
                first_pair = next(iter(solved_board), None)
                if first_pair is None:
                    raise RuntimeError(f"DDS returned empty solution for sample {sample_idx}")
                _ep_card, score = first_pair
                dec_rem = score if cur_is_declarer_side else (rem_tricks_total - score)
                out[sample_idx] = declarer_won_so_far + dec_rem

            if progress_callback is not None:
                frac = 0.25 + 0.70 * (end / n_samples)
                progress_callback(frac, f"DDS局面估值中: {end}/{n_samples} 副")

        return out

    def solve_other_table_contract(
        self,
        state: PublicGameState,
        batch: SampleBatch,
        other_contract: Contract,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        """Research mode: solve ``other_contract`` double-dummy on each sampled 52-card deal.

        Returns an array of shape ``(n_samples,)`` with total tricks won by
        ``other_contract.declarer``'s side.
        """
        n_samples = batch.n_accepted
        out = np.empty(n_samples, dtype=np.int8)
        # Opening leader is on the defense side of other_contract -> DDS returns defense tricks
        for start in range(0, n_samples, DDS_MAX_BATCH):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Other-table DDS solving cancelled by user")
            end = min(start + DDS_MAX_BATCH, n_samples)
            chunk_deals = [
                build_original_endplay_deal(state, batch.samples[i], other_contract)
                for i in range(start, end)
            ]
            solved_list = solve_all_boards(chunk_deals, mode=SolveMode.OptimalOne)
            for offset, solved_board in enumerate(solved_list):
                sample_idx = start + offset
                first_pair = next(iter(solved_board), None)
                if first_pair is None:
                    raise RuntimeError(
                        f"DDS returned empty other-table solution for sample {sample_idx}"
                    )
                _ep_card, defense_tricks = first_pair
                out[sample_idx] = 13 - defense_tricks

        return out
