"""DDS adapter wrapping endplay's batch double-dummy solver + decoupled SingleDummySolver
interface + linear-time OneStepInfoSetSolver (mitigating Strategy Fusion).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
import threading
from typing import Callable, Iterable

import numpy as np
import endplay._dds as _dds
from endplay.dds.solve import SolveMode, solve_all_boards
from endplay.types import Deal as EndplayDeal

from engine.cards import Card, Contract, Hand, SEATS_ORDER, SUITS_ORDER, Seat, Suit
from engine.game_state import PublicGameState, Trick
from engine.sampler import CancelledError, SampleBatch, SampledDeal
from engine.scoring import (
    calculate_ns_scores_vectorized,
    declarer_imps_from_ns_scores_vectorized,
)

# endplay's solve_all_boards checks `if i > MAXNOOFBOARDS`, so <= 200 boards is safe.
DDS_MAX_BATCH = min(200, int(_dds.MAXNOOFBOARDS))


def _cards_to_pbn_fast(cards: Iterable[Card]) -> str:
    """Fast PBN hand formatter without constructing a validated Hand object."""
    buckets: list[list[int]] = [[], [], [], []]
    for c in cards:
        buckets[c.suit.value].append(c.rank.value)
    rank_chars = "??23456789TJQKA"
    parts: list[str] = []
    for b in buckets:
        if b:
            b.sort(reverse=True)
            parts.append("".join(rank_chars[r] for r in b))
        else:
            parts.append("")
    return ".".join(parts)


def _all_legal_moves_strictly_equivalent(
    state: PublicGameState, legal_moves: list[Card]
) -> bool:
    """Return True if all legal moves belong to one suit and are strictly touching/equivalent
    under current public information (no unknown card lies strictly between their ranks)."""
    if len(legal_moves) <= 1:
        return True
    suit = legal_moves[0].suit
    if any(c.suit != suit for c in legal_moves[1:]):
        return False
    ranks = sorted(c.rank.value for c in legal_moves)
    low_r, high_r = ranks[0], ranks[-1]
    unknown_ranks = {c.rank.value for c in state.unknown_cards if c.suit == suit}
    # If any unknown card lies strictly between low_r and high_r, the cards are NOT equivalent
    for r in range(low_r + 1, high_r):
        if r in unknown_ranks:
            return False
    return True


def _solve_trick_13_fast(
    state: PublicGameState, batch: SampleBatch
) -> tuple[list[Card], np.ndarray]:
    """Pure-Python/NumPy exact solver for the 13th (final) trick — zero C++ DDS calls."""
    cur_seat = state.current_seat
    assert cur_seat is not None
    legal = state.legal_moves()
    assert len(legal) == 1
    chosen = legal[0]

    dec = state.declarer_seat
    dum = state.dummy_seat
    lho = state.left_defender
    rho = state.right_defender
    dec_rem = state.known_hand_remaining(dec)
    dum_rem = state.known_hand_remaining(dum)
    assert dec_rem is not None and dum_rem is not None

    trump = state.contract.denom.trump_suit
    leader = state.current_trick_leader
    cur_plays = list(state.current_trick.plays)
    dec_won_so_far = state.declarer_tricks

    n_samples = batch.n_accepted
    out = np.empty((1, n_samples), dtype=np.int8)

    # Pre-extract single remaining card for dec/dum if they haven't played yet on trick 13
    dec_card = next(iter(dec_rem), None)
    dum_card = next(iter(dum_rem), None)

    for s_idx, sample in enumerate(batch.samples):
        plays = list(cur_plays)
        plays.append((cur_seat, chosen))
        seat_rem_map: dict[Seat, Card | None] = {
            dec: None if cur_seat == dec else dec_card,
            dum: None if cur_seat == dum else dum_card,
            lho: sample.lho_remaining[0] if sample.lho_remaining else None,
            rho: sample.rho_remaining[0] if sample.rho_remaining else None,
        }
        if cur_seat in (lho, rho):
            seat_rem_map[cur_seat] = None

        while len(plays) < 4:
            nxt_seat = leader.next(len(plays))
            nxt_card = seat_rem_map[nxt_seat]
            assert nxt_card is not None
            plays.append((nxt_seat, nxt_card))

        trick = Trick(leader=leader, plays=tuple(plays), trump=trump)
        winner = trick.winner
        assert winner is not None
        won = 1 if state.contract.is_declarer_side(winner) else 0
        out[0, s_idx] = dec_won_so_far + won

    return legal, out


class SingleDummySolver(ABC):
    """Abstract interface for declarer play solvers (PIMC or true single-dummy)."""

    @property
    @abstractmethod
    def method_label(self) -> str:
        """Human-readable label identifying the solving algorithm."""

    @property
    def cache_id(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def solve_candidates(
        self,
        state: PublicGameState,
        batch: SampleBatch,
        benchmark_ns_scores: np.ndarray | int | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> tuple[list[Card], np.ndarray]:
        """Return ``(legal_moves, tricks_matrix)`` where ``tricks_matrix[m, s]`` is
        total declarer tricks (0..13) when playing ``legal_moves[m]`` in sample ``s``.
        """

    def solve_state_tricks(
        self,
        state: PublicGameState,
        batch: SampleBatch,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> np.ndarray:
        """Solve total declarer tricks from the current node (e.g. on defender turns).

        Default implementation delegates to ``solve_candidates`` and takes the
        optimal move for ``state.current_seat``'s side; subclasses may override
        for faster single-value evaluation.
        """
        if state.is_finished:
            return np.full(batch.n_accepted, state.declarer_tricks, dtype=np.int8)
        cur_seat = state.current_seat
        assert cur_seat is not None
        _moves, mat = self.solve_candidates(
            state,
            batch,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
        if state.contract.is_declarer_side(cur_seat):
            return np.max(mat, axis=0)
        return np.min(mat, axis=0)


def _prepare_fixed_deal_parts(
    state: PublicGameState,
) -> tuple[dict[Seat, str], dict[Seat, tuple[Card, ...]], list[Card]]:
    """Precompute declarer/dummy PBN strings (including curtrick cards) once per node."""
    dec = state.declarer_seat
    dum = state.dummy_seat
    lho = state.left_defender
    rho = state.right_defender

    dec_rem = state.known_hand_remaining(dec)
    dum_rem = state.known_hand_remaining(dum)
    assert dec_rem is not None and dum_rem is not None

    dec_cards = set(dec_rem.cards)
    dum_cards = set(dum_rem.cards)
    lho_cur: list[Card] = []
    rho_cur: list[Card] = []
    cur_cards: list[Card] = []

    for seat, card in state.current_trick.plays:
        cur_cards.append(card)
        if seat == dec:
            dec_cards.add(card)
        elif seat == dum:
            dum_cards.add(card)
        elif seat == lho:
            lho_cur.append(card)
        elif seat == rho:
            rho_cur.append(card)

    fixed_pbn = {
        dec: _cards_to_pbn_fast(dec_cards),
        dum: _cards_to_pbn_fast(dum_cards),
    }
    def_cur_extra = {
        lho: tuple(lho_cur),
        rho: tuple(rho_cur),
    }
    return fixed_pbn, def_cur_extra, cur_cards


def build_endplay_deal_for_state(
    state: PublicGameState,
    sample: SampledDeal,
    _fixed_pbn: dict[Seat, str] | None = None,
    _def_cur_extra: dict[Seat, tuple[Card, ...]] | None = None,
    _cur_ep_cards: list | None = None,
) -> EndplayDeal:
    """Construct an ``endplay.types.Deal`` positioned at ``state.current_seat``."""
    if _fixed_pbn is None or _def_cur_extra is None:
        _fixed_pbn, _def_cur_extra, cur_cards = _prepare_fixed_deal_parts(state)
        _cur_ep_cards = [c.to_endplay() for c in cur_cards]
    assert _cur_ep_cards is not None

    lho = state.left_defender
    rho = state.right_defender
    lho_extra = _def_cur_extra[lho]
    rho_extra = _def_cur_extra[rho]

    pbn_by_seat: dict[Seat, str] = dict(_fixed_pbn)
    pbn_by_seat[lho] = _cards_to_pbn_fast(
        sample.lho_remaining + lho_extra if lho_extra else sample.lho_remaining
    )
    pbn_by_seat[rho] = _cards_to_pbn_fast(
        sample.rho_remaining + rho_extra if rho_extra else sample.rho_remaining
    )

    pbn = (
        f"N:{pbn_by_seat[Seat.NORTH]} "
        f"{pbn_by_seat[Seat.EAST]} "
        f"{pbn_by_seat[Seat.SOUTH]} "
        f"{pbn_by_seat[Seat.WEST]}"
    )
    deal = EndplayDeal(pbn)
    deal.trump = state.contract.denom.to_endplay()
    deal.first = state.current_trick_leader.to_endplay()

    for ep_c in _cur_ep_cards:
        deal.play(ep_c)

    return deal


def build_original_endplay_deal(
    state: PublicGameState,
    sample: SampledDeal,
    target_contract: Contract,
    _fixed_orig_pbn: dict[Seat, str] | None = None,
) -> EndplayDeal:
    """Construct the original 52-card ``endplay.types.Deal`` for another contract."""
    if _fixed_orig_pbn is None:
        _fixed_orig_pbn = {
            state.declarer_seat: state.declarer_initial_hand.to_pbn(),
            state.dummy_seat: state.dummy_initial_hand.to_pbn(),
        }
    pbn_by_seat: dict[Seat, str] = dict(_fixed_orig_pbn)
    pbn_by_seat[state.left_defender] = sample.lho_original.to_pbn()
    pbn_by_seat[state.right_defender] = sample.rho_original.to_pbn()

    pbn = (
        f"N:{pbn_by_seat[Seat.NORTH]} "
        f"{pbn_by_seat[Seat.EAST]} "
        f"{pbn_by_seat[Seat.SOUTH]} "
        f"{pbn_by_seat[Seat.WEST]}"
    )
    deal = EndplayDeal(pbn)
    deal.trump = target_contract.denom.to_endplay()
    deal.first = target_contract.opening_leader.to_endplay()
    return deal


class PIMCDDSAdapter(SingleDummySolver):
    """Perfect Information Monte Carlo (PIMC) solver backed by endplay/DDS.

    Includes:
    - Precomputed declarer/dummy PBN strings outside the sample loop.
    - Pure-Python trick-13 fast path (0 DDS calls).
    - Single-equivalence-class fast path (``SolveMode.OptimalOne``).
    - 200-board multithreaded C++ DDS batching via ``solve_all_boards``.
    """

    @property
    def method_label(self) -> str:
        return "PIMC近似期望IMP (Perfect Information Monte Carlo + DDS)"

    @property
    def cache_id(self) -> str:
        return "PIMCDDSAdapter()"

    def solve_candidates(
        self,
        state: PublicGameState,
        batch: SampleBatch,
        benchmark_ns_scores: np.ndarray | int | None = None,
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

        # Fast path 1: trick 13 (last trick) — solve in memory without C++ DDS
        if state.remaining_tricks_total == 1 and len(legal) == 1:
            if progress_callback is not None:
                progress_callback(0.95, "终局第 13 墩快速判定完成")
            return _solve_trick_13_fast(state, batch)

        # Fast path 2: all legal moves are strictly equivalent under public info
        if _all_legal_moves_strictly_equivalent(state, legal):
            vec = self.solve_state_tricks(
                state,
                batch,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
            )
            tricks_matrix = np.broadcast_to(vec[np.newaxis, :], (len(legal), batch.n_accepted)).copy()
            return legal, tricks_matrix

        card_to_idx = {c: i for i, c in enumerate(legal)}
        n_moves = len(legal)
        n_samples = batch.n_accepted
        tricks_matrix = np.empty((n_moves, n_samples), dtype=np.int8)

        cur_is_declarer_side = state.contract.is_declarer_side(cur_seat)
        declarer_won_so_far = state.declarer_tricks
        rem_tricks_total = state.remaining_tricks_total

        fixed_pbn, def_cur_extra, cur_cards = _prepare_fixed_deal_parts(state)
        cur_ep_cards = [c.to_endplay() for c in cur_cards]

        for start in range(0, n_samples, DDS_MAX_BATCH):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("DDS solving cancelled by user")

            end = min(start + DDS_MAX_BATCH, n_samples)
            chunk_deals = [
                build_endplay_deal_for_state(
                    state,
                    batch.samples[i],
                    _fixed_pbn=fixed_pbn,
                    _def_cur_extra=def_cur_extra,
                    _cur_ep_cards=cur_ep_cards,
                )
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
        """Solve optimal double-dummy total declarer tricks from the current node."""
        if state.is_finished:
            return np.full(batch.n_accepted, state.declarer_tricks, dtype=np.int8)

        cur_seat = state.current_seat
        assert cur_seat is not None

        if state.remaining_tricks_total == 1 and len(state.legal_moves()) == 1:
            _m, mat = _solve_trick_13_fast(state, batch)
            return mat[0]

        cur_is_declarer_side = state.contract.is_declarer_side(cur_seat)
        declarer_won_so_far = state.declarer_tricks
        rem_tricks_total = state.remaining_tricks_total

        n_samples = batch.n_accepted
        out = np.empty(n_samples, dtype=np.int8)

        fixed_pbn, def_cur_extra, cur_cards = _prepare_fixed_deal_parts(state)
        cur_ep_cards = [c.to_endplay() for c in cur_cards]

        for start in range(0, n_samples, DDS_MAX_BATCH):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("DDS solving cancelled by user")

            end = min(start + DDS_MAX_BATCH, n_samples)
            chunk_deals = [
                build_endplay_deal_for_state(
                    state,
                    batch.samples[i],
                    _fixed_pbn=fixed_pbn,
                    _def_cur_extra=def_cur_extra,
                    _cur_ep_cards=cur_ep_cards,
                )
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
        """Research mode: solve ``other_contract`` double-dummy on each sampled 52-card deal."""
        n_samples = batch.n_accepted
        out = np.empty(n_samples, dtype=np.int8)
        fixed_orig_pbn = {
            state.declarer_seat: state.declarer_initial_hand.to_pbn(),
            state.dummy_seat: state.dummy_initial_hand.to_pbn(),
        }
        for start in range(0, n_samples, DDS_MAX_BATCH):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Other-table DDS solving cancelled by user")
            end = min(start + DDS_MAX_BATCH, n_samples)
            chunk_deals = [
                build_original_endplay_deal(
                    state, batch.samples[i], other_contract, _fixed_orig_pbn=fixed_orig_pbn
                )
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


def _batch_solve_endplay_deals(
    deals: list[EndplayDeal],
    mode: SolveMode,
    cancel_event: threading.Event | None = None,
) -> list[list[tuple[Card, int]]]:
    """Batch-solve an arbitrary-length list of EndplayDeals in chunks of DDS_MAX_BATCH."""
    results: list[list[tuple[Card, int]]] = []
    n = len(deals)
    for start in range(0, n, DDS_MAX_BATCH):
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("InfoSet DDS solving cancelled by user")
        end = min(start + DDS_MAX_BATCH, n)
        solved_list = solve_all_boards(deals[start:end], mode=mode)
        for sb in solved_list:
            results.append([(Card.from_endplay(c), sc) for c, sc in sb])
    return results


class OneStepInfoSetSolver(SingleDummySolver):
    """Linear-time one-step Information-Set lookahead solver mitigating Strategy Fusion.

    For each of the top-K non-equivalent candidate moves (screened by PIMC):
    1. Plays candidate ``a`` across all ``N`` samples.
    2. Advances any intermediate defender plays (0..2 plies) using batch DDS
       ``SolveMode.OptimalOne`` so each sample advances linearly without branching.
    3. At the next declarer/dummy decision node, partitions all active samples
       into disjoint public information-set buckets based on the observed public
       play sequence (plus acting seat and trick count).
    4. Within each bucket ``B_j``, forces declarer to commit to ONE single action
       ``b*(B_j)`` maximizing bucket-weighted Expected IMP (or Expected Tricks if
       no benchmark is provided), eliminating Strategy Fusion at that next decision.
    """

    def __init__(
        self,
        top_k: int = 4,
        pimc_adapter: PIMCDDSAdapter | None = None,
    ) -> None:
        self.top_k = max(1, int(top_k))
        self.pimc_adapter = pimc_adapter if pimc_adapter is not None else PIMCDDSAdapter()

    @property
    def method_label(self) -> str:
        return f"一步信息集前瞻 (One-Step InfoSet Top-{self.top_k}, 缓解 Strategy Fusion)"

    @property
    def cache_id(self) -> str:
        return f"OneStepInfoSetSolver(top_k={self.top_k})"

    def solve_state_tricks(
        self,
        state: PublicGameState,
        batch: SampleBatch,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> np.ndarray:
        return self.pimc_adapter.solve_state_tricks(
            state,
            batch,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )

    def _objective_value(
        self,
        tricks_vec: np.ndarray,
        weights_vec: np.ndarray,
        contract: Contract,
        benchmark_slice: np.ndarray | int | None,
    ) -> float:
        w_sum = float(np.sum(weights_vec))
        if w_sum <= 0:
            return -1e9
        if benchmark_slice is not None:
            ns_scores = calculate_ns_scores_vectorized(contract, tricks_vec)
            imps = declarer_imps_from_ns_scores_vectorized(
                ns_scores, benchmark_slice, contract.declarer
            )
            return float(np.sum(weights_vec * imps) / w_sum)
        return float(np.sum(weights_vec * tricks_vec) / w_sum)

    def solve_candidates(
        self,
        state: PublicGameState,
        batch: SampleBatch,
        benchmark_ns_scores: np.ndarray | int | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> tuple[list[Card], np.ndarray]:
        if state.is_finished:
            raise ValueError("Cannot solve candidates on a finished hand")
        legal, pimc_matrix = self.pimc_adapter.solve_candidates(
            state,
            batch,
            benchmark_ns_scores=benchmark_ns_scores,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )

        # If trivial (last trick or single equivalent move), no Strategy Fusion to refine
        if state.remaining_tricks_total <= 1 or _all_legal_moves_strictly_equivalent(state, legal):
            return legal, pimc_matrix

        n_samples = batch.n_accepted
        weights = batch.weights
        contract = state.contract
        trump = contract.denom.trump_suit

        # Group PIMC-equivalent moves and rank by PIMC objective
        sig_to_indices: dict[tuple[int, bytes], list[int]] = {}
        for idx, card in enumerate(legal):
            sig = (card.suit.value, pimc_matrix[idx].tobytes())
            sig_to_indices.setdefault(sig, []).append(idx)

        groups = list(sig_to_indices.values())
        group_scores: list[tuple[float, list[int]]] = []
        for idxs in groups:
            score = self._objective_value(
                pimc_matrix[idxs[0]], weights, contract, benchmark_ns_scores
            )
            group_scores.append((score, idxs))
        group_scores.sort(key=lambda x: -x[0])

        refine_groups = [idxs for _sc, idxs in group_scores[: self.top_k]]
        out_matrix = pimc_matrix.copy()

        fixed_pbn, def_cur_extra, cur_cards = _prepare_fixed_deal_parts(state)
        cur_ep_cards = [c.to_endplay() for c in cur_cards]

        for g_idx, idxs in enumerate(refine_groups):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("OneStepInfoSetSolver cancelled by user")

            rep_card = legal[idxs[0]]
            rep_ep = rep_card.to_endplay()

            # Build per-sample Deal after playing candidate `rep_card`
            deals: list[EndplayDeal] = []
            dec_tricks_arr = np.full(n_samples, state.declarer_tricks, dtype=np.int8)
            rem_tricks_arr = np.full(n_samples, state.remaining_tricks_total, dtype=np.int8)
            obs_seqs: list[list[tuple[int, str]]] = [[] for _ in range(n_samples)]
            trick_plays_per_sample: list[list[tuple[Seat, Card]]] = [
                list(state.current_trick.plays) for _ in range(n_samples)
            ]
            trick_leaders: list[Seat] = [state.current_trick_leader] * n_samples
            cur_seats: list[Seat | None] = [state.current_seat] * n_samples

            def _apply_card_to_sample(s_i: int, card_played: Card) -> None:
                seat_now = cur_seats[s_i]
                assert seat_now is not None
                trick_plays_per_sample[s_i].append((seat_now, card_played))
                if len(trick_plays_per_sample[s_i]) == 4:
                    tr = Trick(
                        leader=trick_leaders[s_i],
                        plays=tuple(trick_plays_per_sample[s_i]),
                        trump=trump,
                    )
                    win = tr.winner
                    assert win is not None
                    if contract.is_declarer_side(win):
                        dec_tricks_arr[s_i] += 1
                    rem_tricks_arr[s_i] -= 1
                    trick_plays_per_sample[s_i] = []
                    trick_leaders[s_i] = win
                    cur_seats[s_i] = None if rem_tricks_arr[s_i] == 0 else win
                else:
                    cur_seats[s_i] = trick_leaders[s_i].next(len(trick_plays_per_sample[s_i]))

            for s_i in range(n_samples):
                d = build_endplay_deal_for_state(
                    state,
                    batch.samples[s_i],
                    _fixed_pbn=fixed_pbn,
                    _def_cur_extra=def_cur_extra,
                    _cur_ep_cards=cur_ep_cards,
                )
                d.play(rep_ep)
                deals.append(d)
                _apply_card_to_sample(s_i, rep_card)

            # Advance up to 2 intermediate defender plies until next declarer/dummy turn or finish
            for _ply in range(2):
                def_indices = [
                    s_i
                    for s_i in range(n_samples)
                    if cur_seats[s_i] is not None
                    and not contract.is_declarer_side(cur_seats[s_i])  # type: ignore[arg-type]
                ]
                if not def_indices:
                    break
                def_deals = [deals[s_i] for s_i in def_indices]
                solved_def = _batch_solve_endplay_deals(
                    def_deals, mode=SolveMode.OptimalOne, cancel_event=cancel_event
                )
                for s_i, pairs in zip(def_indices, solved_def):
                    if not pairs:
                        continue
                    def_card, _sc = pairs[0]
                    seat_now = cur_seats[s_i]
                    assert seat_now is not None
                    deals[s_i].play(def_card.to_endplay())
                    obs_seqs[s_i].append((seat_now.value, def_card.code))
                    _apply_card_to_sample(s_i, def_card)

            # Collect all samples now at a declarer/dummy decision node
            refined_tricks = dec_tricks_arr.copy()
            dec_indices = [
                s_i
                for s_i in range(n_samples)
                if cur_seats[s_i] is not None
                and contract.is_declarer_side(cur_seats[s_i])  # type: ignore[arg-type]
            ]

            if dec_indices:
                dec_deals = [deals[s_i] for s_i in dec_indices]
                solved_next = _batch_solve_endplay_deals(
                    dec_deals, mode=SolveMode.Default, cancel_event=cancel_event
                )
                sample_next_map: dict[int, dict[Card, int]] = {}
                buckets: dict[tuple, list[int]] = defaultdict(list)

                for s_i, pairs in zip(dec_indices, solved_next):
                    base_won = int(dec_tricks_arr[s_i])
                    sample_next_map[s_i] = {c: base_won + sc for c, sc in pairs}
                    # Information set key: public defender plays observed + next seat + declarer tricks
                    info_key = (
                        tuple(obs_seqs[s_i]),
                        cur_seats[s_i].value,  # type: ignore[union-attr]
                        int(dec_tricks_arr[s_i]),
                    )
                    buckets[info_key].append(s_i)

                # In each information-set bucket, force declarer to commit to ONE single move b*(B_j)
                for _key, bucket_samples in buckets.items():
                    common_moves = set(sample_next_map[bucket_samples[0]].keys())
                    for s_i in bucket_samples[1:]:
                        common_moves &= set(sample_next_map[s_i].keys())
                    if not common_moves:
                        # Safety fallback if heterogeneous
                        for s_i in bucket_samples:
                            refined_tricks[s_i] = max(sample_next_map[s_i].values())
                        continue

                    b_idx_arr = np.array(bucket_samples, dtype=np.int64)
                    b_weights = weights[b_idx_arr]
                    if isinstance(benchmark_ns_scores, np.ndarray):
                        b_bm: np.ndarray | int | None = benchmark_ns_scores[b_idx_arr]
                    else:
                        b_bm = benchmark_ns_scores

                    best_obj = -1e18
                    best_vec: np.ndarray | None = None
                    for mv in sorted(common_moves, key=lambda c: (c.suit.value, -c.rank.value)):
                        mv_tricks = np.array(
                            [sample_next_map[s_i][mv] for s_i in bucket_samples],
                            dtype=np.int8,
                        )
                        obj = self._objective_value(mv_tricks, b_weights, contract, b_bm)
                        if obj > best_obj:
                            best_obj = obj
                            best_vec = mv_tricks

                    assert best_vec is not None
                    refined_tricks[b_idx_arr] = best_vec

            # Copy refined trick vector to all equivalent cards in this group
            for m_idx in idxs:
                out_matrix[m_idx, :] = refined_tricks

            if progress_callback is not None:
                frac = 0.50 + 0.48 * ((g_idx + 1) / len(refine_groups))
                progress_callback(
                    frac,
                    f"一步信息集前瞻精算 ({g_idx + 1}/{len(refine_groups)}): {rep_card.pretty}",
                )

        return legal, out_matrix
