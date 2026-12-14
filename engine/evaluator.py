"""Core BridgeFish Expected IMP evaluation engine with caching, cancellation, and sample reuse."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import threading
import time
from typing import Callable, Literal

import numpy as np

from engine.belief import BeliefConstraints
from engine.cards import Card, Contract, Seat
from engine.dds_adapter import PIMCDDSAdapter, SingleDummySolver
from engine.game_state import PublicGameState
from engine.sampler import ConditionalSampler, SampleBatch
from engine.scoring import (
    calculate_ns_score,
    calculate_ns_scores_vectorized,
    declarer_imp_from_ns_scores,
    declarer_imps_from_ns_scores_vectorized,
)
from engine.statistics import (
    EILThresholds,
    PairedComparison,
    ValuationStepDecomposition,
    classify_eil,
    decompose_valuation_step,
    paired_difference_test,
    weighted_discrete_distribution,
    weighted_estimate,
)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Other-table benchmark configuration (Manual Post-Mortem vs Research DDS Contract).

    Future versions can extend ``mode`` with ``'bot_simulation'`` using bidding
    and play robots to simulate the other table.
    """

    mode: Literal["manual", "dds_contract"] = "manual"
    manual_ns_score: int = 0
    other_contract: Contract | None = None

    def __post_init__(self) -> None:
        if self.mode == "dds_contract" and self.other_contract is None:
            raise ValueError("other_contract is required when mode == 'dds_contract'")

    @property
    def label(self) -> str:
        if self.mode == "manual":
            sign = "+" if self.manual_ns_score >= 0 else ""
            return f"赛后手动基准 (另一桌 NS {sign}{self.manual_ns_score}，非比赛时已知信息)"
        assert self.other_contract is not None
        return f"研究模式 (另一桌定约 {self.other_contract.pretty} DDS 双明手基准)"

    def cache_key(self) -> str:
        if self.mode == "manual":
            return f"manual:{self.manual_ns_score}"
        assert self.other_contract is not None
        oc = self.other_contract
        return f"dds:{oc.code}:{oc.declarer.letter}:{oc.vulnerability.value}"


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for a single node evaluation."""

    n_samples: int = 500
    seed: int = 42
    group_equivalents: bool = True
    thresholds: EILThresholds = field(default_factory=EILThresholds)

    def cache_key(self) -> str:
        th = self.thresholds
        return (
            f"N={self.n_samples}|S={self.seed}|G={int(self.group_equivalents)}|"
            f"T={th.excellent_max},{th.good_max},{th.inaccuracy_max},{th.mistake_max},{th.significance_alpha}"
        )


@dataclass(frozen=True)
class CandidateEvaluation:
    """Detailed evaluation metrics for a single legal candidate move (or equivalence group)."""

    card: Card
    equivalent_cards: tuple[Card, ...]
    expected_imp: float
    eil: float
    make_prob: float
    expected_tricks: float
    se_imp: float
    ci_95: tuple[float, float]
    paired: PairedComparison
    classification: str
    tricks_distribution: dict[int, float]
    score_distribution: dict[int, float]
    imp_distribution: dict[int, float]

    @property
    def display_card(self) -> str:
        if len(self.equivalent_cards) <= 1:
            return self.card.pretty
        others = "/".join(c.rank.letter for c in self.equivalent_cards[1:])
        return f"{self.card.pretty} ({others})"


@dataclass(frozen=True)
class NodeEvaluation:
    """Complete evaluation of a PublicGameState node."""

    state_key: str
    step: int
    current_seat: Seat | None
    is_declarer_turn: bool
    is_finished: bool
    method_label: str
    value_imp: float
    value_se: float
    value_ci_95: tuple[float, float]
    expected_tricks: float
    make_prob: float
    candidates: tuple[CandidateEvaluation, ...]
    best_card: Card | None
    n_requested: int
    n_accepted: int
    n_effective: float
    acceptance_rate: float
    seed: int
    elapsed_ms: float
    benchmark: BenchmarkConfig
    tricks_distribution: dict[int, float]
    imp_distribution: dict[int, float]
    request_id: int = 0
    config_signature: str = ""

    def find_candidate(self, card: Card) -> CandidateEvaluation | None:
        for cand in self.candidates:
            if card == cand.card or card in cand.equivalent_cards:
                return cand
        return None


def make_global_config_signature(
    state: PublicGameState,
    benchmark: BenchmarkConfig,
    constraints: BeliefConstraints,
    config: EvaluationConfig,
    solver: SingleDummySolver,
) -> str:
    """Build a canonical signature for all non-state evaluation settings."""
    return (
        f"{constraints.cache_key(state.left_defender, state.right_defender)}"
        f"||{benchmark.cache_key()}||{config.cache_key()}||{solver.cache_id}"
    )


class BridgeFishEvaluator:
    """Main Expected IMP evaluation engine with LRU caching, sample reuse & cancellation."""

    def __init__(
        self,
        sampler: ConditionalSampler | None = None,
        solver: SingleDummySolver | None = None,
        cache_capacity: int = 256,
        sample_cache_capacity: int = 64,
    ) -> None:
        self.sampler = sampler if sampler is not None else ConditionalSampler()
        self.solver = solver if solver is not None else PIMCDDSAdapter()
        # Independent DDS adapter strictly for Research Mode other-table contract scoring
        self._other_table_adapter = PIMCDDSAdapter()
        self._cache_capacity = cache_capacity
        self._sample_cache_capacity = sample_cache_capacity
        self._cache: OrderedDict[str, NodeEvaluation] = OrderedDict()
        self._sample_cache: OrderedDict[str, tuple[SampleBatch, np.ndarray | int]] = OrderedDict()
        self._lock = threading.Lock()

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._sample_cache.clear()

    def _compute_benchmark_ns_scores(
        self,
        state: PublicGameState,
        batch: SampleBatch | None,
        benchmark: BenchmarkConfig,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray | int:
        if benchmark.mode == "manual":
            return benchmark.manual_ns_score
        assert benchmark.other_contract is not None
        assert batch is not None
        other_tricks = self._other_table_adapter.solve_other_table_contract(
            state, batch, benchmark.other_contract, cancel_event=cancel_event
        )
        return calculate_ns_scores_vectorized(benchmark.other_contract, other_tricks)

    def _sample_cache_key(
        self,
        state: PublicGameState,
        belief: BeliefConstraints,
        benchmark: BenchmarkConfig,
        n_samples: int,
        seed: int,
    ) -> str:
        lho = state.left_defender
        rho = state.right_defender
        unk = ",".join(sorted(c.code for c in state.unknown_cards))
        lp = ",".join(c.code for c in state.played_by(lho))
        rp = ",".join(c.code for c in state.played_by(rho))
        lv = ",".join(sorted(s.letter for s in state.inferred_voids[lho]))
        rv = ",".join(sorted(s.letter for s in state.inferred_voids[rho]))
        # Include full play history ONLY if weighter depends on play history (non-uniform)
        hist_tag = (
            ""
            if belief.weighter.cache_id == "UniformWeighter()"
            else "|H:" + ",".join(f"{s.letter}:{c.code}" for s, c in state.play_history)
        )
        return (
            f"U:{unk}|LP:{lp}|RP:{rp}|LV:{lv}|RV:{rv}{hist_tag}|"
            f"B:{belief.cache_key(lho, rho)}|BM:{benchmark.cache_key()}|"
            f"N:{n_samples}|S:{seed}"
        )

    def _get_or_sample_batch(
        self,
        state: PublicGameState,
        belief: BeliefConstraints,
        benchmark: BenchmarkConfig,
        n_samples: int,
        seed: int,
        use_cache: bool,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> tuple[SampleBatch, np.ndarray | int]:
        s_key = self._sample_cache_key(state, belief, benchmark, n_samples, seed)
        if use_cache:
            with self._lock:
                hit = self._sample_cache.get(s_key)
                if hit is not None:
                    self._sample_cache.move_to_end(s_key)
                    return hit

        batch = self.sampler.sample(
            state=state,
            constraints=belief,
            n_samples=n_samples,
            seed=seed,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
        bm_ns_scores = self._compute_benchmark_ns_scores(
            state, batch, benchmark, cancel_event=cancel_event
        )
        if use_cache:
            with self._lock:
                self._sample_cache[s_key] = (batch, bm_ns_scores)
                self._sample_cache.move_to_end(s_key)
                while len(self._sample_cache) > self._sample_cache_capacity:
                    self._sample_cache.popitem(last=False)
        return batch, bm_ns_scores

    def evaluate_node(
        self,
        state: PublicGameState,
        benchmark: BenchmarkConfig | None = None,
        constraints: BeliefConstraints | None = None,
        config: EvaluationConfig | None = None,
        request_id: int = 0,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
        use_cache: bool = True,
    ) -> NodeEvaluation:
        """Evaluate a PublicGameState node using the configured solver."""
        bm = benchmark if benchmark is not None else BenchmarkConfig()
        belief = constraints if constraints is not None else BeliefConstraints()
        cfg = config if config is not None else EvaluationConfig()

        cfg_sig = make_global_config_signature(state, bm, belief, cfg, self.solver)
        cache_key = f"{state.cache_key()}||{cfg_sig}"

        if use_cache:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self._cache.move_to_end(cache_key)
                    if progress_callback is not None:
                        progress_callback(1.0, "已命中缓存")
                    return replace(cached, request_id=request_id)

        t0 = time.perf_counter()

        # Terminal state (all 52 cards played): exact deterministic evaluation
        if state.is_finished:
            ns_score = calculate_ns_score(state.contract, state.declarer_tricks)
            if bm.mode == "manual":
                imp = float(
                    declarer_imp_from_ns_scores(
                        ns_score, bm.manual_ns_score, state.contract.declarer
                    )
                )
                se = 0.0
                ci = (imp, imp)
                imp_dist = {int(imp): 1.0}
                n_acc = 1
                n_eff = 1.0
                acc_rate = 1.0
            else:
                batch = self.sampler.sample(
                    state, belief, n_samples=1, seed=cfg.seed, cancel_event=cancel_event
                )
                bm_scores = self._compute_benchmark_ns_scores(
                    state, batch, bm, cancel_event=cancel_event
                )
                imps = declarer_imps_from_ns_scores_vectorized(
                    np.array([ns_score], dtype=np.int64),
                    bm_scores,
                    state.contract.declarer,
                )
                imp = float(imps[0])
                se = 0.0
                ci = (imp, imp)
                imp_dist = {int(imps[0]): 1.0}
                n_acc = 1
                n_eff = 1.0
                acc_rate = 1.0

            make_p = 1.0 if state.declarer_tricks >= state.contract.target_tricks else 0.0
            node_eval = NodeEvaluation(
                state_key=state.cache_key(),
                step=state.step,
                current_seat=None,
                is_declarer_turn=False,
                is_finished=True,
                method_label="终局精确计分 (Exact Terminal Score)",
                value_imp=imp,
                value_se=se,
                value_ci_95=ci,
                expected_tricks=float(state.declarer_tricks),
                make_prob=make_p,
                candidates=(),
                best_card=None,
                n_requested=cfg.n_samples,
                n_accepted=n_acc,
                n_effective=n_eff,
                acceptance_rate=acc_rate,
                seed=cfg.seed,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                benchmark=bm,
                tricks_distribution={state.declarer_tricks: 1.0},
                imp_distribution=imp_dist,
                request_id=request_id,
                config_signature=cfg_sig,
            )
            self._store_cache(cache_key, node_eval)
            return node_eval

        # Sample conditional defender hands ONCE (or reuse across declarer/dummy plays)
        batch, bm_ns_scores = self._get_or_sample_batch(
            state=state,
            belief=belief,
            benchmark=bm,
            n_samples=cfg.n_samples,
            seed=cfg.seed,
            use_cache=use_cache,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
        weights = batch.weights
        target_tricks = state.contract.target_tricks

        # Defender turn: compute node value without grading defender candidates
        if not state.is_declarer_turn:
            tricks_arr = self.solver.solve_state_tricks(
                state,
                batch,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
            )
            ns_scores = calculate_ns_scores_vectorized(state.contract, tricks_arr)
            imps = declarer_imps_from_ns_scores_vectorized(
                ns_scores, bm_ns_scores, state.contract.declarer
            )
            est = weighted_estimate(imps, weights)
            tr_est = weighted_estimate(tricks_arr, weights)
            mk_est = weighted_estimate((tricks_arr >= target_tricks).astype(np.float64), weights)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            node_eval = NodeEvaluation(
                state_key=state.cache_key(),
                step=state.step,
                current_seat=state.current_seat,
                is_declarer_turn=False,
                is_finished=False,
                method_label=self.solver.method_label,
                value_imp=est.mean,
                value_se=est.se,
                value_ci_95=(est.ci_low, est.ci_high),
                expected_tricks=tr_est.mean,
                make_prob=mk_est.mean,
                candidates=(),
                best_card=None,
                n_requested=cfg.n_samples,
                n_accepted=batch.n_accepted,
                n_effective=batch.effective_sample_size,
                acceptance_rate=batch.acceptance_rate,
                seed=cfg.seed,
                elapsed_ms=elapsed_ms,
                benchmark=bm,
                tricks_distribution=weighted_discrete_distribution(tricks_arr, weights),
                imp_distribution=weighted_discrete_distribution(imps, weights),
                request_id=request_id,
                config_signature=cfg_sig,
            )
            self._store_cache(cache_key, node_eval)
            if progress_callback is not None:
                progress_callback(1.0, "估值完成")
            return node_eval

        # Declarer / Dummy turn: evaluate ALL legal candidate moves on the same sample batch
        legal_moves, tricks_matrix = self.solver.solve_candidates(
            state=state,
            batch=batch,
            benchmark_ns_scores=bm_ns_scores,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )

        # Group strictly equivalent moves (identical suit + identical trick vector across ALL samples)
        groups: list[tuple[int, list[Card]]] = []
        if cfg.group_equivalents:
            seen_sigs: dict[tuple[int, bytes], int] = {}
            for idx, card in enumerate(legal_moves):
                sig = (card.suit.value, tricks_matrix[idx].tobytes())
                g_pos = seen_sigs.get(sig)
                if g_pos is None:
                    seen_sigs[sig] = len(groups)
                    groups.append((idx, [card]))
                else:
                    groups[g_pos][1].append(card)
        else:
            groups = [(idx, [card]) for idx, card in enumerate(legal_moves)]

        # Compute per-group NS scores and IMP vectors (IMP BEFORE expectation!)
        group_imps: list[np.ndarray] = []
        group_ns_scores: list[np.ndarray] = []
        group_means: list[float] = []

        for rep_idx, _cards in groups:
            t_vec = tricks_matrix[rep_idx]
            ns_vec = calculate_ns_scores_vectorized(state.contract, t_vec)
            imp_vec = declarer_imps_from_ns_scores_vectorized(
                ns_vec, bm_ns_scores, state.contract.declarer
            )
            est = weighted_estimate(imp_vec, weights)
            group_imps.append(imp_vec)
            group_ns_scores.append(ns_vec)
            group_means.append(est.mean)

        best_group_idx = int(np.argmax(group_means))
        best_imp_vec = group_imps[best_group_idx]
        best_val_est = weighted_estimate(best_imp_vec, weights)
        best_tricks_vec = tricks_matrix[groups[best_group_idx][0]]
        best_tr_est = weighted_estimate(best_tricks_vec, weights)
        best_mk_est = weighted_estimate(
            (best_tricks_vec >= target_tricks).astype(np.float64), weights
        )

        candidates_raw: list[CandidateEvaluation] = []
        for g_i, (rep_idx, eq_cards) in enumerate(groups):
            t_vec = tricks_matrix[rep_idx]
            ns_vec = group_ns_scores[g_i]
            imp_vec = group_imps[g_i]
            imp_est = weighted_estimate(imp_vec, weights)
            tr_est = weighted_estimate(t_vec, weights)
            mk_est = weighted_estimate(
                (t_vec >= target_tricks).astype(np.float64), weights
            )
            paired = paired_difference_test(
                best_imp_vec,
                imp_vec,
                weights,
                alpha=cfg.thresholds.significance_alpha,
            )
            eil = max(0.0, best_val_est.mean - imp_est.mean)
            is_best = g_i == best_group_idx
            cls_label = classify_eil(
                eil=eil,
                is_best=is_best,
                is_significant=paired.is_significant,
                thresholds=cfg.thresholds,
            )
            eq_sorted = tuple(sorted(eq_cards, key=lambda c: -c.rank.value))
            candidates_raw.append(
                CandidateEvaluation(
                    card=eq_sorted[0],
                    equivalent_cards=eq_sorted,
                    expected_imp=imp_est.mean,
                    eil=eil,
                    make_prob=mk_est.mean,
                    expected_tricks=tr_est.mean,
                    se_imp=imp_est.se,
                    ci_95=(imp_est.ci_low, imp_est.ci_high),
                    paired=paired,
                    classification=cls_label,
                    tricks_distribution=weighted_discrete_distribution(t_vec, weights),
                    score_distribution=weighted_discrete_distribution(ns_vec, weights),
                    imp_distribution=weighted_discrete_distribution(imp_vec, weights),
                )
            )

        candidates_sorted = tuple(
            sorted(
                candidates_raw,
                key=lambda c: (
                    -c.expected_imp,
                    -c.make_prob,
                    -c.expected_tricks,
                    c.card.suit.value,
                    -c.card.rank.value,
                ),
            )
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        node_eval = NodeEvaluation(
            state_key=state.cache_key(),
            step=state.step,
            current_seat=state.current_seat,
            is_declarer_turn=True,
            is_finished=False,
            method_label=self.solver.method_label,
            value_imp=best_val_est.mean,
            value_se=best_val_est.se,
            value_ci_95=(best_val_est.ci_low, best_val_est.ci_high),
            expected_tricks=best_tr_est.mean,
            make_prob=best_mk_est.mean,
            candidates=candidates_sorted,
            best_card=candidates_sorted[0].card if candidates_sorted else None,
            n_requested=cfg.n_samples,
            n_accepted=batch.n_accepted,
            n_effective=batch.effective_sample_size,
            acceptance_rate=batch.acceptance_rate,
            seed=cfg.seed,
            elapsed_ms=elapsed_ms,
            benchmark=bm,
            tricks_distribution=weighted_discrete_distribution(best_tricks_vec, weights),
            imp_distribution=weighted_discrete_distribution(best_imp_vec, weights),
            request_id=request_id,
            config_signature=cfg_sig,
        )
        self._store_cache(cache_key, node_eval)
        if progress_callback is not None:
            progress_callback(1.0, "估值完成")
        return node_eval

    def evaluate_history(
        self,
        full_state: PublicGameState,
        benchmark: BenchmarkConfig | None = None,
        constraints: BeliefConstraints | None = None,
        config: EvaluationConfig | None = None,
        start_step: int = 1,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> tuple[list[NodeEvaluation], list[ValuationStepDecomposition]]:
        """Evaluate every node from ``start_step`` through ``full_state.step`` and
        compute the Decision Loss / Information Update / Model Revaluation breakdown."""
        total_steps = full_state.step
        start_s = min(max(0, start_step), total_steps)
        steps_range = list(range(start_s, total_steps + 1))
        evals: list[NodeEvaluation] = []

        for idx, s in enumerate(steps_range):
            sub_state = full_state.at_step(s)
            if progress_callback is not None:
                progress_callback(
                    idx / max(1, len(steps_range)),
                    f"分析历史节点 {s}/{total_steps}...",
                )
            ev = self.evaluate_node(
                state=sub_state,
                benchmark=benchmark,
                constraints=constraints,
                config=config,
                cancel_event=cancel_event,
            )
            evals.append(ev)

        decomps: list[ValuationStepDecomposition] = []
        history = full_state.play_history
        for i in range(len(evals) - 1):
            ev_before = evals[i]
            ev_after = evals[i + 1]
            seat_acted, card_played = history[ev_before.step]
            q_chosen: float | None = None
            cls_label = "Defense"
            if ev_before.is_declarer_turn:
                cand = ev_before.find_candidate(card_played)
                if cand is not None:
                    q_chosen = cand.expected_imp
                    cls_label = cand.classification
            decomps.append(
                decompose_valuation_step(
                    from_step=ev_before.step,
                    to_step=ev_after.step,
                    seat_acted=seat_acted.letter,
                    card_played=card_played.pretty,
                    is_declarer_decision=ev_before.is_declarer_turn,
                    v_before=ev_before.value_imp,
                    v_after=ev_after.value_imp,
                    q_chosen=q_chosen,
                    classification=cls_label,
                )
            )

        if progress_callback is not None:
            progress_callback(1.0, "全牌局分析完成")
        return evals, decomps

    def _store_cache(self, key: str, value: NodeEvaluation) -> None:
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_capacity:
                self._cache.popitem(last=False)
