"""Statistical estimation, paired difference testing, EIL grading, and valuation decomposition."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

Z_95 = 1.959963984540054


@dataclass(frozen=True)
class EILThresholds:
    """User-configurable Expected IMP Loss (EIL) classification thresholds."""

    excellent_max: float = 0.20
    good_max: float = 0.50
    inaccuracy_max: float = 1.00
    mistake_max: float = 3.00
    significance_alpha: float = 0.05


@dataclass(frozen=True)
class WeightedEstimate:
    """Weighted mean, standard error, and 95% confidence interval."""

    mean: float
    se: float
    ci_low: float
    ci_high: float
    ess: float


@dataclass(frozen=True)
class PairedComparison:
    """Paired statistical comparison of a candidate action against the best action."""

    diff_mean: float  # E[IMP(best) - IMP(candidate)] = EIL >= 0
    se: float
    ci_low: float
    ci_high: float
    z_score: float
    p_value: float
    is_significant: bool


@dataclass(frozen=True)
class ValuationStepDecomposition:
    """Decomposes V(I_{t+1}) - V(I_t) into decision loss, info update, and revaluation."""

    from_step: int
    to_step: int
    seat_acted: str
    card_played: str
    is_declarer_decision: bool
    v_before: float
    v_after: float
    total_delta: float
    decision_loss: float  # <= 0 (0 for defender plays)
    information_update: float  # Change due to newly revealed defender card / void
    model_revaluation: float  # Residual resampling / PIMC model change
    classification: str


def weighted_estimate(values: np.ndarray, weights: np.ndarray) -> WeightedEstimate:
    """Compute weighted mean, effective sample size (Kish ESS), SE, and 95% CI."""
    vals = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n = len(vals)
    if n == 0:
        return WeightedEstimate(0.0, 0.0, 0.0, 0.0, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return WeightedEstimate(0.0, 0.0, 0.0, 0.0, 0.0)

    w_norm = w / w_sum
    mean = float(np.sum(w_norm * vals))
    w_sq_sum = float(np.sum(w_norm ** 2))
    ess = 1.0 / w_sq_sum if w_sq_sum > 0 else 0.0

    if n == 1 or ess <= 1.0:
        return WeightedEstimate(mean, 0.0, mean, mean, ess)

    # Unbiased-adjusted weighted variance using Kish effective sample size
    var_pop = float(np.sum(w_norm * ((vals - mean) ** 2)))
    var_unbiased = var_pop * (ess / (ess - 1.0))
    se = math.sqrt(max(0.0, var_unbiased) / ess)
    return WeightedEstimate(
        mean=mean,
        se=se,
        ci_low=mean - Z_95 * se,
        ci_high=mean + Z_95 * se,
        ess=ess,
    )


def paired_difference_test(
    best_imps: np.ndarray,
    candidate_imps: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.05,
) -> PairedComparison:
    """Paired statistical comparison on the exact same Monte Carlo samples."""
    diffs = np.asarray(best_imps, dtype=np.float64) - np.asarray(
        candidate_imps, dtype=np.float64
    )
    est = weighted_estimate(diffs, weights)

    if est.se == 0.0:
        if abs(est.mean) < 1e-12:
            return PairedComparison(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, False)
        z = math.inf if est.mean > 0 else -math.inf
        return PairedComparison(est.mean, 0.0, est.mean, est.mean, z, 0.0, est.mean > 0)

    z = est.mean / est.se
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    is_sig = (est.mean > 1e-9) and (p_val < alpha) and (est.ci_low > 0.0)
    return PairedComparison(
        diff_mean=est.mean,
        se=est.se,
        ci_low=est.ci_low,
        ci_high=est.ci_high,
        z_score=z,
        p_value=p_val,
        is_significant=is_sig,
    )


def classify_eil(
    eil: float,
    is_best: bool,
    is_significant: bool,
    thresholds: EILThresholds | None = None,
) -> str:
    """Classify a declarer candidate move by EIL and statistical significance."""
    th = thresholds if thresholds is not None else EILThresholds()
    if is_best or eil <= 1e-9:
        return "Best"
    if not is_significant:
        return "Equivalent"
    if eil <= th.excellent_max:
        return "Excellent"
    if eil <= th.good_max:
        return "Good"
    if eil <= th.inaccuracy_max:
        return "Inaccuracy"
    if eil <= th.mistake_max:
        return "Mistake"
    return "Blunder"


CLASSIFICATION_ZH: dict[str, str] = {
    "Best": "最佳 (Best)",
    "Equivalent": "近似等价 (差异不显著)",
    "Excellent": "极佳 (Excellent)",
    "Good": "良好 (Good)",
    "Inaccuracy": "不精确 (Inaccuracy)",
    "Mistake": "失误 (Mistake)",
    "Blunder": "漏着 (Blunder)",
    "Defense": "防守出牌 (不评分)",
}


def weighted_discrete_distribution(
    values: np.ndarray, weights: np.ndarray
) -> dict[int, float]:
    """Compute weighted probability distribution over discrete integer outcomes."""
    vals = np.asarray(values, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0 or len(vals) == 0:
        return {}
    uniq = np.unique(vals)
    dist: dict[int, float] = {}
    for u in uniq:
        dist[int(u)] = float(np.sum(w[vals == u]) / w_sum)
    return dist


def decompose_valuation_step(
    from_step: int,
    to_step: int,
    seat_acted: str,
    card_played: str,
    is_declarer_decision: bool,
    v_before: float,
    v_after: float,
    q_chosen: float | None,
    classification: str,
) -> ValuationStepDecomposition:
    """Decompose total valuation change into Decision Loss, Info Update, and Model Revaluation.

    - For a declarer-controlled play at ``from_step``:
        ``decision_loss = -(v_before - q_chosen) = q_chosen - v_before <= 0``
        ``model_revaluation = v_after - q_chosen`` (no defender card revealed in this ply)
        ``information_update = 0.0``
    - For a defender play at ``from_step``:
        ``decision_loss = 0.0`` (V0.1 does not grade defenders)
        ``information_update = v_after - v_before`` (new public card / void revealed)
        ``model_revaluation = 0.0``
    """
    total_delta = v_after - v_before
    if is_declarer_decision and q_chosen is not None:
        decision_loss = min(0.0, q_chosen - v_before)
        model_revaluation = v_after - q_chosen
        information_update = 0.0
    else:
        decision_loss = 0.0
        information_update = total_delta
        model_revaluation = 0.0
        classification = "Defense"

    return ValuationStepDecomposition(
        from_step=from_step,
        to_step=to_step,
        seat_acted=seat_acted,
        card_played=card_played,
        is_declarer_decision=is_declarer_decision,
        v_before=v_before,
        v_after=v_after,
        total_delta=total_delta,
        decision_loss=decision_loss,
        information_update=information_update,
        model_revaluation=model_revaluation,
        classification=classification,
    )
