"""Duplicate bridge contract scoring and standard WBF IMP conversion."""

from __future__ import annotations

import numpy as np

from engine.cards import Contract, Denom, DoubledState, Seat, Side

# Official WBF IMP scale: threshold[i] is the minimum |score_diff| for i IMPs.
# 0-10 -> 0, 20-40 -> 1, 50-80 -> 2, ..., 4000+ -> 24.
IMP_THRESHOLDS: tuple[int, ...] = (
    0,
    20,
    50,
    90,
    130,
    170,
    220,
    270,
    320,
    370,
    430,
    500,
    600,
    750,
    900,
    1100,
    1300,
    1500,
    1750,
    2000,
    2250,
    2500,
    3000,
    3500,
    4000,
)
_IMP_THRESHOLDS_ARR = np.array(IMP_THRESHOLDS[1:], dtype=np.int64)


def calculate_contract_score(contract: Contract, declarer_tricks: int) -> int:
    """Compute duplicate bridge score from the DECLARER's perspective.

    Matches WBF Laws of Duplicate Bridge and ``endplay.types.Contract.score``.
    """
    if not 0 <= declarer_tricks <= 13:
        raise ValueError(f"declarer_tricks must be 0..13, got {declarer_tricks}")

    vul = contract.declarer_vulnerable
    target = contract.target_tricks
    diff = declarer_tricks - target

    if diff < 0:
        undertricks = -diff
        if contract.doubled == DoubledState.UNDOUBLED:
            return -undertricks * (100 if vul else 50)
        multiplier = 2 if contract.doubled == DoubledState.REDOUBLED else 1
        if vul:
            # Doubled vul: 200 for first, 300 for each subsequent
            penalty = 200 + max(0, undertricks - 1) * 300
        else:
            # Doubled NV: 100 for 1st, 200 for 2nd & 3rd, 300 for 4th+
            if undertricks == 1:
                penalty = 100
            elif undertricks == 2:
                penalty = 300
            elif undertricks == 3:
                penalty = 500
            else:
                penalty = 500 + (undertricks - 3) * 300
        return -penalty * multiplier

    # Contract made
    level = contract.level
    denom = contract.denom
    if denom == Denom.NT:
        base_trick_score = 40 + (level - 1) * 30
    elif denom in (Denom.SPADES, Denom.HEARTS):
        base_trick_score = level * 30
    else:
        base_trick_score = level * 20

    if contract.doubled == DoubledState.DOUBLED:
        trick_score = base_trick_score * 2
        insult_bonus = 50
    elif contract.doubled == DoubledState.REDOUBLED:
        trick_score = base_trick_score * 4
        insult_bonus = 100
    else:
        trick_score = base_trick_score
        insult_bonus = 0

    # Game / partscore bonus
    if trick_score >= 100:
        game_bonus = 500 if vul else 300
    else:
        game_bonus = 50

    # Slam bonus
    if level == 6:
        slam_bonus = 750 if vul else 500
    elif level == 7:
        slam_bonus = 1500 if vul else 1000
    else:
        slam_bonus = 0

    # Overtricks
    overtricks = diff
    if contract.doubled == DoubledState.UNDOUBLED:
        per_over = 30 if denom in (Denom.NT, Denom.SPADES, Denom.HEARTS) else 20
        overtrick_score = overtricks * per_over
    elif contract.doubled == DoubledState.DOUBLED:
        overtrick_score = overtricks * (200 if vul else 100)
    else:
        overtrick_score = overtricks * (400 if vul else 200)

    return trick_score + game_bonus + slam_bonus + insult_bonus + overtrick_score


def calculate_ns_score(contract: Contract, declarer_tricks: int) -> int:
    """Compute duplicate bridge score from the NORTH-SOUTH perspective."""
    dec_score = calculate_contract_score(contract, declarer_tricks)
    return dec_score if contract.is_declarer_ns else -dec_score


def calculate_ns_scores_vectorized(
    contract: Contract, declarer_tricks_arr: np.ndarray
) -> np.ndarray:
    """Vectorized NS-perspective score lookup for an array of declarer tricks (0..13)."""
    lookup = np.array(
        [calculate_ns_score(contract, t) for t in range(14)], dtype=np.int64
    )
    return lookup[declarer_tricks_arr]


def score_diff_to_imp(score_diff: int) -> int:
    """Convert a signed duplicate score difference into signed WBF IMPs."""
    if score_diff == 0:
        return 0
    sign = 1 if score_diff > 0 else -1
    mag = abs(int(score_diff))
    imps = int(np.searchsorted(_IMP_THRESHOLDS_ARR, mag, side="right"))
    return sign * imps


def score_diffs_to_imps(score_diffs: np.ndarray) -> np.ndarray:
    """Vectorized signed WBF IMP conversion.

    CRITICAL: Always convert each sample's score difference to IMP *before*
    averaging, never average score differences first.
    """
    arr = np.asarray(score_diffs, dtype=np.int64)
    signs = np.sign(arr)
    mags = np.abs(arr)
    imps = np.searchsorted(_IMP_THRESHOLDS_ARR, mags, side="right")
    return signs * imps


def declarer_imp_from_ns_scores(
    table_ns_score: int, benchmark_ns_score: int, declarer: Seat
) -> int:
    """Compute IMPs from DECLARER's perspective given NS-perspective scores.

    If declarer is N/S: IMP(S - B).
    If declarer is E/W: IMP(B - S) = -IMP(S - B), so declarer always maximizes IMP.
    """
    diff = table_ns_score - benchmark_ns_score
    if declarer.side == Side.EW:
        diff = -diff
    return score_diff_to_imp(diff)


def declarer_imps_from_ns_scores_vectorized(
    table_ns_scores: np.ndarray,
    benchmark_ns_scores: np.ndarray | int,
    declarer: Seat,
) -> np.ndarray:
    """Vectorized declarer-perspective IMPs from NS-perspective table & benchmark scores."""
    diffs = np.asarray(table_ns_scores, dtype=np.int64) - np.asarray(
        benchmark_ns_scores, dtype=np.int64
    )
    if declarer.side == Side.EW:
        diffs = -diffs
    return score_diffs_to_imps(diffs)
