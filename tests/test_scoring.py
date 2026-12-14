"""Unit tests for duplicate bridge scoring, vulnerability/doubled rules, and WBF IMP scale."""

from __future__ import annotations

import numpy as np
import pytest

from engine.cards import Contract, Denom, DoubledState, Seat, Vulnerability
from engine.scoring import (
    calculate_contract_score,
    calculate_ns_score,
    declarer_imp_from_ns_scores,
    score_diff_to_imp,
    score_diffs_to_imps,
)


def test_contract_scoring_matches_endplay_exhaustively():
    """Cross-verify our duplicate scoring against endplay.types.Contract.score
    across levels, denominations, doubled states, vulnerabilities, and trick counts."""
    for level in (1, 2, 3, 4, 5, 6, 7):
        for denom in (Denom.CLUBS, Denom.DIAMONDS, Denom.HEARTS, Denom.SPADES, Denom.NT):
            for doubled in (DoubledState.UNDOUBLED, DoubledState.DOUBLED, DoubledState.REDOUBLED):
                for vul in (Vulnerability.NONE, Vulnerability.BOTH):
                    c = Contract(
                        level=level,
                        denom=denom,
                        declarer=Seat.SOUTH,
                        doubled=doubled,
                        vulnerability=vul,
                    )
                    for tricks in range(0, 14):
                        ours = calculate_contract_score(c, tricks)
                        ep = c.to_endplay(result=tricks - (6 + level)).score(
                            c.declarer_vulnerable
                        )
                        assert ours == ep, (
                            f"Mismatch for {c.code} vul={vul.name} tricks={tricks}: "
                            f"ours={ours} vs endplay={ep}"
                        )


def test_ns_score_perspective_and_ew_declarer_sign():
    c_south = Contract(level=4, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.NS)
    c_east = Contract(level=4, denom=Denom.SPADES, declarer=Seat.EAST, vulnerability=Vulnerability.EW)

    assert calculate_ns_score(c_south, 10) == 620
    assert calculate_ns_score(c_east, 10) == -620

    # If East makes 4S (-620 NS) and other table East went down 1 (+100 NS),
    # East gained +720 -> +12 IMP from East's perspective!
    imp_east = declarer_imp_from_ns_scores(
        table_ns_score=-620, benchmark_ns_score=100, declarer=Seat.EAST
    )
    assert imp_east == 12

    # Symmetric check for South declarer
    imp_south = declarer_imp_from_ns_scores(
        table_ns_score=620, benchmark_ns_score=-100, declarer=Seat.SOUTH
    )
    assert imp_south == 12


def test_wbf_imp_table_boundaries():
    cases = [
        (0, 0),
        (10, 0),
        (20, 1),
        (40, 1),
        (50, 2),
        (80, 2),
        (90, 3),
        (120, 3),
        (130, 4),
        (420, 9),
        (430, 10),
        (490, 10),
        (500, 11),
        (600, 12),
        (750, 13),
        (900, 14),
        (1100, 15),
        (1300, 16),
        (1500, 17),
        (1750, 18),
        (2000, 19),
        (2250, 20),
        (2500, 21),
        (3000, 22),
        (3500, 23),
        (3990, 23),
        (4000, 24),
        (5500, 24),
    ]
    for diff, expected_imp in cases:
        assert score_diff_to_imp(diff) == expected_imp
        assert score_diff_to_imp(-diff) == -expected_imp

    # Vectorized matches scalar
    diffs = np.array([d for d, _ in cases] + [-d for d, _ in cases])
    expected = np.array([imp for _, imp in cases] + [-imp for _, imp in cases])
    np.testing.assert_array_equal(score_diffs_to_imps(diffs), expected)


def test_imp_before_expectation_not_expectation_before_imp():
    """Verify non-linearity: E[IMP(S - B)] != IMP(E[S - B])."""
    # Example: 50% +1760 (+18 IMP), 50% -1000 (-14 IMP)
    # True E[IMP] = 0.5*18 + 0.5*(-14) = +2.0 IMP
    # Wrong IMP(E[diff]) = IMP(+380) = +9 IMP!
    diffs = np.array([1760, -1000])
    e_imp = float(np.mean(score_diffs_to_imps(diffs)))
    imp_of_e = float(score_diff_to_imp(int(np.mean(diffs))))
    assert e_imp == pytest.approx(2.0)
    assert imp_of_e == pytest.approx(9.0)
    assert e_imp != imp_of_e
