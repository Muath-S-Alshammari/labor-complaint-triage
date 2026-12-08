import numpy as np
import pytest

from complaint_triage.selective import (
    accuracy_at_coverage,
    aurc,
    choose_threshold,
    expected_calibration_error,
    risk_coverage,
)

T, F = True, False


def test_choose_threshold_picks_lowest_that_reaches_target():
    conf = [0.9, 0.8, 0.7, 0.6]
    correct = [T, T, F, T]
    # Accepted accuracy for t = 0.6, 0.7, 0.8, 0.9: 3/4, 2/3, 1, 1.
    assert choose_threshold(conf, correct, 0.95) == 0.8
    assert choose_threshold(conf, correct, 0.75) == 0.6


def test_choose_threshold_scans_from_the_bottom_when_accuracy_is_not_monotonic():
    conf = [0.9, 0.8, 0.7, 0.6, 0.5]
    correct = [T, F, T, T, T]
    # Accepted accuracy for t = 0.5 .. 0.9: 4/5, 3/4, 2/3, 1/2, 1.
    assert choose_threshold(conf, correct, 0.8) == 0.5
    assert choose_threshold(conf, correct, 0.95) == 0.9


def test_choose_threshold_accepts_ties_together():
    # At t = 0.8 both tied rows are accepted, so accuracy is 2/3, not 1.
    assert choose_threshold([0.9, 0.8, 0.8], [T, T, F], 0.95) == 0.9


def test_choose_threshold_raises_when_unreachable():
    with pytest.raises(ValueError):
        choose_threshold([0.9, 0.5], [F, T], 0.95)


def test_risk_coverage_groups_ties():
    coverage, risk = risk_coverage([0.5, 0.9, 0.2, 0.9], [T, T, F, F])
    np.testing.assert_allclose(coverage, [0.5, 0.75, 1.0])
    np.testing.assert_allclose(risk, [1 / 2, 1 / 3, 1 / 2])


def test_aurc_without_ties_is_mean_risk_over_k():
    # Risks on the top 1..4 rows: 0, 1/2, 1/3, 1/2.
    assert aurc([0.9, 0.8, 0.7, 0.6], [T, F, T, F]) == pytest.approx(4 / 3 / 4)


def test_aurc_is_lower_when_errors_have_lower_confidence():
    # Risks: 0, 0, 1/3, 1/2.
    assert aurc([0.9, 0.8, 0.7, 0.6], [T, T, F, F]) == pytest.approx(5 / 24)


def test_aurc_with_ties_does_not_depend_on_row_order():
    expected = 0.5 * 1 / 2 + 0.25 * 1 / 3 + 0.25 * 1 / 2
    assert aurc([0.9, 0.9, 0.5, 0.2], [T, F, T, F]) == pytest.approx(expected)
    assert aurc([0.9, 0.9, 0.5, 0.2], [F, T, T, F]) == pytest.approx(expected)


def test_accuracy_at_coverage_takes_most_confident_rows():
    conf = [0.6, 0.9, 0.7, 0.8]
    correct = [F, T, T, F]
    assert accuracy_at_coverage(conf, correct, 1.0) == (4, 0.5)
    assert accuracy_at_coverage(conf, correct, 0.75) == (3, pytest.approx(2 / 3))
    assert accuracy_at_coverage(conf, correct, 0.5) == (2, 0.5)
    assert accuracy_at_coverage(conf, correct, 0.25) == (1, 1.0)


def test_accuracy_at_coverage_rounds_float_products():
    # 0.7 * 10 is 7.000000000000001 in floating point; it must keep 7 rows, not 8.
    k, _ = accuracy_at_coverage(np.linspace(1.0, 0.1, 10), [T] * 10, 0.7)
    assert k == 7


def test_accuracy_at_coverage_tie_at_cut_counts_mean_correctness():
    # One slot left for two tied rows (one right, one wrong): (1 + 0.5) / 2.
    assert accuracy_at_coverage([0.9, 0.5, 0.5, 0.1], [T, T, F, T], 0.5) == (2, 0.75)


def test_accuracy_at_coverage_rejects_empty_selection():
    with pytest.raises(ValueError):
        accuracy_at_coverage([0.9, 0.8], [T, T], 0.1)


def test_ece_weights_bin_gaps_by_bin_size():
    # Bin (14/15, 1]: accuracy 1/2, confidence 0.95. Bin (3/15, 4/15]: accuracy 0, confidence 0.25.
    ece = expected_calibration_error([0.95, 0.95, 0.25, 0.25], [T, F, F, F], n_bins=15)
    assert ece == pytest.approx(0.5 * 0.45 + 0.5 * 0.25)


def test_ece_is_zero_when_calibrated():
    assert expected_calibration_error([0.5, 0.5, 1.0], [T, F, T]) == pytest.approx(0.0)


def test_ece_bin_upper_edge_is_inclusive():
    # 0.5 is the upper edge of bin (0.25, 0.5] with 4 bins, so it shares a bin with 0.3.
    ece = expected_calibration_error([0.3, 0.5], [T, F], n_bins=4)
    assert ece == pytest.approx(abs(0.5 - 0.4))
