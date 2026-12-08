"""Torch-free helpers for selective prediction.

A prediction is auto-accepted when its confidence is >= a threshold; the rest go to review.
`confidence` is one score per row and `correct` says whether that row's prediction was right.
Rows with equal confidence are always accepted or rejected together.
"""

import numpy as np


def choose_threshold(confidence, correct, target_accuracy: float) -> float:
    """Lowest confidence value t whose accepted rows (confidence >= t) reach target_accuracy."""
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=bool)
    # Accuracy is not monotonic in t, so scan every candidate from the bottom up.
    for t in np.unique(conf):
        if ok[conf >= t].mean() >= target_accuracy:
            return float(t)
    raise ValueError(f"no threshold reaches accuracy {target_accuracy}")


def risk_coverage(confidence, correct) -> tuple[np.ndarray, np.ndarray]:
    """(coverage, risk) at every distinct threshold, from the highest confidence down.

    Risk is the error rate on the accepted rows.
    """
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=bool)
    order = np.argsort(-conf, kind="stable")
    conf, errors = conf[order], ~ok[order]
    ends = np.flatnonzero(np.append(conf[1:] != conf[:-1], True))
    accepted = ends + 1
    return accepted / conf.size, np.cumsum(errors)[ends] / accepted


def aurc(confidence, correct) -> float:
    """Area under the risk-coverage curve (step function, right endpoints).

    Without ties this is the mean over k = 1..n of the risk on the k most confident rows.
    """
    coverage, risk = risk_coverage(confidence, correct)
    return float(np.sum(np.diff(coverage, prepend=0.0) * risk))


def accuracy_at_coverage(confidence, correct, coverage: float) -> tuple[int, float]:
    """(k, accuracy) on the k = round(coverage * n) most confident rows.

    If tied rows straddle the cut, they count at their mean correctness, which is the
    expected accuracy under random tie-breaking.
    """
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=bool)
    k = round(coverage * conf.size)
    if k < 1:
        raise ValueError(f"coverage {coverage} keeps no rows out of {conf.size}")
    cut = np.sort(conf)[::-1][k - 1]
    above = conf > cut
    n_correct = ok[above].sum() + ok[conf == cut].mean() * (k - above.sum())
    return k, float(n_correct / k)


def expected_calibration_error(confidence, correct, n_bins: int = 15) -> float:
    """ECE with n_bins equal-width bins (lo, hi] over [0, 1].

    Sum over bins of |accuracy - mean confidence|, weighted by the bin's share of rows.
    """
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=bool)
    inner_edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    bins = np.digitize(conf, inner_edges, right=True)
    ece = 0.0
    for b in np.unique(bins):
        in_bin = bins == b
        ece += in_bin.mean() * abs(ok[in_bin].mean() - conf[in_bin].mean())
    return float(ece)
