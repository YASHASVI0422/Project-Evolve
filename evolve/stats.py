"""Descriptive and paired statistics for experiment reports.

* ``summarize``: mean, sample standard deviation, median, min, max and a
  95 % bootstrap percentile confidence interval for the mean.
* ``paired_comparison``: for two policies evaluated on the *same*
  scenarios, the mean paired difference, its 95 % paired-bootstrap CI,
  the paired Cohen's d (mean difference / SD of differences), win/tie/loss
  counts and an exact two-sided sign-test p-value.

Assumptions and limitations
---------------------------
Bootstrap intervals assume the observed scenarios are an i.i.d. sample
from the scenario distribution; with few scenarios (< 10) intervals are
wide and should be read as rough.  The sign test needs no distributional
assumption but ignores effect magnitude.  All resampling is seeded.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class Summary:
    n: int
    mean: float
    std: float
    median: float
    min: float
    max: float
    ci95_low: float
    ci95_high: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0, statistic=np.mean) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    stats = statistic(arr[idx], axis=1)
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def summarize(values: Sequence[float], seed: int = 0, n_boot: int = 2000) -> Summary:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        nan = float("nan")
        return Summary(0, nan, nan, nan, nan, nan, nan, nan)
    lo, hi = bootstrap_ci(arr, n_boot=n_boot, seed=seed)
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return Summary(int(arr.size), float(arr.mean()), std, float(np.median(arr)), float(arr.min()),
                   float(arr.max()), lo, hi)


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test (ties excluded)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


@dataclass
class PairedComparison:
    name_a: str
    name_b: str
    n: int
    mean_a: float
    mean_b: float
    mean_diff: float  # a - b
    ci95_low: float
    ci95_high: float
    cohen_d: float
    wins: int  # a > b
    ties: int
    losses: int
    sign_test_p: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @property
    def significant(self) -> bool:
        """True if the 95 % CI of the difference excludes zero."""
        return self.ci95_low > 0 or self.ci95_high < 0


def paired_comparison(a: Sequence[float], b: Sequence[float], name_a: str = "a", name_b: str = "b",
                      n_boot: int = 2000, seed: int = 0, tie_eps: float = 1e-9) -> PairedComparison:
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if xa.shape != xb.shape:
        raise ValueError("paired samples must have the same length")
    diff = xa - xb
    n = int(diff.size)
    lo, hi = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    d = float(diff.mean() / sd) if sd > 0 else (0.0 if n == 0 or abs(diff.mean()) < tie_eps else float("inf"))
    wins = int((diff > tie_eps).sum())
    losses = int((diff < -tie_eps).sum())
    ties = n - wins - losses
    return PairedComparison(name_a, name_b, n, float(xa.mean()) if n else float("nan"),
                            float(xb.mean()) if n else float("nan"), float(diff.mean()) if n else float("nan"),
                            lo, hi, d, wins, ties, losses, sign_test_p(wins, losses))


def per_scenario_means(rows: Sequence[Dict[str, object]], value_key: str, group_key: str = "scenario_id") -> Dict[str, float]:
    """Average ``value_key`` over rows sharing the same ``group_key``
    (e.g. mean fitness per scenario across GA seeds)."""
    acc: Dict[str, List[float]] = {}
    for r in rows:
        acc.setdefault(str(r[group_key]), []).append(float(r[value_key]))  # type: ignore[arg-type]
    return {k: float(np.mean(v)) for k, v in acc.items()}
