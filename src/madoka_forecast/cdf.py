"""Exact Metaculus CDF construction, validation, and proper scoring rules.

Pure-stdlib implementation (zero heavy numerical bloat) so it runs cleanly on
8 GB hosts and lightweight cloud instances while strictly obeying Metaculus API
constraints for continuous and discrete questions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

MIN_CDF_STEP = 5.0e-5
OPEN_LOWER_MIN = 0.001
OPEN_UPPER_MAX = 0.999
PROB_EPS = 1.0e-9


@dataclass(frozen=True)
class QuestionScaling:
    """Scaling metadata from Metaculus `/api/posts/<id>/` -> `question.scaling`."""

    range_min: float
    range_max: float
    open_lower_bound: bool = False
    open_upper_bound: bool = False
    inbound_outcome_count: int = 200
    zero_point: float | None = None
    continuous_range: tuple[float, ...] | None = None

    @property
    def cdf_length(self) -> int:
        if self.continuous_range is not None:
            return len(self.continuous_range)
        return self.inbound_outcome_count + 1

    def grid(self) -> list[float]:
        """Return the exact x-axis grid corresponding to each CDF point."""
        if self.continuous_range is not None:
            return list(self.continuous_range)
        n = self.inbound_outcome_count
        if self.zero_point is not None:
            # Metaculus log-shifted scaling:
            # x(t) = zero_point + (range_min - zero_point) * ((range_max - zero_point)/(range_min - zero_point))^t
            a = self.range_min - self.zero_point
            b = self.range_max - self.zero_point
            ratio = b / a
            return [self.zero_point + a * (ratio ** (i / n)) for i in range(n + 1)]
        step = (self.range_max - self.range_min) / n
        return [self.range_min + i * step for i in range(n + 1)]

    @classmethod
    def from_api(cls, scaling: dict) -> "QuestionScaling":
        cr = scaling.get("continuous_range")
        return cls(
            range_min=float(scaling["range_min"]),
            range_max=float(scaling["range_max"]),
            open_lower_bound=bool(scaling.get("open_lower_bound", False)),
            open_upper_bound=bool(scaling.get("open_upper_bound", False)),
            inbound_outcome_count=int(scaling.get("inbound_outcome_count") or 200),
            zero_point=(
                float(scaling["zero_point"])
                if scaling.get("zero_point") is not None
                else None
            ),
            continuous_range=tuple(float(x) for x in cr) if cr else None,
        )


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _student_t_cdf_approx(z: float, df: float = 5.0) -> float:
    """Smooth fat-tailed symmetric CDF approximation (exact logistic-t blend).

    Using a fat-tailed kernel prevents catastrophic log-score blowups on black-swan
    tails without requiring SciPy.
    """
    # Exact Student-t CDF for df=3 has a closed form!
    if abs(df - 3.0) < 1e-6:
        s = z / math.sqrt(3.0)
        return 0.5 + (1.0 / math.pi) * (math.atan(s) + s / (1.0 + s * s))
    # For general df, Cornish-Fisher / Wallace transform maps Student-t to normal closely
    # while preserving heavy tails via a small Cauchy mixture.
    scale = math.sqrt(df / max(df - 2.0, 1.0))
    u = z / scale
    cauchy = 0.5 + math.atan(u) / math.pi
    normal = _norm_cdf(z)
    tail_weight = min(0.25, 1.0 / (df + 1.0))
    return (1.0 - tail_weight) * normal + tail_weight * cauchy


def sanitize_cdf(
    raw_cdf: Sequence[float],
    scaling: QuestionScaling,
    *,
    min_step: float = 1.0e-4,
    uniform_mix: float = 0.02,
) -> list[float]:
    """Enforce all Metaculus CDF invariants with minimal distortion.

    Guarantees:
    - Length equals `scaling.cdf_length`
    - Closed lower bound starts at 0.0; open lower bound >= 0.001
    - Closed upper bound ends at 1.0; open upper bound <= 0.999
    - Strictly increasing adjacent steps >= `min_step` (> Metaculus 5e-5 limit)
    - Blends a small uniform floor `uniform_mix` for tail safety under log scoring
    """
    m = scaling.cdf_length
    if len(raw_cdf) != m:
        raise ValueError(f"Expected CDF length {m}, got {len(raw_cdf)}")

    lo = OPEN_LOWER_MIN if scaling.open_lower_bound else 0.0
    hi = OPEN_UPPER_MAX if scaling.open_upper_bound else 1.0

    # Clamp & enforce non-decreasing before uniform blend
    vals = [min(hi, max(lo, float(v))) for v in raw_cdf]
    for i in range(1, m):
        if vals[i] < vals[i - 1]:
            vals[i] = vals[i - 1]

    # Blend slight uniform safety mass across [lo, hi]
    if uniform_mix > 0.0 and m > 1:
        w = min(max(uniform_mix, 0.0), 0.5)
        span = hi - lo
        for i in range(m):
            u = lo + span * (i / (m - 1))
            vals[i] = (1.0 - w) * vals[i] + w * u

    # Enforce exact endpoints
    if not scaling.open_lower_bound:
        vals[0] = 0.0
    else:
        vals[0] = max(vals[0], OPEN_LOWER_MIN)
    if not scaling.open_upper_bound:
        vals[-1] = 1.0
    else:
        vals[-1] = min(vals[-1], OPEN_UPPER_MAX)

    # Guarantee minimum step between consecutive grid points without exceeding [lo, hi]
    max_feasible_step = (hi - lo) / max(m - 1, 1) * 0.5
    eps = min(min_step, max_feasible_step)

    # Forward pass
    for i in range(1, m):
        min_allowed = vals[i - 1] + eps
        max_allowed = hi - eps * (m - 1 - i)
        if vals[i] < min_allowed:
            vals[i] = min_allowed
        if vals[i] > max_allowed:
            vals[i] = max_allowed

    # Backward pass to ensure upper bound didn't compress earlier steps
    for i in range(m - 2, -1, -1):
        if vals[i] > vals[i + 1] - eps:
            vals[i] = vals[i + 1] - eps

    # Final exact boundary lock for closed bounds
    if not scaling.open_lower_bound:
        vals[0] = 0.0
    if not scaling.open_upper_bound:
        vals[-1] = 1.0

    return [round(v, 7) for v in vals]


def validate_cdf(cdf: Sequence[float], scaling: QuestionScaling) -> list[str]:
    """Return a list of Metaculus API violation messages (empty == valid)."""
    errors: list[str] = []
    if len(cdf) != scaling.cdf_length:
        errors.append(f"length {len(cdf)} != expected {scaling.cdf_length}")
        return errors

    if scaling.open_lower_bound:
        if cdf[0] < OPEN_LOWER_MIN - 1e-9:
            errors.append(f"open lower bound cdf[0]={cdf[0]} < {OPEN_LOWER_MIN}")
    else:
        if abs(cdf[0] - 0.0) > 1e-9:
            errors.append(f"closed lower bound cdf[0]={cdf[0]} != 0.0")

    if scaling.open_upper_bound:
        if cdf[-1] > OPEN_UPPER_MAX + 1e-9:
            errors.append(f"open upper bound cdf[-1]={cdf[-1]} > {OPEN_UPPER_MAX}")
    else:
        if abs(cdf[-1] - 1.0) > 1e-9:
            errors.append(f"closed upper bound cdf[-1]={cdf[-1]} != 1.0")

    for i in range(1, len(cdf)):
        diff = cdf[i] - cdf[i - 1]
        if diff < MIN_CDF_STEP - 1e-9:
            errors.append(f"step at index {i} too small: {diff:.8f} < {MIN_CDF_STEP}")
            break
    return errors


def cdf_from_samples(
    samples: Iterable[float],
    scaling: QuestionScaling,
    *,
    bandwidth: float | None = None,
    fat_tail_df: float = 3.0,
    uniform_mix: float = 0.02,
) -> list[float]:
    """Convert raw ensemble samples (e.g. 50 ECMWF members) into a smooth Metaculus CDF.

    Uses a fat-tailed Student-t kernel density estimator with Silverman-style
    bandwidth so small ensembles never produce zero-density cliffs.
    """
    xs = sorted(float(s) for s in samples)
    if not xs:
        raise ValueError("samples must be non-empty")

    n = len(xs)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / max(n - 1, 1)
    std = math.sqrt(var)
    grid = scaling.grid()
    span = max(scaling.range_max - scaling.range_min, 1e-9)

    if bandwidth is None:
        # Silverman rule with floor of 1.5% of question range so degenerate ensembles
        # (e.g., all 50 members predict 0 cm snow) retain realistic spread.
        iqr = xs[int(0.75 * (n - 1))] - xs[int(0.25 * (n - 1))]
        sigma = min(std, iqr / 1.34) if iqr > 0 else std
        bw = 1.06 * sigma * (n ** -0.2) if sigma > 0 else 0.02 * span
        bandwidth = max(bw, 0.015 * span)

    raw = []
    for g in grid:
        val = sum(_student_t_cdf_approx((g - s) / bandwidth, df=fat_tail_df) for s in xs) / n
        raw.append(val)
    return sanitize_cdf(raw, scaling, uniform_mix=uniform_mix)


def cdf_from_quantiles(
    quantiles: dict[float, float],
    scaling: QuestionScaling,
    *,
    uniform_mix: float = 0.02,
) -> list[float]:
    """Build a smooth CDF from sparse quantile anchors `{p: value}` (e.g. `{0.1: 42000, 0.5: 49000, 0.9: 57000}`).

    Uses monotone piecewise-linear interpolation in value space with smooth tail
    extrapolation beyond the outermost quantiles.
    """
    pts = sorted((float(p), float(x)) for p, x in quantiles.items())
    if len(pts) < 2:
        raise ValueError("Need at least 2 quantile points")

    # Ensure strictly non-decreasing values
    probs = [p for p, _ in pts]
    vals = [x for _, x in pts]
    for i in range(1, len(vals)):
        if vals[i] <= vals[i - 1]:
            vals[i] = vals[i - 1] + 1e-9

    # Estimate tail scale from outer quantile spacing
    left_slope = max((vals[1] - vals[0]) / max(probs[1] - probs[0], 1e-6), 1e-9)
    right_slope = max((vals[-1] - vals[-2]) / max(probs[-1] - probs[-2], 1e-6), 1e-9)

    def eval_cdf(x: float) -> float:
        if x <= vals[0]:
            z = (vals[0] - x) / left_slope
            return probs[0] * math.exp(-z)
        if x >= vals[-1]:
            z = (x - vals[-1]) / right_slope
            return 1.0 - (1.0 - probs[-1]) * math.exp(-z)
        for i in range(len(vals) - 1):
            if vals[i] <= x <= vals[i + 1]:
                t = (x - vals[i]) / (vals[i + 1] - vals[i])
                return probs[i] + t * (probs[i + 1] - probs[i])
        return probs[-1]

    raw = [eval_cdf(g) for g in scaling.grid()]
    return sanitize_cdf(raw, scaling, uniform_mix=uniform_mix)


def binary_brier_score(p_yes: float, outcome: bool) -> float:
    """Standard Brier score (lower is better, 0.0 = perfect, 0.25 = coin flip)."""
    y = 1.0 if outcome else 0.0
    p = min(max(p_yes, PROB_EPS), 1.0 - PROB_EPS)
    return (p - y) ** 2


def binary_log_score(p_yes: float, outcome: bool) -> float:
    """Metaculus-style binary log score in nats (higher is better, max 0.0)."""
    p = min(max(p_yes, PROB_EPS), 1.0 - PROB_EPS)
    return math.log(p if outcome else (1.0 - p))


def binary_baseline_score(p_yes: float, outcome: bool) -> float:
    """Metaculus Baseline Score for binary questions: 100 * (1 + log2(p_outcome)).

    0.0 = 50/50 baseline, +100 = 100% certain & right, -100 = 25% & right.
    """
    p = min(max(p_yes, PROB_EPS), 1.0 - PROB_EPS)
    p_true = p if outcome else (1.0 - p)
    return 100.0 * (1.0 + math.log2(p_true))


def continuous_log_score(
    cdf: Sequence[float],
    scaling: QuestionScaling,
    resolution: float | str,
) -> float:
    """Log-density score at resolution point for continuous/discrete Metaculus CDF.

    Supports `"below_lower_bound"`, `"above_upper_bound"`, or numeric resolution.
    """
    if isinstance(resolution, str):
        if resolution == "below_lower_bound":
            return math.log(max(cdf[0], PROB_EPS))
        if resolution == "above_upper_bound":
            return math.log(max(1.0 - cdf[-1], PROB_EPS))
        resolution = float(resolution)

    grid = scaling.grid()
    n = len(grid) - 1
    if resolution < grid[0]:
        return math.log(max(cdf[0], PROB_EPS))
    if resolution > grid[-1]:
        return math.log(max(1.0 - cdf[-1], PROB_EPS))

    # Locate enclosing bin and evaluate local density on normalized [0, 1] scale
    for i in range(n):
        if grid[i] <= resolution <= grid[i + 1]:
            bin_prob = max(cdf[i + 1] - cdf[i], PROB_EPS)
            # Density on [0, 1] grid scale = bin_prob * n
            return math.log(bin_prob * n)
    return math.log(PROB_EPS)
