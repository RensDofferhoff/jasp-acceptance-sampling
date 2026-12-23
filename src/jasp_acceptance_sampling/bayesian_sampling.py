"""Bayesian Acceptance Sampling (`BayesianSampling`) matching Classic JASP `bayesianSampling.R`."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import field_validator, model_validator
from scipy import integrate, optimize, special, stats

import jasp

from ._common import (
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_str,
    format_quality,
    make_footnotes,
    unwrap_dict,
)

PriorDistributionType = Literal["impartial", "impartialThreeRegion", "uniform", "custom"]
ImpartialShapeType = Literal["unimodal", "uShaped"]
ThreeRegionConstraintType = Literal["none", "nonUShaped", "bothAtLeastOne"]

_EPS = float(np.finfo(np.float64).eps)
_DBL_MIN = float(np.finfo(np.float64).tiny)
_DBL_MAX = float(np.finfo(np.float64).max)
_LOG_2 = math.log(2.0)


class BayesianSamplingOptions(jasp.OptionsModel):
    # 1. Planning
    planningAcceptableQualityLevel: float = 0.05
    planningRejectableQualityLevel: float = 0.15
    planningPriorDistribution: PriorDistributionType = "impartial"
    planningPriorImpartialShape: ImpartialShapeType = "unimodal"
    planningPriorImpartialCustomLocation: bool = False
    planningPriorImpartialLocation: float = 0.05
    planningPriorThreeRegionShapeConstraint: ThreeRegionConstraintType = "none"
    planningPriorAlpha: float = 1.0
    planningPriorBeta: float = 1.0
    planningMaximumSampleSize: int = 40
    planningMinimumBayesFactor: float = 30.0
    planningPlanTable: bool = False
    planningPriorPlot: bool = False
    planningThreeHypothesisBayesFactorTable: bool = False

    # 2. Inference
    inferencePosterior: bool = False
    inferenceSampleSize: int = 30
    inferenceObservedDefectives: int = 0
    inferenceLotSize: int = 100
    inferenceDecisionTable: bool = False
    inferencePosteriorPlot: bool = False
    inferencePosteriorPredictivePlot: bool = False

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        return unwrap_dict(data)

    @field_validator(
        "planningAcceptableQualityLevel",
        "planningRejectableQualityLevel",
        "planningPriorImpartialLocation",
        "planningPriorAlpha",
        "planningPriorBeta",
        "planningMinimumBayesFactor",
        mode="before",
    )
    @classmethod
    def _v_float(cls, v: Any) -> float:
        return coerce_float(v)

    @field_validator(
        "planningMaximumSampleSize",
        "inferenceSampleSize",
        "inferenceObservedDefectives",
        "inferenceLotSize",
        mode="before",
    )
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return coerce_int(v)

    @field_validator(
        "planningPriorDistribution",
        "planningPriorImpartialShape",
        "planningPriorThreeRegionShapeConstraint",
        mode="before",
    )
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_str(v)

    @field_validator(
        "planningPriorImpartialCustomLocation",
        "planningPlanTable",
        "planningPriorPlot",
        "planningThreeHypothesisBayesFactorTable",
        "inferencePosterior",
        "inferenceDecisionTable",
        "inferencePosteriorPlot",
        "inferencePosteriorPredictivePlot",
        mode="before",
    )
    @classmethod
    def _v_bool(cls, v: Any) -> bool:
        return coerce_bool(v)


# ---------------------------------------------------------------------------
# High-precision log-Beta tails, continued fraction, and prior calibration
# ---------------------------------------------------------------------------


def _numerical_error() -> ValueError:
    return ValueError(
        "The Bayes factor could not be calculated reliably for these inputs. "
        "Please adjust the quality limits or prior parameters."
    )


def _log_beta_tail_cf(q: float, alpha: float, beta: float) -> float:
    """Incomplete-beta continued fraction (DLMF 8.17.22-23) with modified Lentz updates."""
    tiny = 1e-300

    def guard(val: float) -> float:
        if not math.isfinite(val):
            raise _numerical_error()
        if abs(val) < tiny:
            return -tiny if val < 0.0 else tiny
        return val

    total = alpha + beta
    alpha_plus = alpha + 1.0
    alpha_minus = alpha - 1.0
    c = 1.0
    d = 1.0 / guard(1.0 - total * q / alpha_plus)
    fraction = d
    converged = False
    tol = 8.0 * _EPS

    for m in range(1, 10001):
        twice_m = 2.0 * m
        term = m * (beta - m) * q / ((alpha_minus + twice_m) * (alpha + twice_m))
        d = 1.0 / guard(1.0 + term * d)
        c = guard(1.0 + term / c)
        fraction *= d * c

        term = -(alpha + m) * (total + m) * q / ((alpha + twice_m) * (alpha_plus + twice_m))
        d = 1.0 / guard(1.0 + term * d)
        c = guard(1.0 + term / c)
        change = d * c
        fraction *= change
        if abs(change - 1.0) <= tol:
            converged = True
            break

    if not converged or not math.isfinite(fraction) or fraction <= 0.0:
        raise _numerical_error()

    result = (
        alpha * math.log(q)
        + beta * math.log1p(-q)
        - float(special.betaln(alpha, beta))
        + math.log(fraction)
        - math.log(alpha)
    )
    if not math.isfinite(result) or result > 0.0:
        # Clamp tiny positive roundoff only if within machine eps, otherwise raise
        if math.isfinite(result) and result <= 1e-12:
            result = 0.0
        else:
            raise _numerical_error()
    return result


def compute_log_beta_tails_scalar(q: float, alpha: float, beta: float) -> tuple[float, float]:
    """Exact (log P(X <= q), log P(X > q)) for X ~ Beta(alpha, beta) without underflow clipping."""
    if not (
        math.isfinite(q)
        and 0.0 < q < 1.0
        and math.isfinite(alpha)
        and alpha > 0.0
        and math.isfinite(beta)
        and beta > 0.0
    ):
        raise _numerical_error()

    # Exact closed forms for alpha == 1 or beta == 1 avoid any special-function loss
    if alpha == 1.0:
        upper = beta * math.log1p(-q)
        lower = math.log1p(-math.exp(upper)) if upper < -_LOG_2 else math.log(-math.expm1(upper))
        if not (math.isfinite(lower) and math.isfinite(upper)):
            raise _numerical_error()
        return lower, upper
    if beta == 1.0:
        lower = alpha * math.log(q)
        upper = math.log1p(-math.exp(lower)) if lower < -_LOG_2 else math.log(-math.expm1(lower))
        if not (math.isfinite(lower) and math.isfinite(upper)):
            raise _numerical_error()
        return lower, upper

    p_lo = float(special.betainc(alpha, beta, q))
    p_hi = float(special.betainc(beta, alpha, 1.0 - q))
    lower = math.log(p_lo) if p_lo > 0.0 else float("-inf")
    upper = math.log(p_hi) if p_hi > 0.0 else float("-inf")

    need_repair = (
        (not math.isfinite(lower))
        or (not math.isfinite(upper))
        or lower > 0.0
        or upper > 0.0
        or min(lower, upper) < -700.0
    )
    if need_repair:
        if math.isnan(lower) or math.isnan(upper):
            lower_is_small = q < (alpha + 1.0) / (alpha + beta + 2.0)
        else:
            lower_is_small = lower < upper
        if lower_is_small:
            small = _log_beta_tail_cf(q, alpha, beta)
        else:
            small = _log_beta_tail_cf(1.0 - q, beta, alpha)
        large = math.log1p(-math.exp(small)) if small < -_LOG_2 else math.log(-math.expm1(small))
        if lower_is_small:
            lower, upper = small, large
        else:
            lower, upper = large, small

    if not (math.isfinite(lower) and math.isfinite(upper)) or lower > 0.0 or upper > 0.0:
        raise _numerical_error()
    return lower, upper


def compute_log_beta_tails(
    q: float | np.ndarray,
    alpha: float | np.ndarray,
    beta: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized high-precision log-Beta tails matching `.bsComputeLogBetaTails`."""
    q_arr, a_arr, b_arr = np.broadcast_arrays(
        np.asarray(q, dtype=np.float64),
        np.asarray(alpha, dtype=np.float64),
        np.asarray(beta, dtype=np.float64),
    )
    q_flat = q_arr.ravel()
    a_flat = a_arr.ravel()
    b_flat = b_arr.ravel()
    if (
        np.any(~np.isfinite(q_flat) | (q_flat <= 0.0) | (q_flat >= 1.0))
        or np.any(~np.isfinite(a_flat) | (a_flat <= 0.0))
        or np.any(~np.isfinite(b_flat) | (b_flat <= 0.0))
    ):
        raise _numerical_error()

    with np.errstate(divide="ignore", invalid="ignore"):
        lower = np.log(special.betainc(a_flat, b_flat, q_flat))
        upper = np.log(special.betainc(b_flat, a_flat, 1.0 - q_flat))

    repair = np.flatnonzero(
        (~np.isfinite(lower))
        | (~np.isfinite(upper))
        | (lower > 0.0)
        | (upper > 0.0)
        | (np.minimum(lower, upper) < -700.0)
        | (a_flat == 1.0)
        | (b_flat == 1.0)
    )
    for i in repair:
        lo_i, hi_i = compute_log_beta_tails_scalar(float(q_flat[i]), float(a_flat[i]), float(b_flat[i]))
        lower[i] = lo_i
        upper[i] = hi_i

    if np.any(~np.isfinite(lower) | ~np.isfinite(upper) | (lower > 0.0) | (upper > 0.0)):
        raise _numerical_error()
    return lower.reshape(q_arr.shape), upper.reshape(q_arr.shape)


def compute_log_beta_interval(
    lower: float,
    upper: float,
    alpha: float,
    beta: float,
    lower_tails: tuple[float, float],
    upper_tails: tuple[float, float],
) -> float:
    """Exact log P(lower < X <= upper) matching `.bsComputeLogBetaInterval`."""
    gap1 = upper_tails[0] - lower_tails[0]
    gap2 = lower_tails[1] - upper_tails[1]
    if gap1 >= gap2 and gap1 > 1e-4:
        return upper_tails[0] + math.log(-math.expm1(-gap1))
    if gap2 > gap1 and gap2 > 1e-4:
        return lower_tails[1] + math.log(-math.expm1(-gap2))

    width = upper - lower
    peak_pts = [lower, upper]
    if alpha > 1.0 and beta > 1.0:
        mode = (alpha - 1.0) / (alpha + beta - 2.0)
        if lower < mode < upper:
            peak_pts.append(mode)
    log_beta_norm = float(special.betaln(alpha, beta))

    def _log_pdf(x: float) -> float:
        return (alpha - 1.0) * math.log(x) + (beta - 1.0) * math.log1p(-x) - log_beta_norm

    log_peak = max(_log_pdf(pt) for pt in peak_pts)

    def _integrand(t: float) -> float:
        x = lower + width * t
        return math.exp(_log_pdf(x) - log_peak)

    val, _ = integrate.quad(_integrand, 0.0, 1.0, epsabs=1e-12, epsrel=1e-10, limit=1000)
    if not math.isfinite(val) or val <= 0.0:
        raise _numerical_error()
    result = math.log(width) + log_peak + math.log(val)
    if not math.isfinite(result) or result > 1e-12:
        raise _numerical_error()
    return min(0.0, result)


def compute_log_three_region_probabilities(
    aql: float, rql: float, alpha: float, beta: float
) -> tuple[float, float, float]:
    """Return `(log_good, log_middle, log_bad)` for Beta(alpha, beta)."""
    at_aql = compute_log_beta_tails_scalar(aql, alpha, beta)
    at_rql = compute_log_beta_tails_scalar(rql, alpha, beta)
    log_mid = compute_log_beta_interval(aql, rql, alpha, beta, at_aql, at_rql)
    return at_aql[0], log_mid, at_rql[1]


def compute_log_bayes_factor(
    rql: float,
    n: int,
    c: int | np.ndarray,
    alpha: float,
    beta: float,
    prior_log_tails: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Log BF for H-: theta < RQL vs H+: theta >= RQL, plus floating-point tie tolerance."""
    prior_lo, prior_hi = (
        prior_log_tails if prior_log_tails is not None else compute_log_beta_tails_scalar(rql, alpha, beta)
    )
    c_arr = np.asarray(c, dtype=np.float64)
    post_lo, post_hi = compute_log_beta_tails(rql, alpha + c_arr, beta + float(n) - c_arr)
    log_bf = (post_lo - post_hi) - (prior_lo - prior_hi)
    tol = 16.0 * _EPS * np.maximum(
        1.0, np.abs(post_lo) + np.abs(post_hi) + abs(prior_lo) + abs(prior_hi)
    )
    if np.any(~np.isfinite(log_bf) | ~np.isfinite(tol)):
        raise _numerical_error()
    return log_bf, tol


def compute_three_hypothesis_log_bf(
    aql: float, rql: float, n: int, d: int, alpha: float, beta: float
) -> tuple[float, float, float]:
    pr_g, pr_m, pr_b = compute_log_three_region_probabilities(aql, rql, alpha, beta)
    po_g, po_m, po_b = compute_log_three_region_probabilities(aql, rql, alpha + d, beta + n - d)
    return (
        (po_g - po_b) - (pr_g - pr_b),
        (po_g - po_m) - (pr_g - pr_m),
        (po_m - po_b) - (pr_m - pr_b),
    )


def meets_log_bf(log_bf: float | np.ndarray, log_target: float, tol: float | np.ndarray = 0.0) -> Any:
    return log_bf >= (log_target - tol)


def format_bayes_factor(log_bf: float, digits: int = 2) -> str:
    if not math.isfinite(log_bf):
        raise _numerical_error()
    if math.log(0.5 * (10.0 ** (-digits))) <= log_bf < math.log(1e6):
        displayed = f"{math.exp(log_bf):.{digits}f}"
        if float(displayed) > 0.0:
            return displayed
    exponent = int(math.floor(log_bf / math.log(10.0)))
    mantissa = math.exp(log_bf - exponent * math.log(10.0))
    if round(mantissa, digits) >= 10.0:
        mantissa = 1.0
        exponent += 1
    sign = "+" if exponent >= 0 else "-"
    return f"{mantissa:.{digits}f}e{sign}{abs(exponent)}"


def compute_beta_binomial_pmf(
    x: Sequence[float] | np.ndarray,
    trials: int,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Stable Beta-Binomial PMF via adjacent-count log-ratios (matching `.bsComputeBetaBinomialPmf`)."""
    x_arr = np.asarray(x, dtype=np.float64)
    if trials == 0:
        res = np.zeros_like(x_arr, dtype=np.float64)
        res[np.isnan(x_arr)] = np.nan
        res[x_arr == 0.0] = 1.0
        return res

    k = np.arange(1, trials + 1, dtype=np.float64)
    log_ratio = (
        np.log(trials - k + 1.0)
        - np.log(k)
        + np.log(alpha + (k - 1.0))
        - np.log(beta + (trials - k))
    )
    log_weights = np.empty(trials + 1, dtype=np.float64)
    log_weights[0] = 0.0
    np.cumsum(log_ratio, out=log_weights[1:])
    weights = np.exp(log_weights - float(np.max(log_weights)))
    probs = weights / float(np.sum(weights))

    res = np.zeros_like(x_arr, dtype=np.float64)
    is_nan = np.isnan(x_arr)
    valid = (~is_nan) & np.isfinite(x_arr) & (x_arr >= 0.0) & (x_arr <= trials) & (x_arr == np.floor(x_arr))
    res[valid] = probs[x_arr[valid].astype(np.int64)]
    res[is_nan] = np.nan
    return res


def compute_count_limit(proportion: float, lot_size: int) -> int:
    limit = proportion * float(lot_size)
    int_limit = round(limit)
    tol = 2.0 * _EPS * abs(limit)
    if abs(limit - int_limit) <= tol:
        limit = float(int_limit)
    return int(math.floor(limit))


def compute_acceptance_number(
    n: int, rql: float, min_bf: float, alpha: float, beta: float
) -> int | None:
    if (
        not (math.isfinite(rql) and math.isfinite(min_bf) and math.isfinite(alpha) and math.isfinite(beta))
        or n < 0
        or min_bf <= 0.0
    ):
        return None
    counts = np.arange(0, int(n) + 1, dtype=np.int64)
    log_bf, tol = compute_log_bayes_factor(rql, int(n), counts, alpha, beta)
    accepted = counts[meets_log_bf(log_bf, math.log(min_bf), tol)]
    if accepted.size == 0:
        return None
    return int(accepted[-1])


def _find_increasing_log_root(fn, failure_msg: str, start: float = 0.0) -> float:
    lower_lim = math.log(_DBL_MIN) + math.log(_EPS)
    upper_lim = math.log(_DBL_MAX)
    start = min(upper_lim, max(lower_lim, start))
    f_start = fn(start)
    if not math.isfinite(f_start):
        raise ValueError(failure_msg)
    if f_start == 0.0:
        return start
    direction = 1.0 if f_start < 0.0 else -1.0
    step = 1.0
    while True:
        bound = min(upper_lim, max(lower_lim, start + direction * step))
        f_bound = fn(bound)
        if not math.isfinite(f_bound):
            raise ValueError(failure_msg)
        if f_bound == 0.0:
            return bound
        if (f_start < 0.0) != (f_bound < 0.0):
            break
        if bound == lower_lim or bound == upper_lim:
            raise ValueError(failure_msg)
        step *= 2.0

    lo, hi = (start, bound) if direction > 0.0 else (bound, start)
    return float(optimize.brentq(fn, lo, hi, xtol=_EPS, rtol=4.0 * _EPS, maxiter=1000))


def solve_impartial_prior(
    location: float, rql: float, shape: str = "unimodal"
) -> tuple[float, float]:
    """Exact two-region impartial Beta prior calibration matching `.bsSolveImpartial`."""
    if shape not in ("unimodal", "uShaped"):
        raise ValueError("Please select a valid shape for the impartial prior.")
    if not (
        math.isfinite(location)
        and 0.0 < location < 1.0
        and math.isfinite(rql)
        and 0.0 < rql < 1.0
    ):
        raise ValueError("The prior location and RQL must both be strictly between 0 and 1.")
    if location == 0.5 and rql == 0.5:
        raise ValueError(
            "A location and RQL of 0.5 do not determine a unique Beta prior of the selected shape. "
            "Choose a Custom prior to specify its parameters."
        )

    if shape == "unimodal":
        feasible = (location < rql < 0.5) or (0.5 < rql < location)
    else:
        feasible = (location < 0.5 and rql > 0.5) or (location > 0.5 and rql < 0.5)

    if not feasible:
        if shape == "unimodal":
            raise ValueError(
                f"A unimodal Beta prior cannot have mode {format_quality(location)} and 50% probability below "
                f"RQL {format_quality(rql)}. The RQL must lie strictly between the mode and 0.5. "
                "Change the location, shape or RQL, or choose a Custom prior."
            )
        raise ValueError(
            f"A U-shaped Beta prior cannot have minimum {format_quality(location)} and 50% probability below "
            f"RQL {format_quality(rql)}. The minimum and RQL must lie on opposite sides of 0.5. "
            "Change the location, shape or RQL, or choose a Custom prior."
        )

    fail_msg = (
        f"Could not reliably calibrate the selected prior for location {format_quality(location)} "
        f"and RQL {format_quality(rql)}. Change the location or RQL, or choose a Custom prior."
    )

    def params_fn(t: float) -> tuple[float, float]:
        if shape == "unimodal":
            k = math.expm1(t)
            return (1.0 + k * location, 1.0 + k * (1.0 - location))
        smallest = math.exp(-t)
        m = min(location, 1.0 - location)
        ratio = m / (1.0 - m)
        if t <= _LOG_2:
            other = 1.0 - ratio * (-math.expm1(-t))
        else:
            other = (1.0 - 2.0 * m) / (1.0 - m) + ratio * smallest
        return (other, smallest) if location < 0.5 else (smallest, other)

    def objective(t: float) -> float:
        a, b = params_fn(t)
        if not (math.isfinite(a) and math.isfinite(b) and a > 0.0 and b > 0.0):
            raise ValueError(fail_msg)
        lo, _ = compute_log_beta_tails_scalar(rql, a, b)
        return lo + _LOG_2

    try:
        at_zero = math.log(rql) + _LOG_2
        upper = 1.0
        at_upper = objective(upper)
        while (at_zero < 0.0) == (at_upper < 0.0):
            upper *= 2.0
            if upper > 700.0:
                raise ValueError(fail_msg)
            at_upper = objective(upper)
        root = float(optimize.brentq(objective, 0.0, upper, xtol=_EPS, rtol=4.0 * _EPS, maxiter=1000))
        a, b = params_fn(root)
        valid_shape = (a > 1.0 and b > 1.0) if shape == "unimodal" else (0.0 < a < 1.0 and 0.0 < b < 1.0)
        d_a, d_b = (a - 1.0, b - 1.0) if shape == "unimodal" else (1.0 - a, 1.0 - b)
        actual_loc = d_a / (d_a + d_b) if (d_a + d_b) > 0.0 else float("nan")
        prob = math.exp(compute_log_beta_tails_scalar(rql, a, b)[0])
        if (
            not valid_shape
            or not math.isfinite(actual_loc)
            or abs(actual_loc - location) > 1e-8
            or abs(prob - 0.5) > 1e-8
        ):
            raise ValueError(fail_msg)
        return float(a), float(b)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(fail_msg) from exc


def solve_three_region_prior(
    c1: float,
    c2: float,
    pi: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    constraint: str = "none",
) -> tuple[float, float]:
    """Exact three-region impartial Beta prior calibration matching `.bsSolveThreeRegionBeta`."""
    if constraint not in ("none", "nonUShaped", "bothAtLeastOne"):
        raise ValueError("Please select a valid shape constraint for the three-region prior.")
    if not (math.isfinite(c1) and math.isfinite(c2) and 0.0 < c1 < c2 < 1.0):
        raise ValueError("Please ensure 0 < AQL < RQL < 1.")
    if len(pi) != 3 or any(not math.isfinite(p) or p <= 0.0 for p in pi) or abs(sum(pi) - 1.0) > 1e-12:
        raise ValueError("Target region probabilities must be positive and sum to 1.")

    fail_msg = (
        f"Could not reliably calibrate a three-region Beta prior for AQL {format_quality(c1)} "
        f"and RQL {format_quality(c2)}. Change the quality limits or choose a Custom prior."
    )

    def allowed(a: float, b: float) -> bool:
        if constraint == "none":
            return True
        if constraint == "nonUShaped":
            return a >= 1.0 or b >= 1.0
        return a >= 1.0 and b >= 1.0

    def calibrated(a: float, b: float) -> bool:
        if not (math.isfinite(a) and math.isfinite(b) and a > 0.0 and b > 0.0):
            return False
        try:
            lg, lm, lb = compute_log_three_region_probabilities(c1, c2, a, b)
        except ValueError:
            return False
        probs = (math.exp(lg), math.exp(lm), math.exp(lb))
        return all(math.isfinite(p) and abs(p - target) <= 1e-8 for p, target in zip(probs, pi))

    p1 = pi[0]
    p2 = pi[0] + pi[1]
    if not (p1 < p2 < 1.0):
        raise ValueError(fail_msg)

    def _betainc_safe(x: float, a: float, b: float) -> float:
        v = float(special.betainc(a, b, x))
        if not math.isfinite(v):
            raise ValueError(fail_msg)
        return v

    def beta_for_alpha(log_a: float) -> float:
        a = math.exp(log_a)
        if not math.isfinite(a) or a <= 0.0:
            raise ValueError(fail_msg)

        def inner_obj(log_b: float) -> float:
            b = math.exp(log_b)
            if not math.isfinite(b) or b <= 0.0:
                raise ValueError(fail_msg)
            return _betainc_safe(c1, a, b) - p1

        return _find_increasing_log_root(inner_obj, fail_msg, start=log_a + math.log1p(-c1) - math.log(c1))

    def outer_obj(log_a: float) -> float:
        log_b = beta_for_alpha(log_a)
        return _betainc_safe(c2, math.exp(log_a), math.exp(log_b)) - p2

    try:
        log_a = _find_increasing_log_root(outer_obj, fail_msg, start=0.0)
        log_b = beta_for_alpha(log_a)
        a_sol, b_sol = math.exp(log_a), math.exp(log_b)
        if not calibrated(a_sol, b_sol):
            raise ValueError(fail_msg)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(fail_msg) from exc

    if not allowed(a_sol, b_sol):
        candidates = [
            (1.0, math.log1p(-p1) / math.log1p(-c1)),
            (math.log(p1) / math.log(c1), 1.0),
            (1.0, 1.0),
        ]
        valid = [cand for cand in candidates if allowed(cand[0], cand[1]) and calibrated(cand[0], cand[1])]
        if valid:
            a_sol, b_sol = min(
                valid,
                key=lambda cand: (math.log(cand[0]) - math.log(a_sol)) ** 2
                + (math.log(cand[1]) - math.log(b_sol)) ** 2,
            )
        else:
            if constraint == "nonUShaped":
                raise ValueError(
                    "The calibrated three-region Beta prior is U-shaped, which the selected shape constraint excludes. "
                    "Change AQL/RQL, allow a U-shaped prior, or choose a Custom prior."
                )
            raise ValueError(
                "The calibrated three-region Beta prior does not have both shape parameters at least 1, "
                "as required by the selected shape constraint. Change AQL/RQL, choose a different shape constraint, "
                "or choose a Custom prior."
            )

    return float(a_sol), float(b_sol)


def calculate_prior_parameters(
    prior: str,
    aql: float,
    rql: float,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    impartial_custom_location: bool = False,
    impartial_location: float | None = None,
    three_region_constraint: str = "none",
    impartial_shape: str = "unimodal",
) -> tuple[float, float]:
    if prior == "impartial":
        loc = impartial_location if (impartial_custom_location and impartial_location is not None) else aql
        return solve_impartial_prior(loc, rql, shape=impartial_shape)
    if prior == "impartialThreeRegion":
        return solve_three_region_prior(aql, rql, constraint=three_region_constraint)
    if prior == "uniform":
        return 1.0, 1.0
    if prior == "custom":
        if not (math.isfinite(alpha) and math.isfinite(beta) and alpha > 0.0 and beta > 0.0):
            raise ValueError(
                "The selected prior results in invalid Beta parameters. "
                "Please adjust AQL/RQL or choose a different prior."
            )
        return float(alpha), float(beta)
    raise ValueError(f"Unknown prior distribution: {prior!r}")


# ---------------------------------------------------------------------------
# Granular CAS steps
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _calibrate_prior_step(
    prior: str,
    aql: float,
    rql: float,
    custom_alpha: float,
    custom_beta: float,
    impartial_custom_location: bool,
    impartial_location: float,
    three_region_constraint: str,
    impartial_shape: str,
) -> dict[str, Any]:
    if not (math.isfinite(aql) and math.isfinite(rql) and 0.0 < aql < rql < 1.0):
        return {"error": "Please ensure 0 < AQL < RQL < 1."}
    try:
        a, b = calculate_prior_parameters(
            prior,
            aql,
            rql,
            alpha=custom_alpha,
            beta=custom_beta,
            impartial_custom_location=impartial_custom_location,
            impartial_location=impartial_location,
            three_region_constraint=three_region_constraint,
            impartial_shape=impartial_shape,
        )
    except ValueError as exc:
        return {"error": str(exc)}
    if not (math.isfinite(a) and math.isfinite(b) and a > 0.0 and b > 0.0):
        return {
            "error": (
                "The selected prior results in invalid Beta parameters. "
                "Please adjust AQL/RQL or choose a different prior."
            )
        }
    return {"error": None, "alpha": float(a), "beta": float(b)}


@jasp.step(cache="auto")
def _generate_bayesian_plans_step(
    aql: float,
    rql: float,
    max_n: int,
    min_bf: float,
    alpha: float,
    beta: float,
    three_hyp: bool,
) -> dict[str, Any]:
    try:
        prior_tails = compute_log_beta_tails_scalar(rql, alpha, beta)
        log_target = math.log(min_bf)
        # Keep lowest n per acceptance number c directly (matches `.bsCreatePlanTable` dedup)
        best_by_c: dict[int, dict[str, Any]] = {}
        for n in range(1, int(max_n) + 1):
            if n % 25 == 0:
                jasp.check_cancelled()
            counts = np.arange(0, n + 1, dtype=np.int64)
            log_bfs, tols = compute_log_bayes_factor(rql, n, counts, alpha, beta, prior_tails)
            accepted = np.flatnonzero(meets_log_bf(log_bfs, log_target, tols))
            if accepted.size > 0:
                idx = int(accepted[-1])
                c_val = int(counts[idx])
                if c_val not in best_by_c:
                    post_lo, _ = compute_log_beta_tails_scalar(rql, alpha + c_val, beta + n - c_val)
                    entry: dict[str, Any] = {
                        "c": c_val,
                        "n": n,
                        "prior_p": math.exp(prior_tails[0]),
                        "post_p": math.exp(post_lo),
                        "log_bf": float(log_bfs[idx]),
                        "tol": float(tols[idx]),
                    }
                    best_by_c[c_val] = entry

        rows = [best_by_c[c] for c in sorted(best_by_c.keys())]
        if not rows:
            max_log_bf, _ = compute_log_bayes_factor(rql, int(max_n), 0, alpha, beta, prior_tails)
            return {
                "error": None,
                "rows": [],
                "max_log_bf": float(max_log_bf),
            }

        if three_hyp:
            pr_g, pr_m, pr_b = compute_log_three_region_probabilities(aql, rql, alpha, beta)
            for row in rows:
                c_val = row["c"]
                n_val = row["n"]
                po_g, po_m, po_b = compute_log_three_region_probabilities(
                    aql, rql, alpha + c_val, beta + n_val - c_val
                )
                row["prior_good"] = math.exp(pr_g)
                row["prior_middle"] = math.exp(pr_m)
                row["prior_bad"] = math.exp(pr_b)
                row["post_good"] = math.exp(po_g)
                row["post_middle"] = math.exp(po_m)
                row["post_bad"] = math.exp(po_b)
                row["logBF_GB"] = (po_g - po_b) - (pr_g - pr_b)
                row["logBF_GM"] = (po_g - po_m) - (pr_g - pr_m)
                row["logBF_MB"] = (po_m - po_b) - (pr_m - pr_b)

        return {"error": None, "rows": rows, "max_log_bf": None}
    except ValueError as exc:
        return {"error": str(exc)}


@jasp.step(cache="auto")
def _bayesian_inference_step(
    n: int,
    d: int,
    lot_size: int,
    aql: float,
    rql: float,
    min_bf: float,
    alpha: float,
    beta: float,
) -> dict[str, Any]:
    try:
        post_a = alpha + float(d)
        post_b = beta + float(n - d)
        rem = lot_size - n
        rem_counts = np.arange(0, rem + 1, dtype=np.float64)
        pmf = compute_beta_binomial_pmf(rem_counts, rem, post_a, post_b)
        d_tot = d + rem_counts.astype(np.int64)
        aql_limit = compute_count_limit(aql, lot_size)
        rql_limit = compute_count_limit(rql, lot_size)

        ppd_good = float(np.sum(pmf[d_tot <= aql_limit]))
        ppd_mid = float(np.sum(pmf[(d_tot > aql_limit) & (d_tot <= rql_limit)]))
        ppd_bad = float(np.sum(pmf[d_tot > rql_limit]))

        log_bf_arr, tol_arr = compute_log_bayes_factor(rql, n, d, alpha, beta)
        acc_c = compute_acceptance_number(n, rql, min_bf, alpha, beta)

        return {
            "error": None,
            "post_alpha": float(post_a),
            "post_beta": float(post_b),
            "log_bf": float(log_bf_arr),
            "tol": float(tol_arr),
            "acceptance_number": acc_c,
            "aql_limit": int(aql_limit),
            "rql_limit": int(rql_limit),
            "ppd_good": ppd_good,
            "ppd_middle": ppd_mid,
            "ppd_bad": ppd_bad,
            "d_tot": d_tot.tolist(),
            "pmf": pmf.tolist(),
        }
    except ValueError as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Interpretation helpers & theme-free VL6 plots
# ---------------------------------------------------------------------------


def _bf_evidence_text(log_bf: float, tol: float = 0.0) -> str:
    if meets_log_bf(log_bf, math.log(10.0), tol):
        return "Strong evidence that the proportion defective is below the RQL."
    if meets_log_bf(log_bf, math.log(3.0), tol):
        return "Moderate evidence that the proportion defective is below the RQL."
    if meets_log_bf(log_bf, math.log(1.0 / 3.0), tol):
        return "Inconclusive evidence about whether the proportion defective is below the RQL."
    if meets_log_bf(log_bf, math.log(1.0 / 10.0), tol):
        return "Moderate evidence that the proportion defective is at or above the RQL."
    return "Strong evidence that the proportion defective is at or above the RQL."


def _bf_target_text(log_bf: float, min_bf: float, tol: float = 0.0) -> str:
    target_str = f"{min_bf:.15g}"
    if meets_log_bf(log_bf, math.log(min_bf), tol):
        text = f"The selected Bayes-factor target of {target_str} has been reached."
    else:
        text = f"The selected Bayes-factor target of {target_str} has not been reached."
    text += " Evidence labels and the target comparison use the unrounded Bayes factor."
    if min_bf <= 1.0:
        text += " A target at or below 1 does not require evidence favoring a proportion defective below the RQL."
    return text


def _beta_density_grid(alpha: float, beta: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Adaptive Beta density grid matching `.bsCreateBetaDensityGrid` with finite plot coordinates."""
    edge = 10.0 ** np.linspace(-12.0, -3.0, 91)
    probs = np.unique(np.concatenate([edge, np.linspace(0.001, 0.999, 501), 1.0 - edge]))
    q_pts = stats.beta.ppf(probs, alpha, beta)
    q_pts = q_pts[np.isfinite(q_pts)]
    parts = [np.linspace(0.0, 1.0, 401), edge, 1.0 - edge, q_pts]
    if alpha > 1.0 and beta > 1.0:
        parts.append(np.array([(alpha - 1.0) / (alpha + beta - 2.0)]))
    x = np.unique(np.clip(np.concatenate(parts), 0.0, 1.0))

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        dens = stats.beta.pdf(x, alpha, beta)

    ref_lo = 1e-6 if alpha < 1.0 else 0.0
    ref_hi = 1.0 - 1e-6 if beta < 1.0 else 1.0
    ref_mask = (x >= ref_lo) & (x <= ref_hi) & np.isfinite(dens)
    y_max = float(np.max(dens[ref_mask])) if np.any(ref_mask) else 1.0
    if not math.isfinite(y_max) or y_max <= 0.0:
        y_max = 1.0

    # Replace unbounded endpoint spikes with finite cap slightly above displayed range (clipped cleanly by VL6)
    cap = y_max * 1.15
    finite_mask = np.isfinite(dens)
    dens_clean = np.where(finite_mask, np.minimum(dens, cap), cap)
    return x, dens_clean, y_max


def _build_beta_distribution_plot(
    aql: float,
    rql: float,
    alpha: float,
    beta: float,
    *,
    kind: Literal["Prior", "Posterior"],
    prior_alpha: float | None = None,
    prior_beta: float | None = None,
) -> alt.LayerChart:
    x_main, d_main, ymax_main = _beta_density_grid(alpha, beta)
    has_overlay = kind == "Posterior" and prior_alpha is not None and prior_beta is not None
    y_max = ymax_main
    if has_overlay:
        assert prior_alpha is not None and prior_beta is not None
        x_pr, d_pr, ymax_pr = _beta_density_grid(prior_alpha, prior_beta)
        y_max = max(y_max, ymax_pr)
        # Re-cap main & prior against shared y_lim
        y_lim = y_max * 1.08
        d_main = np.minimum(d_main, y_lim * 1.05)
        d_pr = np.minimum(d_pr, y_lim * 1.05)
        df_lines = pl.DataFrame(
            {
                "x": x_main.tolist() + x_pr.tolist(),
                "density": d_main.tolist() + d_pr.tolist(),
                "dist": ["Posterior"] * len(x_main) + ["Prior"] * len(x_pr),
            }
        )
    else:
        y_lim = y_max * 1.08
        d_main = np.minimum(d_main, y_lim * 1.05)
        df_lines = pl.DataFrame(
            {
                "x": x_main.tolist(),
                "density": d_main.tolist(),
                "dist": [kind] * len(x_main),
            }
        )

    df_area = pl.DataFrame({"x": x_main.tolist(), "density": d_main.tolist()})

    x_enc = alt.X("x:Q", title="Lot Proportion Defective", scale=alt.Scale(domain=[0.0, 1.0]))
    y_enc = alt.Y("density:Q", title="Density", scale=alt.Scale(domain=[0.0, y_lim], nice=False))

    area_layer = alt.Chart(df_area).mark_area(opacity=0.35, clip=True).encode(x=x_enc, y=y_enc)
    if has_overlay:
        line_layer = (
            alt.Chart(df_lines)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                strokeDash=alt.StrokeDash(
                    "dist:N",
                    sort=["Posterior", "Prior"],
                    scale=alt.Scale(domain=["Posterior", "Prior"], range=[[1, 0], [5, 4]]),
                    legend=alt.Legend(title=None, orient="top-right"),
                ),
            )
        )
    else:
        line_layer = alt.Chart(df_lines).mark_line(strokeWidth=2.0, clip=True).encode(x=x_enc, y=y_enc)

    # AQL and RQL reference lines & labels
    aql_lbl_x = max(0.0, aql - 0.015)
    rql_lbl_x = min(1.0, rql + 0.015)
    y_lbl = y_lim * 0.96
    df_thresh = pl.DataFrame(
        {
            "x": [float(aql), float(rql)],
            "label_x": [float(aql_lbl_x), float(rql_lbl_x)],
            "y": [float(y_lbl), float(y_lbl)],
            "label": ["AQL", "RQL"],
        }
    )
    rule_layer = (
        alt.Chart(df_thresh)
        .mark_rule(strokeDash=[4, 4], strokeWidth=1.2, clip=True)
        .encode(x=alt.X("x:Q", title="Lot Proportion Defective"))
    )
    aql_txt = (
        alt.Chart(df_thresh.filter(pl.col("label") == "AQL"))
        .mark_text(align="right", baseline="top", fontSize=11, clip=True)
        .encode(
            x=alt.X("label_x:Q", title="Lot Proportion Defective"),
            y=alt.Y("y:Q", title="Density"),
            text=alt.Text("label:N"),
        )
    )
    rql_txt = (
        alt.Chart(df_thresh.filter(pl.col("label") == "RQL"))
        .mark_text(align="left", baseline="top", fontSize=11, clip=True)
        .encode(
            x=alt.X("label_x:Q", title="Lot Proportion Defective"),
            y=alt.Y("y:Q", title="Density"),
            text=alt.Text("label:N"),
        )
    )

    chart = alt.layer(area_layer, line_layer, rule_layer, aql_txt, rql_txt)
    if has_overlay:
        chart = chart.resolve_scale(strokeDash="shared").resolve_legend(strokeDash="shared")
    return chart


def _build_predictive_plot(
    d_tot: Sequence[int],
    pmf: Sequence[float],
    aql_limit: int,
    rql_limit: int,
) -> alt.LayerChart:
    d_arr = np.asarray(d_tot, dtype=np.int64)
    p_arr = np.asarray(pmf, dtype=np.float64)

    x_min = int(d_arr[0]) if d_arr.size else 0
    x_max = int(d_arr[-1]) if d_arr.size else 1
    x_dom = [float(x_min) - 0.5, float(x_max) + 0.5]

    regions = [
        "Good" if dv <= aql_limit else ("Middle" if dv <= rql_limit else "Bad")
        for dv in d_arr.tolist()
    ]
    bar_half = 0.4
    df = pl.DataFrame(
        {
            "d_tot": d_arr.tolist(),
            "x_start": (d_arr.astype(np.float64) - bar_half).tolist(),
            "x_end": (d_arr.astype(np.float64) + bar_half).tolist(),
            "pmf": p_arr.tolist(),
            "region": regions,
        }
    )

    y_max = float(np.max(p_arr)) if p_arr.size else 1.0
    if not math.isfinite(y_max) or y_max <= 0.0:
        y_max = 1.0
    y_lim = y_max * 1.08

    x_enc = alt.X(
        "x_start:Q",
        title="Total Defectives in Lot",
        scale=alt.Scale(domain=x_dom, nice=False),
    )
    y_enc = alt.Y(
        "pmf:Q",
        title="Probability",
        scale=alt.Scale(domain=[0.0, y_lim], nice=True),
    )
    color_enc = alt.Color(
        "region:N",
        title="Quality Region",
        sort=["Good", "Middle", "Bad"],
        legend=alt.Legend(title="Quality Region", orient="top-right"),
    )

    bars = (
        alt.Chart(df)
        .mark_bar(clip=True)
        .encode(
            x=x_enc,
            x2=alt.X2("x_end:Q"),
            y=y_enc,
            color=color_enc,
            tooltip=[
                alt.Tooltip("d_tot:Q", title="Total Defectives", format="d"),
                alt.Tooltip("pmf:Q", title="Probability", format=".4f"),
                alt.Tooltip("region:N", title="Region"),
            ],
        )
    )

    layers: list[alt.Chart] = [bars]
    span = max(1.0, x_dom[1] - x_dom[0])
    offset = max(span * 0.02, 0.75)
    y_lbl = y_lim * 0.96

    for x_pos, lbl, side in (
        (float(aql_limit) + 0.5, "AQL", "left"),
        (float(rql_limit) + 0.5, "RQL", "right"),
    ):
        if x_dom[0] <= x_pos <= x_dom[1]:
            lbl_x = max(x_dom[0], x_pos - offset) if side == "left" else min(x_dom[1], x_pos + offset)
            tdf = pl.DataFrame({"x": [x_pos], "label_x": [lbl_x], "y": [y_lbl], "label": [lbl]})
            layers.append(
                alt.Chart(tdf)
                .mark_rule(strokeDash=[4, 4], strokeWidth=1.2, clip=True)
                .encode(x=alt.X("x:Q", title="Total Defectives in Lot"))
            )
            layers.append(
                alt.Chart(tdf)
                .mark_text(
                    align="right" if side == "left" else "left",
                    baseline="top",
                    fontSize=11,
                    clip=True,
                )
                .encode(
                    x=alt.X("label_x:Q", title="Total Defectives in Lot"),
                    y=alt.Y("y:Q", title="Probability"),
                    text=alt.Text("label:N"),
                )
            )

    return alt.layer(*layers).resolve_scale(color="shared").resolve_legend(color="shared")


def _bf_column_spec(
    key: str, label: str, log_bfs: Sequence[float]
) -> tuple[jasp.TableColumn, list[float | str]]:
    vals = [math.exp(lb) if lb < 709.0 else float("inf") for lb in log_bfs]
    if all(math.isfinite(v) and v >= _DBL_MIN for v in vals):
        return jasp.TableColumn(key=key, label=label, type="number"), vals
    return jasp.TableColumn(key=key, label=label, type="string"), [
        format_bayes_factor(lb, digits=3) for lb in log_bfs
    ]


# ---------------------------------------------------------------------------
# Analysis entrypoint
# ---------------------------------------------------------------------------


@jasp.analysis("BayesianSampling", options_model=BayesianSamplingOptions)
def run_bayesian_sampling(opts: BayesianSamplingOptions) -> jasp.Report:
    report = jasp.Report()

    aql = opts.planningAcceptableQualityLevel
    rql = opts.planningRejectableQualityLevel
    aql_pct = format_quality(aql * 100.0)
    rql_pct = format_quality(rql * 100.0)

    # 0. Procedure introduction (always shown)
    proc_md = (
        f"The **main objective** of this Bayesian sampling procedure is to evaluate the quality of a lot by "
        f"determining if the proportion defective is lower than the **Rejectable Quality Level (RQL)**, "
        f"which is currently set at **{rql_pct}%**.\n\n"
        f"Two primary statistical hypotheses are formulated about the lot proportion defective (\u03b8):\n"
        f"- The (null) hypothesis of intolerable quality H\u208a: \u03b8 \u2265 {rql_pct}%\n"
        f"- The (alternative) hypothesis of tolerable quality H\u208b: \u03b8 < {rql_pct}%\n\n"
        f"Additionally, you can perform a **Three-Hypothesis Test**, partitioning quality into "
        f"'Good' (\u03b8 \u2264 AQL), 'Middle' (AQL < \u03b8 \u2264 RQL), and 'Bad' (\u03b8 > RQL) regions "
        f"(with **Acceptable Quality Level (AQL)** = **{aql_pct}%**).\n\n"
        f"**Stages:**\n"
        f"1. **Planning:** Determine a minimum sample size such that the sample provides sufficient evidence "
        f"(a target Bayes factor) to achieve the specified sampling objectives.\n"
        f"2. **Inference:** Evaluate observed data (*n* inspected items, *d* observed defectives, lot size *N*) "
        f"to update the prior belief into a posterior distribution and predict lot defectives."
    )
    report.section(
        "procedureContainer",
        "Procedure",
        [jasp.TextNode(id="procedureIntro", content=proc_md)],
    )

    want_planning = (
        opts.planningPlanTable
        or opts.planningPriorPlot
        or opts.planningThreeHypothesisBayesFactorTable
    )
    want_inference = opts.inferencePosterior

    prior_res: dict[str, Any] | None = None
    if want_planning or want_inference:
        prior_res = _calibrate_prior_step(
            opts.planningPriorDistribution,
            aql,
            rql,
            opts.planningPriorAlpha,
            opts.planningPriorBeta,
            opts.planningPriorImpartialCustomLocation,
            opts.planningPriorImpartialLocation,
            opts.planningPriorThreeRegionShapeConstraint,
            opts.planningPriorImpartialShape,
        )

    # 1. Planning Section
    if want_planning:
        assert prior_res is not None
        plan_children: list[jasp.ResultNode] = []
        if prior_res["error"] is not None:
            plan_children.append(
                jasp.CalloutNode(
                    id="planningPriorError",
                    title="Prior Distribution",
                    content=prior_res["error"],
                    level="error",
                )
            )
        else:
            alpha = prior_res["alpha"]
            beta = prior_res["beta"]

            if opts.planningPriorPlot:
                prior_chart = _build_beta_distribution_plot(aql, rql, alpha, beta, kind="Prior")
                plan_children.append(
                    jasp.VegaLitePlotNode(
                        id="distPlotPrior",
                        title="Prior Distribution",
                        spec=prior_chart.to_dict(),
                        width=500,
                        height=380,
                    )
                )

            if opts.planningPlanTable or opts.planningThreeHypothesisBayesFactorTable:
                if opts.planningMaximumSampleSize <= 0:
                    plan_children.append(
                        jasp.CalloutNode(
                            id="planningInputError",
                            title="Sampling Plans",
                            content="Please provide a valid maximum sample size (> 0).",
                            level="error",
                        )
                    )
                elif not math.isfinite(opts.planningMinimumBayesFactor) or opts.planningMinimumBayesFactor <= 0.0:
                    plan_children.append(
                        jasp.CalloutNode(
                            id="planningInputError",
                            title="Sampling Plans",
                            content="Please provide a valid minimum Bayes factor (> 0).",
                            level="error",
                        )
                    )
                else:
                    plans_res = _generate_bayesian_plans_step(
                        aql,
                        rql,
                        opts.planningMaximumSampleSize,
                        opts.planningMinimumBayesFactor,
                        alpha,
                        beta,
                        opts.planningThreeHypothesisBayesFactorTable,
                    )
                    if plans_res["error"] is not None:
                        plan_children.append(
                            jasp.CalloutNode(
                                id="planningNumericError",
                                title="Sampling Plans",
                                content=plans_res["error"],
                                level="error",
                            )
                        )
                    elif not plans_res["rows"]:
                        max_bf_str = format_bayes_factor(plans_res["max_log_bf"])
                        plan_children.append(
                            jasp.CalloutNode(
                                id="planningNoPlan",
                                title="No Feasible Sampling Plan",
                                content=(
                                    f"No sampling plan found. With the current prior (Beta({alpha:.2f}, {beta:.2f})) "
                                    f"and maximum sample size (n = {opts.planningMaximumSampleSize}), the maximum "
                                    f"attainable Bayes factor is {max_bf_str}. Consider increasing the maximum sample "
                                    "size, lowering the required Bayes factor, or adjusting the prior."
                                ),
                                level="warning",
                            )
                        )
                    else:
                        rows = plans_res["rows"]
                        if opts.planningPlanTable:
                            bf_col, bf_vals = _bf_column_spec(
                                "bf_odds", "Bayes Factor", [r["log_bf"] for r in rows]
                            )
                            plan_table_rows = [
                                {
                                    "c": r["c"],
                                    "n": r["n"],
                                    "prior_p": r["prior_p"],
                                    "post_p": r["post_p"],
                                    "bf_odds": bf_vals[i],
                                }
                                for i, r in enumerate(rows)
                            ]
                            plan_children.insert(
                                0,
                                jasp.TableNode(
                                    id="planTable",
                                    title="Sampling Plans",
                                    columns=[
                                        jasp.TableColumn(key="c", label="Acceptance Number (c)", type="int"),
                                        jasp.TableColumn(key="n", label="Lowest Sample Size (n)", type="int"),
                                        jasp.TableColumn(key="prior_p", label="Prior P(\u03b8 < RQL)", type="number"),
                                        jasp.TableColumn(key="post_p", label="Posterior P(\u03b8 < RQL)", type="number"),
                                        bf_col,
                                    ],
                                    rows=plan_table_rows,
                                    footnotes=make_footnotes(
                                        [
                                            f"Prior distribution: Beta({alpha:.3f}, {beta:.3f}).",
                                            "Bayes factors are calculated from log probabilities; displayed probabilities may round to 0 or 1.",
                                        ]
                                    ),
                                ),
                            )

                        if opts.planningThreeHypothesisBayesFactorTable:
                            gb_col, gb_vals = _bf_column_spec(
                                "BF_GB", "BF (Good vs Bad)", [r["logBF_GB"] for r in rows]
                            )
                            gm_col, gm_vals = _bf_column_spec(
                                "BF_GM", "BF (Good vs Middle)", [r["logBF_GM"] for r in rows]
                            )
                            mb_col, mb_vals = _bf_column_spec(
                                "BF_MB", "BF (Middle vs Bad)", [r["logBF_MB"] for r in rows]
                            )
                            three_rows = [
                                {
                                    "c": r["c"],
                                    "n": r["n"],
                                    "prior_good": r["prior_good"],
                                    "post_good": r["post_good"],
                                    "prior_middle": r["prior_middle"],
                                    "post_middle": r["post_middle"],
                                    "prior_bad": r["prior_bad"],
                                    "post_bad": r["post_bad"],
                                    "BF_GB": gb_vals[i],
                                    "BF_GM": gm_vals[i],
                                    "BF_MB": mb_vals[i],
                                }
                                for i, r in enumerate(rows)
                            ]
                            plan_children.append(
                                jasp.TableNode(
                                    id="threeBFTable",
                                    title="Three-Hypothesis Bayes Factors (at d = c)",
                                    columns=[
                                        jasp.TableColumn(key="c", label="Acceptance Number (c)", type="int"),
                                        jasp.TableColumn(key="n", label="Lowest Sample Size (n)", type="int"),
                                        jasp.TableColumn(key="prior_good", label="Prior P(Good)", type="number"),
                                        jasp.TableColumn(key="post_good", label="Post P(Good)", type="number"),
                                        jasp.TableColumn(key="prior_middle", label="Prior P(Middle)", type="number"),
                                        jasp.TableColumn(key="post_middle", label="Post P(Middle)", type="number"),
                                        jasp.TableColumn(key="prior_bad", label="Prior P(Bad)", type="number"),
                                        jasp.TableColumn(key="post_bad", label="Post P(Bad)", type="number"),
                                        gb_col,
                                        gm_col,
                                        mb_col,
                                    ],
                                    rows=three_rows,
                                    footnotes=make_footnotes(
                                        [
                                            "Bayes factors are calculated from log probabilities; displayed probabilities may round to 0 or 1."
                                        ]
                                    ),
                                )
                            )

        report.section("planContainer", "Planning", plan_children)

    # 2. Inference Section
    if want_inference:
        assert prior_res is not None
        inf_children: list[jasp.ResultNode] = []
        if prior_res["error"] is not None:
            inf_children.append(
                jasp.CalloutNode(
                    id="inferencePriorError",
                    title="Prior Distribution",
                    content=prior_res["error"],
                    level="error",
                )
            )
        else:
            alpha = prior_res["alpha"]
            beta = prior_res["beta"]
            n = opts.inferenceSampleSize
            d = opts.inferenceObservedDefectives
            lot_size = opts.inferenceLotSize
            min_bf = opts.planningMinimumBayesFactor

            inf_err: str | None = None
            if n < 0 or d < 0:
                inf_err = "Please ensure the data are valid: n >= 0 and 0 <= d <= n."
            elif d > n:
                inf_err = (
                    "The observed number of defectives (d) cannot exceed the sample size (n). "
                    "Check the defect count and sample size."
                )
            elif not math.isfinite(min_bf) or min_bf <= 0.0:
                inf_err = "Please provide a valid minimum Bayes factor (> 0)."
            elif lot_size < n:
                inf_err = "Lot size (N) must be at least as large as the sample size (n)."

            if inf_err is not None:
                inf_children.append(
                    jasp.CalloutNode(
                        id="inferenceInputError",
                        title="Inference",
                        content=inf_err,
                        level="error",
                    )
                )
            else:
                inf_res = _bayesian_inference_step(n, d, lot_size, aql, rql, min_bf, alpha, beta)
                if inf_res["error"] is not None:
                    inf_children.append(
                        jasp.CalloutNode(
                            id="inferenceNumericError",
                            title="Bayes Factor",
                            content=inf_res["error"],
                            level="error",
                        )
                    )
                else:
                    log_bf = inf_res["log_bf"]
                    tol = inf_res["tol"]
                    acc_c = inf_res["acceptance_number"]
                    aql_lim = inf_res["aql_limit"]
                    rql_lim = inf_res["rql_limit"]
                    bf_interp = _bf_evidence_text(log_bf, tol)
                    tgt_interp = _bf_target_text(log_bf, min_bf, tol)

                    if opts.inferenceDecisionTable:
                        dec_rows = [
                            {"metric": "Sample Size (n)", "value": str(n)},
                            {"metric": "Defectives (d)", "value": str(d)},
                            {
                                "metric": "Acceptance Number (c)",
                                "value": "Not available" if acc_c is None else str(acc_c),
                            },
                            {"metric": "AQL", "value": format_quality(aql)},
                            {"metric": "RQL", "value": format_quality(rql)},
                            {"metric": "Bayes Factor", "value": format_bayes_factor(log_bf, digits=3)},
                            {
                                "metric": f"PPD Good (\u2264 {aql_lim} defectives in lot)",
                                "value": f"{inf_res['ppd_good']:.3f}",
                            },
                            {
                                "metric": f"PPD Middle (> {aql_lim} & \u2264 {rql_lim} defectives)",
                                "value": f"{inf_res['ppd_middle']:.3f}",
                            },
                            {
                                "metric": f"PPD Bad (> {rql_lim} defectives in lot)",
                                "value": f"{inf_res['ppd_bad']:.3f}",
                            },
                        ]
                        inf_children.append(
                            jasp.TableNode(
                                id="inferenceDecisionTable",
                                title="Inference Decision Table",
                                columns=[
                                    jasp.TableColumn(key="metric", label="", type="string"),
                                    jasp.TableColumn(key="value", label="Value", type="string"),
                                ],
                                rows=dec_rows,
                                footnotes=make_footnotes(
                                    [
                                        "Bayes factor interpretation: H\u2212 denotes a proportion defective below the RQL; "
                                        "H+ denotes a proportion defective at or above the RQL. BF \u2265 10 (strong evidence "
                                        "for H\u2212), 3 \u2264 BF < 10 (moderate evidence for H\u2212), 1/3 \u2264 BF < 3 "
                                        "(inconclusive), 0.10 \u2264 BF < 1/3 (moderate evidence for H+), BF < 0.10 "
                                        "(strong evidence for H+). Evidence labels use the unrounded Bayes factor and are "
                                        "separate from whether the selected planning target is reached."
                                    ]
                                ),
                            )
                        )
                        ppd_good_mid_pct = (inf_res["ppd_good"] + inf_res["ppd_middle"]) * 100.0
                        inf_children.append(
                            jasp.TextNode(
                                id="decisionSummaryText",
                                content=(
                                    f"The **Bayes factor** in favor of the lot proportion defective being below the RQL "
                                    f"of **{format_quality(rql)}** is approximately **{format_bayes_factor(log_bf)}**. "
                                    f"{bf_interp} {tgt_interp}\n\n"
                                    f"Based on the observed sample, there is a **{ppd_good_mid_pct:.1f}%** predicted "
                                    f"probability that the current lot of {lot_size} items contains at most {rql_lim} "
                                    f"total defectives."
                                ),
                            )
                        )

                    if opts.inferencePosteriorPlot:
                        post_chart = _build_beta_distribution_plot(
                            aql,
                            rql,
                            inf_res["post_alpha"],
                            inf_res["post_beta"],
                            kind="Posterior",
                            prior_alpha=alpha,
                            prior_beta=beta,
                        )
                        inf_children.append(
                            jasp.VegaLitePlotNode(
                                id="distPlotPosterior",
                                title="Posterior Distribution",
                                spec=post_chart.to_dict(),
                                width=500,
                                height=380,
                            )
                        )
                        inf_children.append(
                            jasp.TextNode(
                                id="bfText",
                                content=(
                                    f"Bayes factor in favor of proportion defective < {format_quality(rql)} is "
                                    f"approximately **{format_bayes_factor(log_bf)}**. {bf_interp} {tgt_interp}"
                                ),
                            )
                        )

                    if opts.inferencePosteriorPredictivePlot:
                        ppd_chart = _build_predictive_plot(
                            inf_res["d_tot"],
                            inf_res["pmf"],
                            aql_lim,
                            rql_lim,
                        )
                        inf_children.append(
                            jasp.VegaLitePlotNode(
                                id="ppdPlot",
                                title="Posterior Predictive Distribution",
                                spec=ppd_chart.to_dict(),
                                width=500,
                                height=380,
                            )
                        )

        report.section("infContainer", "Inference", inf_children)

    return report
