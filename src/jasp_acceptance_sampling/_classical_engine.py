"""Pure NumPy/SciPy engines matching CRAN `AcceptanceSampling` (`find.plan`, `OC2c`, `OCvar`, `assess`)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import optimize, stats

import jasp

from ._common import is_whole_number


def normalize_distribution(dist: str) -> str:
    mapping = {
        "binomial": "binom",
        "binom": "binom",
        "hypergeometric": "hypergeom",
        "hypergeom": "hypergeom",
        "poisson": "poisson",
    }
    key = dist.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unknown sampling distribution: {dist!r}")
    return mapping[key]


def check_pd_errors(pd_from: float, pd_to: float, pd_step: float) -> str | None:
    if not (math.isfinite(pd_from) and math.isfinite(pd_to) and math.isfinite(pd_step)):
        return "Proportion non-conforming limits and step size must be finite numbers."
    if pd_from < 0.0 or pd_to > 1.0 or pd_step < 0.0:
        return "Proportion non-conforming limits and step size must lie between 0 and 1."
    if pd_from > pd_to:
        return "Lower limit for proportion non-conforming items needs to be smaller than the upper limit."
    if pd_step > (pd_to - pd_from) + 1e-15:
        return (
            "Step size for proportion non-conforming items needs to be smaller than "
            "the difference between the upper and lower limits."
        )
    tol = math.sqrt(np.finfo(np.float64).eps)
    if abs(pd_step) < tol and abs(pd_to - pd_from) >= tol:
        return (
            "Step size of 0 is allowed only if the lower and upper limits of "
            "proportion non-conforming items are identical."
        )
    return None


def generate_pd_grid(
    pd_from: float,
    pd_to: float,
    pd_step: float,
    *,
    extras: Sequence[float] = (),
    pad_single: bool = False,
) -> np.ndarray:
    """Reproduce R `seq(from, to, by=step)` with exact optional extra points and deduplication."""
    tol = math.sqrt(np.finfo(np.float64).eps)
    if abs(pd_step) < tol or abs(pd_to - pd_from) < tol:
        base = [float(pd_from)]
    else:
        n_steps = int(math.floor((pd_to - pd_from) / pd_step + 1e-10))
        base = [min(1.0, max(0.0, pd_from + i * pd_step)) for i in range(n_steps + 1)]
        # Keep values strictly within [pd_from, pd_to + eps]
        base = [x for x in base if x <= pd_to + 1e-12 * max(1.0, abs(pd_to))]
        if not base:
            base = [float(pd_from)]

    # Insert exact extras first so deduplication preserves exact AQL/RQL floats
    combined: list[float] = [float(x) for x in extras if math.isfinite(x)]
    for x in base:
        if not any(abs(x - y) <= 1e-12 for y in combined):
            combined.append(float(x))

    if pad_single and len(combined) <= 1:
        for boundary in (0.0, 1.0):
            if not any(abs(boundary - y) <= 1e-12 for y in combined):
                combined.append(boundary)

    combined.sort()
    return np.asarray(combined, dtype=np.float64)


def check_hypergeom(
    pd_from: float,
    pd_to: float,
    pd_step: float,
    distribution: str,
    lot_size: int,
    *,
    aql: float | None = None,
    rql: float | None = None,
) -> str | None:
    err = check_pd_errors(pd_from, pd_to, pd_step)
    if err is not None:
        return err
    if normalize_distribution(distribution) != "hypergeom":
        return None
    extras = [x for x in (aql, rql) if x is not None]
    pd = generate_pd_grid(pd_from, pd_to, pd_step, extras=extras)
    if not is_whole_number(float(lot_size)):
        return (
            "For hypergeometric distribution, N * proportion non-conforming should all be integer values.\n\n"
            "Check the values of N and proportion non-conforming."
        )
    for p in pd:
        if not is_whole_number(float(lot_size) * float(p)):
            return (
                "For hypergeometric distribution, N * proportion non-conforming should all be integer values.\n\n"
                "Check the values of N and proportion non-conforming."
            )
    return None


def validate_single_plan(lot_size: int, n: int, c: int, r: int) -> str | None:
    if n <= 0:
        return "Sample size (n) must be greater than 0."
    if lot_size <= 0:
        return "Lot size (N) must be greater than 0."
    if n > lot_size:
        return "Sample size (n) cannot be larger than the lot size (N)."
    if c < 0:
        return "Acceptance number (c) cannot be negative."
    if c > n:
        return "Acceptance number (c) cannot be larger than the sample size (n)."
    if r > n:
        return "Rejection number (r) cannot be larger than the sample size (n)."
    if r <= c:
        return "Rejection number (r) has to be larger than the acceptance number (c)."
    return None


def validate_multiple_plan(
    lot_size: int,
    n: Sequence[int],
    c: Sequence[int],
    r: Sequence[int],
) -> str | None:
    stage_count = len(n)
    if stage_count < 2:
        return "Multiple sampling plan requires at least 2 stages."
    if any(x <= 0 for x in n):
        return "Sample size (n) for every stage must be greater than 0."
    if any(x < 0 for x in c):
        return "Acceptance number (c) cannot be negative."
    cum_n = np.cumsum(n)
    if int(cum_n[-1]) > lot_size:
        return "Cumulative sample size (n1+n2+...) cannot be larger than the lot size (N)."
    if r[-1] != c[-1] + 1:
        return "Final rejection number (r) needs to be 1 more than the final acceptance number (c)."
    if any(ci > cn for ci, cn in zip(c, cum_n)):
        return "Acceptance number (c) cannot be larger than the sample size (n)."
    if any(ri > cn for ri, cn in zip(r, cum_n)):
        return "Rejection number (r) cannot be larger than the sample size (n)."
    if any(ri <= ci for ci, ri in zip(c, r)):
        return "Rejection number (r) for every stage has to be larger than the corresponding acceptance number (c)."
    if any(c[i] > r[i] - 2 for i in range(stage_count - 1)):
        return (
            "For all stages except the last stage, rejection numbers (r) have to be at least "
            "2 greater than the acceptance numbers (c). Else, subsequent stages become redundant."
        )
    if list(c) != sorted(c):
        return "Acceptance numbers (c) are cumulative, so they need to be in a non-decreasing sequence."
    if list(r) != sorted(r):
        return "Rejection numbers (r) are cumulative, so they need to be in a non-decreasing sequence."
    return None


def _pa_single_scalar(n: int, c: int, p: float, dist: str, lot_size: int | None = None) -> float:
    if dist == "binom":
        return float(stats.binom.cdf(c, n, p))
    if dist == "poisson":
        return float(stats.poisson.cdf(c, n * p))
    if dist == "hypergeom":
        assert lot_size is not None
        d_count = int(round(lot_size * p))
        return float(stats.hypergeom.cdf(c, lot_size, d_count, n))
    raise ValueError(f"Unsupported distribution: {dist!r}")


def oc_attribute_single(
    pd: Sequence[float] | np.ndarray,
    n: int,
    c: int,
    distribution: str,
    lot_size: int | None = None,
) -> np.ndarray:
    dist = normalize_distribution(distribution)
    pd_arr = np.asarray(pd, dtype=np.float64)
    if dist == "binom":
        return np.asarray(stats.binom.cdf(c, n, pd_arr), dtype=np.float64)
    if dist == "poisson":
        return np.asarray(stats.poisson.cdf(c, n * pd_arr), dtype=np.float64)
    if dist == "hypergeom":
        if lot_size is None:
            raise ValueError("Lot size (N) is required for the hypergeometric distribution.")
        d_counts = np.rint(lot_size * pd_arr).astype(np.int64)
        return np.asarray(stats.hypergeom.cdf(c, lot_size, d_counts, n), dtype=np.float64)
    raise ValueError(f"Unsupported distribution: {distribution!r}")


def multistage_stage_probs(
    pd: Sequence[float] | np.ndarray,
    n: Sequence[int],
    c: Sequence[int],
    r: Sequence[int],
    distribution: str,
    lot_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Markov dynamic-programming stagewise acceptance & rejection probabilities.

    Matches `AcceptanceSampling::OC2c` and Classic `getStageProbability` to machine precision
    in O(stages * max(r)^2) time rather than exponential path enumeration.
    """
    dist = normalize_distribution(distribution)
    pd_arr = np.asarray(pd, dtype=np.float64)
    n_list = [int(x) for x in n]
    c_list = [int(x) for x in c]
    r_list = [int(x) for x in r]
    stages = len(n_list)
    m = pd_arr.size
    acc = np.zeros((stages, m), dtype=np.float64)
    rej = np.zeros((stages, m), dtype=np.float64)
    cum_n = np.cumsum(n_list)

    for idx in range(m):
        if idx % 32 == 0:
            jasp.check_cancelled()
        p = float(pd_arr[idx])
        d_lot = int(round(p * lot_size)) if dist == "hypergeom" else 0
        state: dict[int, float] = {0: 1.0}
        for k in range(stages):
            nk = n_list[k]
            ck = c_list[k]
            rk = r_list[k]
            rem_n = lot_size - (int(cum_n[k - 1]) if k > 0 else 0)
            next_state: dict[int, float] = {}
            p_acc_k = 0.0
            p_rej_k = 0.0
            for d_prev, prob_prev in state.items():
                if prob_prev <= 0.0:
                    continue
                rem_d = max(d_lot - d_prev, 0) if dist == "hypergeom" else 0

                # Acceptance at stage k: d_prev + x <= ck
                max_acc_x = ck - d_prev
                if max_acc_x >= 0:
                    if dist == "binom":
                        p_acc_k += prob_prev * float(stats.binom.cdf(max_acc_x, nk, p))
                    elif dist == "poisson":
                        p_acc_k += prob_prev * float(stats.poisson.cdf(max_acc_x, nk * p))
                    else:
                        p_acc_k += prob_prev * float(stats.hypergeom.cdf(max_acc_x, rem_n, rem_d, nk))

                # Rejection at stage k: d_prev + x >= rk  <=>  x > rk - 1 - d_prev
                rej_q = rk - 1 - d_prev
                if rej_q < 0:
                    p_rej_k += prob_prev
                else:
                    if dist == "binom":
                        p_rej_k += prob_prev * float(stats.binom.sf(rej_q, nk, p))
                    elif dist == "poisson":
                        p_rej_k += prob_prev * float(stats.poisson.sf(rej_q, nk * p))
                    else:
                        p_rej_k += prob_prev * float(stats.hypergeom.sf(rej_q, rem_n, rem_d, nk))

                # Continuation to stage k+1: ck + 1 <= d_prev + x <= rk - 1
                if k < stages - 1:
                    d_lo = max(d_prev, ck + 1)
                    d_hi = rk - 1
                    for d_new in range(d_lo, d_hi + 1):
                        x = d_new - d_prev
                        if x < 0 or (dist != "poisson" and x > nk):
                            continue
                        if dist == "binom":
                            px = float(stats.binom.pmf(x, nk, p))
                        elif dist == "poisson":
                            px = float(stats.poisson.pmf(x, nk * p))
                        else:
                            px = float(stats.hypergeom.pmf(x, rem_n, rem_d, nk))
                        if px > 0.0:
                            next_state[d_new] = next_state.get(d_new, 0.0) + prob_prev * px

            acc[k, idx] = p_acc_k
            rej[k, idx] = p_rej_k
            state = next_state

    return acc, rej


def find_attribute_plan(
    aql: float,
    pa_aql: float,
    rql: float,
    pa_rql: float,
    distribution: str,
    lot_size: int | None = None,
) -> tuple[int, int, int]:
    """Exact minimal-sample-size single attribute sampling plan matching `AcceptanceSampling::find.plan`.

    Finds the smallest `(n, c)` with `r = c + 1` such that:
        P_a(aql; n, c) >= pa_aql  AND  P_a(rql; n, c) <= pa_rql.
    """
    dist = normalize_distribution(distribution)
    if dist == "hypergeom" and (lot_size is None or lot_size < 1):
        raise ValueError("Lot size (N) must be a positive integer for the hypergeometric distribution.")
    if rql <= 0.0:
        raise ValueError("RQL must be strictly greater than 0 to determine a sampling plan.")
    if pa_rql <= 0.0 and ((dist == "binom" and rql < 1.0) or dist == "poisson"):
        raise ValueError("Consumer's risk (beta) must be strictly greater than 0 for binomial and Poisson plans.")

    max_c = int(lot_size) if dist == "hypergeom" and lot_size is not None else 1_000_000
    c = 0
    while c <= max_c:
        jasp.check_cancelled()
        lo = 1 if dist == "poisson" else max(1, c)
        if dist == "hypergeom":
            assert lot_size is not None
            hi = int(lot_size)
            if _pa_single_scalar(hi, c, rql, dist, lot_size) > pa_rql:
                raise ValueError(
                    "No feasible hypergeometric sampling plan satisfies the specified risk constraints for this lot size."
                )
        else:
            # Start upper bracket around (c + 1) / rql and double until Pa(rql) <= pa_rql
            hi = max(lo + 1, int(math.ceil((c + 1) / max(rql, 1e-12))))
            while _pa_single_scalar(hi, c, rql, dist) > pa_rql:
                hi *= 2
                if hi > 10_000_000:
                    raise ValueError(
                        "Unable to find a sampling plan within reasonable sample size bounds. Check the quality constraints."
                    )

        # Binary search smallest n in [lo, hi] satisfying Pa(rql; n, c) <= pa_rql
        while lo < hi:
            mid = (lo + hi) // 2
            if _pa_single_scalar(mid, c, rql, dist, lot_size) <= pa_rql:
                hi = mid
            else:
                lo = mid + 1
        n = lo

        if _pa_single_scalar(n, c, aql, dist, lot_size) >= pa_aql:
            return int(n), int(c), int(c + 1)
        c += 1

    raise ValueError("Unable to find a feasible attribute sampling plan for the specified constraints.")


def _nct_sf_safe(x: float, df: float, nc: float) -> float:
    """Upper tail P(T_{df, nc} >= x) with asymptotic normal fallback for extreme df/nc."""
    if not (math.isfinite(x) and math.isfinite(nc)):
        if math.isinf(nc):
            return 1.0 if nc > 0 else 0.0
        return float("nan")
    if df > 5000.0 or abs(nc) > 35.0:
        sd = math.sqrt(1.0 + (x * x) / (2.0 * df))
        return float(stats.norm.sf((x - nc) / sd))
    val = float(stats.nct.sf(x, df, nc=nc))
    if not math.isfinite(val):
        sd = math.sqrt(1.0 + (x * x) / (2.0 * df))
        return float(stats.norm.sf((x - nc) / sd))
    return val


def _nct_isf_safe(prob: float, df: float, nc: float) -> float:
    """Solve P(T_{df, nc} >= x) = prob for x with guaranteed accuracy."""
    # Asymptotic normal initial guess: (x - nc) / sqrt(1 + x^2/(2*df)) = z_q
    z_q = float(stats.norm.isf(prob))
    # Solve exact quadratic for normal approx guess
    a_q = 1.0 - (z_q * z_q) / (2.0 * df)
    if a_q > 1e-6:
        b_q = -2.0 * nc
        c_q = nc * nc - z_q * z_q
        disc = max(0.0, b_q * b_q - 4.0 * a_q * c_q)
        guess = (-b_q + math.copysign(math.sqrt(disc), z_q)) / (2.0 * a_q)
    else:
        guess = nc + z_q

    if df > 5000.0 or abs(nc) > 35.0:
        # Refine directly against _nct_sf_safe
        lo = guess - 5.0
        hi = guess + 5.0
        while _nct_sf_safe(lo, df, nc) < prob:
            lo -= max(5.0, abs(lo))
        while _nct_sf_safe(hi, df, nc) > prob:
            hi += max(5.0, abs(hi))
        return float(optimize.brentq(lambda x: _nct_sf_safe(x, df, nc) - prob, lo, hi, xtol=1e-12, rtol=1e-12))

    raw = float(stats.nct.isf(prob, df, nc=nc))
    if math.isfinite(raw):
        return raw
    lo = guess - 5.0
    hi = guess + 5.0
    while _nct_sf_safe(lo, df, nc) < prob:
        lo -= max(5.0, abs(lo))
    while _nct_sf_safe(hi, df, nc) > prob:
        hi += max(5.0, abs(hi))
    return float(optimize.brentq(lambda x: _nct_sf_safe(x, df, nc) - prob, lo, hi, xtol=1e-12, rtol=1e-12))


def oc_variable(
    pd: Sequence[float] | np.ndarray,
    n: int,
    k: float,
    sd_known: bool,
) -> np.ndarray:
    """Exact normal variable sampling OC curve matching `AcceptanceSampling::OCvar`."""
    pd_arr = np.asarray(pd, dtype=np.float64)
    out = np.empty_like(pd_arr)
    sqrt_n = math.sqrt(float(n))

    for i, p in enumerate(pd_arr):
        pf = float(p)
        if pf <= 0.0:
            out[i] = 1.0
        elif pf >= 1.0:
            out[i] = 0.0
        else:
            z_p = float(stats.norm.ppf(1.0 - pf))
            if sd_known:
                out[i] = float(stats.norm.cdf(sqrt_n * (z_p - k)))
            else:
                if n <= 1:
                    out[i] = float("nan")
                else:
                    out[i] = _nct_sf_safe(sqrt_n * k, float(n - 1), sqrt_n * z_p)
    return out


def find_variable_plan(
    aql: float,
    pa_aql: float,
    rql: float,
    pa_rql: float,
    sd_known: bool,
) -> tuple[int, float]:
    """Exact normal variable sampling plan matching `AcceptanceSampling::find.plan(..., type='normal')`."""
    if not (0.0 < aql < rql < 1.0):
        raise ValueError("AQL and RQL must satisfy 0 < AQL < RQL < 1 for a normal variable sampling plan.")
    if not (0.0 < pa_rql < pa_aql < 1.0):
        raise ValueError("Producer and consumer acceptance probabilities must satisfy 0 < beta < 1 - alpha < 1.")

    z_p1 = float(stats.norm.ppf(1.0 - aql))
    z_p2 = float(stats.norm.ppf(1.0 - rql))
    z_a = float(stats.norm.ppf(pa_aql))
    z_b = float(stats.norm.ppf(pa_rql))
    denom = z_p1 - z_p2
    if not math.isfinite(denom) or denom <= 0.0:
        raise ValueError("Invalid quality constraints for variable sampling plan.")

    n_known_cont = ((z_a - z_b) / denom) ** 2
    if not math.isfinite(n_known_cont) or n_known_cont <= 0.0:
        raise ValueError("Invalid sample size generated for variable sampling plan.")

    if sd_known:
        n = max(1, int(math.ceil(n_known_cont)))
        k = z_p1 - z_a / math.sqrt(float(n))
        return int(n), float(k)

    # Unknown SD: solve exact noncentral-t condition
    # For each integer n >= 2, pin k(n) so P_a(aql; n, k(n)) == pa_aql,
    # then find smallest n >= 2 such that P_a(rql; n, k(n)) <= pa_rql.
    def _eval_n(nn: int) -> tuple[float, float]:
        sn = math.sqrt(float(nn))
        k_val = _nct_isf_safe(pa_aql, float(nn - 1), sn * z_p1) / sn
        pa_rql_val = _nct_sf_safe(sn * k_val, float(nn - 1), sn * z_p2)
        return k_val, pa_rql_val

    k_approx = (z_p2 * z_a - z_p1 * z_b) / (z_a - z_b)
    n_guess = max(2, int(math.ceil((1.0 + 0.5 * k_approx * k_approx) * n_known_cont)))

    # Bracket n cleanly
    hi = n_guess
    while True:
        jasp.check_cancelled()
        _, pa2 = _eval_n(hi)
        if pa2 <= pa_rql:
            break
        hi = max(hi + 1, int(hi * 1.5))
        if hi > 1_000_000:
            raise ValueError("Variable plan generated for the current quality constraints is invalid.")

    lo = 2
    if hi > 4:
        # Check if hi // 2 is already infeasible to tighten lo
        cand_lo = max(2, hi // 2)
        _, pa_lo = _eval_n(cand_lo)
        if pa_lo > pa_rql:
            lo = cand_lo + 1
        else:
            hi = cand_lo

    while lo < hi:
        jasp.check_cancelled()
        mid = (lo + hi) // 2
        _, pa2 = _eval_n(mid)
        if pa2 <= pa_rql:
            hi = mid
        else:
            lo = mid + 1

    n_final = int(lo)
    k_final, _ = _eval_n(n_final)
    return n_final, float(k_final)


def compute_rectification_curves(
    pd: np.ndarray,
    pa: np.ndarray,
    lot_size: int,
    n: int | Sequence[int],
    *,
    acc_stages: np.ndarray | None = None,
    rej_stages: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute AOQ, AOQL, ATI, and (for multi-stage) ASN curves matching Classic R."""
    n_float = float(lot_size)
    if acc_stages is None or rej_stages is None:
        n_single = int(n) if isinstance(n, (int, np.integer)) else int(n[0])
        aoq = pa * pd * (n_float - n_single) / n_float
        ati = pa * float(n_single) + (1.0 - pa) * n_float
        asn = None
    else:
        n_list = [int(x) for x in n] if not isinstance(n, (int, np.integer)) else [int(n)]
        cum_n = np.cumsum(n_list, dtype=np.float64)
        aoq = np.zeros_like(pd, dtype=np.float64)
        ati = np.zeros_like(pd, dtype=np.float64)
        asn = np.zeros_like(pd, dtype=np.float64)
        dec_stages = acc_stages + rej_stages
        for i in range(len(n_list)):
            aoq += acc_stages[i] * (n_float - cum_n[i])
            ati += acc_stages[i] * cum_n[i]
            asn += dec_stages[i] * cum_n[i]
        aoq = aoq * pd / n_float
        ati = ati + n_float * np.sum(rej_stages, axis=0)

    aoql = float(np.nanmax(aoq)) if aoq.size else float("nan")
    return {
        "aoq": aoq,
        "aoql": aoql,
        "ati": ati,
        "asn": asn,
    }


def assess_plan_risks(
    aql: float,
    pa_aql_req: float,
    pa_aql_act: float,
    rql: float,
    pa_rql_req: float,
    pa_rql_act: float,
) -> dict[str, Any]:
    """Assess whether a plan meets both PRP (AQL) and CRP (RQL) constraints."""
    ok_aql = pa_aql_act >= pa_aql_req - 1e-12
    ok_rql = pa_rql_act <= pa_rql_req + 1e-12
    ok = ok_aql and ok_rql
    explanation: str | None = None
    if not ok:
        if not ok_aql:
            explanation = (
                f"Probability of acceptance ({pa_aql_act:.3f}) at AQL ({aql:.3f}) is "
                f"**lower** than the required probability of acceptance ({pa_aql_req:.3f}) at AQL."
            )
        else:
            explanation = (
                f"Probability of acceptance ({pa_rql_act:.3f}) at RQL ({rql:.3f}) is "
                f"**higher** than the required probability of acceptance ({pa_rql_req:.3f}) at RQL."
            )
    title = (
        "Current plan CAN meet the specified risk point(s)."
        if ok
        else "Current plan CAN NOT meet the specified risk point(s)."
    )
    rows = [
        {
            "level": "AQL",
            "pd": float(aql),
            "required": float(pa_aql_req),
            "actual": float(pa_aql_act),
        },
        {
            "level": "RQL",
            "pd": float(rql),
            "required": float(pa_rql_req),
            "actual": float(pa_rql_act),
        },
    ]
    return {"ok": ok, "title": title, "rows": rows, "explanation": explanation}
