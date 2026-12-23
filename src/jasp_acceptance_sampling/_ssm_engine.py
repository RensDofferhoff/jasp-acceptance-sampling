"""Pure NumPy/SciPy exact Bayesian State-Space Model engine matching `simple.stan`, `complex.stan`, and `mixture_transport.hpp`."""

from __future__ import annotations

import contextvars
import math
import threading
from typing import Any, Sequence

import numpy as np
from scipy import special, stats

import jasp

_JUMP_PROBABILITY = 0.05
_JUMP_EXTRA_SD = 1.5
_INV_SQRT2 = 0.70710678118654752440
_LOG_SQRT_2PI = 0.91893853320467274178
_LOG_2 = math.log(2.0)
_ERFC = math.erfc
_ERF = math.erf
_LOG = math.log
_LOG1P = math.log1p
_EXP = math.exp
_FABS = math.fabs
_COPYSIGN = math.copysign
_ISFINITE = math.isfinite
_HYPOT = math.hypot


# ---------------------------------------------------------------------------
# Exact distributional normal-mixture transport (`mixture_transport.hpp`)
# ---------------------------------------------------------------------------


def _logsurv_scalar(a: float) -> float:
    """Exact log(1 - Phi(a)) for a >= 0 using erfc (<26) and Mills series (>=26)."""
    if a < 26.0:
        return _LOG(0.5 * _ERFC(a * _INV_SQRT2))
    if not _ISFINITE(a):
        return float("-inf")
    inv2 = 1.0 / (a * a)
    term = 1.0
    series = 1.0
    for k in range(1, 17):
        term *= -(2 * k - 1) * inv2
        series += term
    return -0.5 * a * a - _LOG_SQRT_2PI - _LOG(a) + _LOG(series)


def normal_mixture_transport(
    z_arr: np.ndarray | Sequence[float],
    sigma: float,
    q: float = _JUMP_PROBABILITY,
    extra: float = _JUMP_EXTRA_SD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact quantile transport from N(0,1) to (1-q)N(0, sigma^2) + q N(0, sigma^2 + extra^2).

    Returns `(eta, d_eta_dz, d_eta_dsigma)` computed via exact implicit differentiation,
    matching `inst/include/mixture_transport.hpp` to double precision.
    """
    if not (_ISFINITE(sigma) and sigma > 0.0 and 0.0 <= q <= 1.0 and extra >= 0.0):
        raise ValueError("Invalid normal-mixture transport arguments.")
    z = np.asarray(z_arr, dtype=np.float64)
    m = z.size
    delta = np.empty(m, dtype=np.float64)
    dz = np.empty(m, dtype=np.float64)
    ds = np.empty(m, dtype=np.float64)
    if m == 0:
        return delta, dz, ds

    broad = _HYPOT(sigma, extra)
    if q == 0.0 or extra == 0.0:
        delta[:] = sigma * z
        dz[:] = sigma
        ds[:] = z
        return delta, dz, ds
    if q == 1.0:
        delta[:] = broad * z
        dz[:] = broad
        ds[:] = z * (sigma / broad)
        return delta, dz, ds

    inv_s = 1.0 / sigma
    inv_b = 1.0 / broad
    inv_b2 = inv_b * inv_b
    lq = _LOG(q)
    lr = _LOG1P(-q)
    lr_s = lr - _LOG_SQRT_2PI - _LOG(sigma)
    lq_b = lq - _LOG_SQRT_2PI - _LOG(broad)
    omq = 1.0 - q
    slope0 = 1.0 / (omq * inv_s + q * inv_b)
    inv_s_rt2 = inv_s * _INV_SQRT2
    inv_b_rt2 = inv_b * _INV_SQRT2

    for i in range(m):
        zi = float(z[i])
        if not _ISFINITE(zi):
            raise ValueError("Non-finite z passed to normal_mixture_transport.")
        if zi == 0.0:
            delta[i] = 0.0
            dz[i] = slope0
            ds[i] = 0.0
            continue

        az = _FABS(zi)
        lo = sigma * az
        hi = broad * az
        if az < 0.1:
            x = az * slope0
            if x < lo:
                x = lo
            elif x > hi:
                x = hi
            target = _ERF(az * _INV_SQRT2)
            tol = 2e-14 * target
            for _ in range(120):
                xs = x * inv_s
                xb = x * inv_b
                ar = lr_s - 0.5 * xs * xs
                ab = lq_b - 0.5 * xb * xb
                mx = ar if ar >= ab else ab
                logf = mx + _LOG1P(_EXP((ab if ar >= ab else ar) - mx))
                mass = omq * _ERF(x * inv_s_rt2) + q * _ERF(x * inv_b_rt2)
                res = mass - target
                if _FABS(res) <= tol:
                    break
                if res > 0.0:
                    hi = x
                else:
                    lo = x
                cand = x - res / (2.0 * _EXP(logf))
                if not _ISFINITE(cand) or cand <= lo or cand >= hi:
                    cand = 0.5 * (lo + hi)
                if cand == x:
                    break
                x = cand
        else:
            target = _LOG(0.5 * _ERFC(az * _INV_SQRT2)) if az < 26.0 else _logsurv_scalar(az)
            # Good tail initial guess: blend regular & broad dominant asymptotes
            x_reg = sigma * az
            # Broad tail dominates when -0.5*(x/b)^2 + lq ~ target => x ~ b * sqrt(max(0, -2*(target - lq)))
            val_b = -2.0 * (target - lq)
            x_brd = broad * math.sqrt(val_b) if val_b > 0.0 else lo
            x = x_brd if x_brd > x_reg else az * slope0
            if x <= lo:
                x = lo + 1e-6 * (hi - lo)
            elif x >= hi:
                x = hi - 1e-6 * (hi - lo)
            for _ in range(120):
                xs = x * inv_s
                xb = x * inv_b
                ar = lr_s - 0.5 * xs * xs
                ab = lq_b - 0.5 * xb * xb
                mx = ar if ar >= ab else ab
                logf = mx + _LOG1P(_EXP((ab if ar >= ab else ar) - mx))
                ls1 = lr + (_LOG(0.5 * _ERFC(xs * _INV_SQRT2)) if xs < 26.0 else _logsurv_scalar(xs))
                ls2 = lq + (_LOG(0.5 * _ERFC(xb * _INV_SQRT2)) if xb < 26.0 else _logsurv_scalar(xb))
                mls = ls1 if ls1 >= ls2 else ls2
                ls = mls + _LOG1P(_EXP((ls2 if ls1 >= ls2 else ls1) - mls))
                res = ls - target
                if _FABS(res) <= 2e-13:
                    break
                if res > 0.0:
                    lo = x
                else:
                    hi = x
                cand = x + res * _EXP(ls - logf)
                if not _ISFINITE(cand) or cand <= lo or cand >= hi:
                    cand = 0.5 * (lo + hi)
                if cand == x:
                    break
                x = cand

        xs = x * inv_s
        xb = x * inv_b
        ar = lr_s - 0.5 * xs * xs
        ab = lq_b - 0.5 * xb * xb
        mx = ar if ar >= ab else ab
        logf = mx + _LOG1P(_EXP((ab if ar >= ab else ar) - mx))
        d_val = _COPYSIGN(x, zi)
        delta[i] = d_val
        dz[i] = _EXP(-0.5 * az * az - _LOG_SQRT_2PI - logf)
        ds[i] = d_val * (_EXP(ar - logf) * inv_s + _EXP(ab - logf) * sigma * inv_b2)

    return delta, dz, ds


# ---------------------------------------------------------------------------
# Exact log-posterior & analytical gradient (simple.stan / complex.stan)
# ---------------------------------------------------------------------------


def _softplus_scalar(x: float) -> float:
    if x > 0.0:
        return x + _LOG1P(_EXP(-x))
    return _LOG1P(_EXP(x))


def _softplus_vec(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    return np.maximum(x, 0.0) + np.log1p(np.exp(-ax))


def _sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        z = _EXP(-x)
        return 1.0 / (1.0 + z)
    z = _EXP(x)
    return z / (1.0 + z)


def ssm_log_prob_and_grad(
    u: np.ndarray,
    y: np.ndarray,
    n: np.ndarray,
    prior_a: float,
    prior_b: float,
    prior_sigma_sd: float,
    X: np.ndarray | None = None,
    prior_beta_scale: float = 0.707,
) -> tuple[float, np.ndarray]:
    """Exact unconstrained log posterior density (with Jacobians) and analytical gradient.

    Unconstrained parameter layout (identical to Stan):
        u[0]           = mu1 (initial baseline log odds)
        u[1]           = log(sigma_eta)
        u[2 : T + 1]   = z_raw[0 .. T-2]
        u[T + 1 :]     = beta_predictor[0 .. K-1] (only if X is provided)
    """
    T = int(y.size)
    K = 0 if X is None else int(X.shape[1])
    dim = 1 + 1 + (T - 1) + K
    grad = np.zeros(dim, dtype=np.float64)

    mu1 = float(u[0])
    log_sigma = float(u[1])
    if not (_ISFINITE(mu1) and _ISFINITE(log_sigma)) or log_sigma < -30.0 or log_sigma > 30.0:
        return float("-inf"), grad

    sigma = _EXP(log_sigma)
    z_raw = u[2 : 2 + (T - 1)]
    if T > 1 and not np.all(np.isfinite(z_raw)):
        return float("-inf"), grad

    if K > 0:
        beta = u[2 + (T - 1) :]
        if not np.all(np.isfinite(beta)):
            return float("-inf"), grad
    else:
        beta = None

    # 1. Transport innovations
    if T > 1:
        try:
            eta, d_eta_dz, d_eta_ds = normal_mixture_transport(z_raw, sigma)
        except ValueError:
            return float("-inf"), grad
        nu = np.empty(T, dtype=np.float64)
        nu[0] = mu1
        nu[1:] = mu1 + np.cumsum(eta)
    else:
        eta = np.empty(0, dtype=np.float64)
        d_eta_dz = eta
        d_eta_ds = eta
        nu = np.array([mu1], dtype=np.float64)

    mu = nu + (X @ beta) if (K > 0 and X is not None and beta is not None) else nu

    # 2. Priors (+ Jacobians)
    # Beta(a, b) on inv_logit(mu1) with Jacobian: a * log_inv_logit(mu1) + b * log1m_inv_logit(mu1)
    logp = -prior_a * _softplus_scalar(-mu1) - prior_b * _softplus_scalar(mu1)
    # Half-normal(0, prior_sigma_sd) on sigma with Jacobian +log_sigma
    inv_sig_var = 1.0 / (prior_sigma_sd * prior_sigma_sd)
    logp += -0.5 * (sigma * sigma) * inv_sig_var + log_sigma
    # z_raw ~ N(0, 1)
    if T > 1:
        logp += -0.5 * float(np.dot(z_raw, z_raw))
    # beta_predictor ~ Cauchy(0, prior_beta_scale)
    if K > 0 and beta is not None:
        scale2 = prior_beta_scale * prior_beta_scale
        logp += -float(np.sum(np.log1p((beta * beta) / scale2)))

    # 3. Binomial log-likelihood (stable for extreme logits)
    logp += float(np.sum(-y * _softplus_vec(-mu) - (n - y) * _softplus_vec(mu)))
    if not _ISFINITE(logp):
        return float("-inf"), grad

    # 4. Analytical gradients
    theta = special.expit(mu)
    g_mu = y - n * theta

    # d/d(mu1): Beta prior + sum(g_mu)
    grad[0] = prior_a - (prior_a + prior_b) * _sigmoid_scalar(mu1) + float(np.sum(g_mu))

    # d/d(log_sigma) & d/d(z_raw)
    g_log_sigma = 1.0 - (sigma * sigma) * inv_sig_var
    if T > 1:
        # Reverse cumulative sum S[j] = sum_{t=j+1}^{T-1} g_mu[t]
        S = np.cumsum(g_mu[:0:-1])[::-1]
        grad[2 : 2 + (T - 1)] = -z_raw + S * d_eta_dz
        g_log_sigma += sigma * float(np.dot(S, d_eta_ds))
    grad[1] = g_log_sigma

    # d/d(beta)
    if K > 0 and X is not None and beta is not None:
        scale2 = prior_beta_scale * prior_beta_scale
        grad[2 + (T - 1) :] = (X.T @ g_mu) - (2.0 * beta) / (scale2 + beta * beta)

    if not np.all(np.isfinite(grad)):
        return float("-inf"), np.zeros(dim, dtype=np.float64)
    return logp, grad


def create_mixture_initial_values(
    y: np.ndarray,
    n: np.ndarray,
    chains: int,
    K: int = 0,
) -> list[np.ndarray]:
    """Exact port of `.asSSM_createMixtureInitialValues` returning unconstrained vectors `u`."""
    T = int(y.size)
    rate = (y.astype(np.float64) + 0.5) / (n.astype(np.float64) + 1.0)
    first_n = min(T, 3)
    first_rate = (float(np.sum(y[:first_n])) + 1.0) / (float(np.sum(n[:first_n])) + 2.0)

    sigmas = (0.08, 0.2, 0.5, 1.0)
    mults = (0.8, 1.0, 1.2, 1.0)
    slopes = (0.0, 0.35, 0.7, 1.0)
    logit_rate = np.log(rate / (1.0 - rate))

    inits: list[np.ndarray] = []
    for chain_idx in range(chains):
        i = chain_idx % 4
        sigma = sigmas[i]
        theta1 = min(0.99, max(0.001, first_rate * mults[i]))
        mu1 = math.log(theta1 / (1.0 - theta1))
        mu = mu1 + slopes[i] * (logit_rate - logit_rate[0])
        eta = np.diff(mu)

        if T > 1:
            abs_eta = np.abs(eta)
            broad_sd = math.hypot(sigma, _JUMP_EXTRA_SD)
            reg = math.log(1.0 - _JUMP_PROBABILITY) + stats.norm.logsf(abs_eta / sigma)
            brd = math.log(_JUMP_PROBABILITY) + stats.norm.logsf(abs_eta / broad_sd)
            hi = np.maximum(reg, brd)
            lo = np.minimum(reg, brd)
            log_tail = hi + np.log1p(np.exp(lo - hi))
            z_raw = np.sign(eta) * stats.norm.isf(np.exp(log_tail))
            z_raw = np.where(np.isfinite(z_raw), z_raw, 0.0)
        else:
            z_raw = np.empty(0, dtype=np.float64)

        parts = [np.array([mu1, math.log(sigma)], dtype=np.float64), z_raw]
        if K > 0:
            parts.append(np.zeros(K, dtype=np.float64))
        inits.append(np.concatenate(parts))
    return inits


# ---------------------------------------------------------------------------
# Adaptive Multinomial NUTS Sampler (Hoffman & Gelman 2014 + Betancourt 2017)
# ---------------------------------------------------------------------------


class _WelfordDiag:
    """Online Welford variance estimator for diagonal inverse mass matrix adaptation."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)

    def reset(self) -> None:
        self.n = 0
        self.mean.fill(0.0)
        self.m2.fill(0.0)

    def add(self, x: np.ndarray) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / float(self.n)
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def sample_variance(self) -> np.ndarray:
        if self.n < 2:
            return np.ones(self.dim, dtype=np.float64)
        raw = self.m2 / float(self.n - 1)
        # Stan's regularized diagonal covariance shrinkage toward 1e-3
        n_f = float(self.n)
        var = (n_f / (n_f + 5.0)) * raw + (5.0 / (n_f + 5.0)) * 1e-3
        return np.clip(var, 1e-5, 1e4)


def _warmup_windows(warmup: int) -> set[int]:
    """Stan's 3-stage warmup window end indices (1-based iteration indices)."""
    if warmup < 20:
        return set()
    init_buf = min(75, max(10, int(0.15 * warmup)))
    term_buf = min(50, max(10, int(0.10 * warmup)))
    if init_buf + term_buf >= warmup:
        return set()
    slow_end = warmup - term_buf
    ends: set[int] = set()
    cur = init_buf
    win = 25
    while cur < slow_end:
        nxt = cur + win
        if nxt + 2 * win > slow_end:
            ends.add(slow_end)
            break
        ends.add(nxt)
        cur = nxt
        win *= 2
    return ends


def _logsumexp2(a: float, b: float) -> float:
    if not _ISFINITE(a):
        return b
    if not _ISFINITE(b):
        return a
    if a >= b:
        return a + _LOG1P(_EXP(b - a))
    return b + _LOG1P(_EXP(a - b))


def _leapfrog(
    q: np.ndarray,
    p: np.ndarray,
    grad: np.ndarray,
    eps: float,
    inv_mass: np.ndarray,
    logp_grad_fn,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    p_half = p + 0.5 * eps * grad
    q_new = q + eps * (inv_mass * p_half)
    logp_new, grad_new = logp_grad_fn(q_new)
    p_new = p_half + 0.5 * eps * grad_new
    return q_new, p_new, logp_new, grad_new


def _find_reasonable_epsilon(
    q: np.ndarray,
    logp: float,
    grad: np.ndarray,
    inv_mass: np.ndarray,
    rng: np.random.Generator,
    logp_grad_fn,
) -> float:
    eps = 0.1
    sqrt_mass = 1.0 / np.sqrt(inv_mass)
    p = rng.normal(size=q.size) * sqrt_mass
    h0 = -logp + 0.5 * float(np.dot(p * p, inv_mass))
    _, p1, lp1, _ = _leapfrog(q, p, grad, eps, inv_mass, logp_grad_fn)
    h1 = -lp1 + 0.5 * float(np.dot(p1 * p1, inv_mass)) if _ISFINITE(lp1) else float("inf")
    log_acc = h0 - h1
    a = 1.0 if (math.isfinite(log_acc) and log_acc > -_LOG_2) else -1.0
    for _ in range(30):
        eps_next = eps * (2.0 if a > 0 else 0.5)
        if eps_next < 1e-6 or eps_next > 5.0:
            break
        _, pn, lpn, _ = _leapfrog(q, p, grad, eps_next, inv_mass, logp_grad_fn)
        hn = -lpn + 0.5 * float(np.dot(pn * pn, inv_mass)) if _ISFINITE(lpn) else float("inf")
        la = h0 - hn
        eps = eps_next
        if not math.isfinite(la):
            if a > 0:
                eps *= 0.5
                break
            continue
        if a * la <= -a * _LOG_2:
            break
    return float(min(max(eps, 1e-4), 1.0))


def _check_uturn(
    q_minus: np.ndarray,
    q_plus: np.ndarray,
    p_minus: np.ndarray,
    p_plus: np.ndarray,
    inv_mass: np.ndarray,
) -> bool:
    dq = q_plus - q_minus
    return (float(np.dot(dq, inv_mass * p_minus)) < 0.0) or (
        float(np.dot(dq, inv_mass * p_plus)) < 0.0
    )


def _build_tree(
    q: np.ndarray,
    p: np.ndarray,
    grad: np.ndarray,
    v: int,
    depth: int,
    eps: float,
    h0: float,
    inv_mass: np.ndarray,
    rng: np.random.Generator,
    logp_grad_fn,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    float,
    bool,
    bool,
    float,
    int,
]:
    if depth == 0:
        q1, p1, lp1, g1 = _leapfrog(q, p, grad, v * eps, inv_mass, logp_grad_fn)
        if _ISFINITE(lp1):
            h1 = -lp1 + 0.5 * float(np.dot(p1 * p1, inv_mass))
            dh = h1 - h0
            divergent = (not _ISFINITE(dh)) or (dh > 1000.0)
            log_w = -dh if not divergent else float("-inf")
            alpha = 1.0 if dh <= 0.0 else (_EXP(-dh) if dh < 700.0 else 0.0)
        else:
            divergent = True
            log_w = float("-inf")
            alpha = 0.0
        return (
            q1,
            p1,
            g1,
            q1,
            p1,
            g1,
            q1,
            lp1,
            g1,
            log_w,
            not divergent,
            divergent,
            alpha,
            1,
        )

    (
        qm,
        pm,
        gm,
        qp,
        pp,
        gp,
        q_prop,
        lp_prop,
        g_prop,
        log_w1,
        s1,
        div1,
        a1,
        na1,
    ) = _build_tree(q, p, grad, v, depth - 1, eps, h0, inv_mass, rng, logp_grad_fn)

    if s1:
        if v == -1:
            (
                qm,
                pm,
                gm,
                _,
                _,
                _,
                q_prop2,
                lp_prop2,
                g_prop2,
                log_w2,
                s2,
                div2,
                a2,
                na2,
            ) = _build_tree(qm, pm, gm, v, depth - 1, eps, h0, inv_mass, rng, logp_grad_fn)
        else:
            (
                _,
                _,
                _,
                qp,
                pp,
                gp,
                q_prop2,
                lp_prop2,
                g_prop2,
                log_w2,
                s2,
                div2,
                a2,
                na2,
            ) = _build_tree(qp, pp, gp, v, depth - 1, eps, h0, inv_mass, rng, logp_grad_fn)

        log_w_tot = _logsumexp2(log_w1, log_w2)
        if _ISFINITE(log_w2) and _ISFINITE(log_w_tot):
            if rng.random() < _EXP(log_w2 - log_w_tot):
                q_prop = q_prop2
                lp_prop = lp_prop2
                g_prop = g_prop2
        s_tot = s2 and (not _check_uturn(qm, qp, pm, pp, inv_mass))
        return (
            qm,
            pm,
            gm,
            qp,
            pp,
            gp,
            q_prop,
            lp_prop,
            g_prop,
            log_w_tot,
            s_tot,
            div1 or div2,
            a1 + a2,
            na1 + na2,
        )

    return (
        qm,
        pm,
        gm,
        qp,
        pp,
        gp,
        q_prop,
        lp_prop,
        g_prop,
        log_w1,
        False,
        div1,
        a1,
        na1,
    )


def _nuts_step(
    q: np.ndarray,
    logp: float,
    grad: np.ndarray,
    eps: float,
    inv_mass: np.ndarray,
    max_treedepth: int,
    rng: np.random.Generator,
    logp_grad_fn,
) -> tuple[np.ndarray, float, np.ndarray, float, int, bool, float]:
    """Single multinomial NUTS transition returning `(q, logp, grad, accept_stat, treedepth, divergent, energy)`."""
    sqrt_mass = 1.0 / np.sqrt(inv_mass)
    p0 = rng.normal(size=q.size) * sqrt_mass
    h0 = -logp + 0.5 * float(np.dot(p0 * p0, inv_mass))

    qm = q.copy()
    qp = q.copy()
    pm = p0.copy()
    pp = p0.copy()
    gm = grad.copy()
    gp = grad.copy()
    q_cur = q.copy()
    lp_cur = logp
    g_cur = grad.copy()

    log_w_sum = 0.0  # current point has weight exp(-(h0 - h0)) = 1
    depth = 0
    divergent = False
    alpha_sum = 0.0
    n_alpha = 0

    for j in range(max_treedepth):
        v = -1 if rng.random() < 0.5 else 1
        if v == -1:
            (
                qm,
                pm,
                gm,
                _,
                _,
                _,
                q_cand,
                lp_cand,
                g_cand,
                log_w_sub,
                s_sub,
                div_sub,
                a_sub,
                na_sub,
            ) = _build_tree(qm, pm, gm, v, j, eps, h0, inv_mass, rng, logp_grad_fn)
        else:
            (
                _,
                _,
                _,
                qp,
                pp,
                gp,
                q_cand,
                lp_cand,
                g_cand,
                log_w_sub,
                s_sub,
                div_sub,
                a_sub,
                na_sub,
            ) = _build_tree(qp, pp, gp, v, j, eps, h0, inv_mass, rng, logp_grad_fn)

        alpha_sum += a_sub
        n_alpha += na_sub
        if div_sub:
            divergent = True

        depth = j + 1
        if s_sub and _ISFINITE(log_w_sub):
            # Biased progressive sampling (Betancourt 2017): accept new subtree with min(1, w_sub / w_sum)
            log_prob_accept = log_w_sub - log_w_sum
            if log_prob_accept >= 0.0 or rng.random() < _EXP(log_prob_accept):
                q_cur = q_cand
                lp_cur = lp_cand
                g_cur = g_cand
        log_w_sum = _logsumexp2(log_w_sum, log_w_sub)

        if not s_sub or _check_uturn(qm, qp, pm, pp, inv_mass):
            break

    accept_stat = alpha_sum / float(n_alpha) if n_alpha > 0 else 0.0
    # Recompute kinetic energy at starting momentum (Stan records energy__ of the Hamiltonian trajectory)
    return q_cur, lp_cur, g_cur, accept_stat, depth, divergent, h0


def _try_sample_ssm_rust(
    y_arr: np.ndarray,
    n_arr: np.ndarray,
    s_arr: np.ndarray,
    prior_a: float,
    prior_b: float,
    prior_sigma_sd: float,
    *,
    X_arr: np.ndarray | None,
    prior_beta_scale: float,
    warmup: int,
    samples: int,
    chains: int,
    thin: int,
    seed: int,
    adapt_delta: float,
    max_treedepth: int,
) -> dict[str, Any] | None:
    """Fast parallel Rust `nuts-rs` backend via `jaspbayes_rs.sample_ssm_acceptance`."""
    try:
        import jaspbayes_rs as jb  # type: ignore[import-not-found]
    except ImportError:
        return None
    sample_fn = getattr(jb, "sample_ssm_acceptance", None)
    if sample_fn is None:
        return None

    T = int(y_arr.size)
    K = 0 if X_arr is None else int(X_arr.shape[1])
    x_flat = X_arr.ravel().tolist() if (X_arr is not None and K > 0) else None
    eff_seed = int(seed) & 0xFFFFFFFFFFFFFFFF

    py_ctx = contextvars.copy_context()
    cb_lock = threading.Lock()

    with jasp.progress("Sampling NUTS chains…", total=100.0, min_interval_s=0.15) as pbar:
        def _on_rust_progress(done: int, total: int, phase: str) -> bool:
            def _update() -> bool:
                jasp.check_cancelled()
                frac = min(1.0, max(0.0, float(done) / float(max(total, 1))))
                msg = f"{phase} ({done:,}/{total:,})" if done > 0 else phase
                pbar.set(100.0 * frac, message=msg)
                return True

            with cb_lock:
                return py_ctx.run(_update)

        raw = sample_fn(
            y_arr.tolist(),
            n_arr.tolist(),
            s_arr.tolist(),
            prior_a=float(prior_a),
            prior_b=float(prior_b),
            prior_sigma_sd=float(prior_sigma_sd),
            x_flat=x_flat,
            k=K,
            prior_beta_scale=float(prior_beta_scale),
            warmup=int(warmup),
            samples=int(samples),
            chains=int(chains),
            thin=int(thin),
            seed=eff_seed,
            adapt_delta=float(adapt_delta),
            max_treedepth=int(max_treedepth),
            progress_callback=_on_rust_progress,
        )

    n_retained = int(raw["draws_per_chain"])
    ch_list = raw["chain_outputs"]
    m = max(0, T - 1)

    mu1_draws = np.empty((n_retained, chains), dtype=np.float64)
    sigma_draws = np.empty((n_retained, chains), dtype=np.float64)
    z_raw_draws = np.empty((n_retained, chains, m), dtype=np.float64)
    beta_draws = np.empty((n_retained, chains, K), dtype=np.float64)
    theta_draws = np.empty((n_retained, chains, T), dtype=np.float64)
    y_pred_draws = np.empty((n_retained, chains), dtype=np.int64)
    jump_resp_draws = np.empty((n_retained, chains, m), dtype=np.float64)
    sampler_params: list[dict[str, np.ndarray]] = []

    for c_idx, cd in enumerate(ch_list):
        mu1_draws[:, c_idx] = np.asarray(cd["mu1"], dtype=np.float64)
        sigma_draws[:, c_idx] = np.asarray(cd["sigma_eta"], dtype=np.float64)
        if m > 0:
            z_raw_draws[:, c_idx, :] = np.asarray(cd["z_raw"], dtype=np.float64).reshape(n_retained, m)
            jump_resp_draws[:, c_idx, :] = np.asarray(
                cd["jump_responsibility"], dtype=np.float64
            ).reshape(n_retained, m)
        if K > 0:
            beta_draws[:, c_idx, :] = np.asarray(cd["beta_predictor"], dtype=np.float64).reshape(
                n_retained, K
            )
        theta_draws[:, c_idx, :] = np.asarray(cd["theta"], dtype=np.float64).reshape(n_retained, T)
        y_pred_draws[:, c_idx] = np.asarray(cd["y_pred"], dtype=np.int64)
        sampler_params.append(
            {
                "divergent__": np.asarray(cd["divergent__"], dtype=np.float64),
                "treedepth__": np.asarray(cd["treedepth__"], dtype=np.float64),
                "energy__": np.asarray(cd["energy__"], dtype=np.float64),
                "accept_stat__": np.asarray(cd["accept_stat__"], dtype=np.float64),
            }
        )

    sampled_params: dict[str, np.ndarray] = {
        "mu1": mu1_draws,
        "sigma_eta": sigma_draws,
    }
    for j in range(m):
        sampled_params[f"z_raw[{j + 1}]"] = z_raw_draws[:, :, j]
    for k_idx in range(K):
        sampled_params[f"beta_predictor[{k_idx + 1}]"] = beta_draws[:, :, k_idx]

    all_summary_params: dict[str, np.ndarray] = {}
    for t_idx in range(T):
        all_summary_params[f"theta[{t_idx + 1}]"] = theta_draws[:, :, t_idx]
    all_summary_params["sigma_eta"] = sigma_draws
    all_summary_params["y_pred"] = y_pred_draws.astype(np.float64)
    for k_idx in range(K):
        all_summary_params[f"beta_predictor[{k_idx + 1}]"] = beta_draws[:, :, k_idx]

    return {
        "T": T,
        "K": K,
        "chains": chains,
        "draws_per_chain": n_retained,
        "thin": thin,
        "max_treedepth": int(raw["max_treedepth"]),
        "sampled_params": sampled_params,
        "summary_params": all_summary_params,
        "theta": theta_draws.reshape(n_retained * chains, T),
        "sigma_eta": sigma_draws.reshape(n_retained * chains),
        "beta_predictor": beta_draws.reshape(n_retained * chains, K)
        if K > 0
        else np.empty((n_retained * chains, 0)),
        "y_pred": y_pred_draws.reshape(n_retained * chains),
        "jump_responsibility": jump_resp_draws.reshape(n_retained * chains, m),
        "sampler_params": sampler_params,
    }


def sample_ssm_nuts(
    y: np.ndarray,
    n: np.ndarray,
    s: np.ndarray,
    prior_a: float,
    prior_b: float,
    prior_sigma_sd: float,
    *,
    X: np.ndarray | None = None,
    prior_beta_scale: float = 0.707,
    warmup: int = 2000,
    samples: int = 5000,
    chains: int = 3,
    thin: int = 1,
    seed: int = 1,
    adapt_delta: float = 0.97,
    max_treedepth: int = 15,
    _force_python: bool = False,
) -> dict[str, Any]:
    """Run multi-chain adaptive NUTS for `simple.stan` (X=None) or `complex.stan` (X!=None).

    Uses the parallel pure-Rust `jaspbayes_rs.sample_ssm_acceptance` (`nuts-rs` + Rayon)
    kernel whenever available, falling back to the pure-Python NumPy/SciPy NUTS engine.
    """
    y_arr = np.asarray(y, dtype=np.int64)
    n_arr = np.asarray(n, dtype=np.int64)
    s_arr = np.asarray(s, dtype=np.int64)
    T = int(y_arr.size)
    K = 0 if X is None else int(X.shape[1])
    X_arr = None if X is None else np.asarray(X, dtype=np.float64)

    if not _force_python:
        rust_res = _try_sample_ssm_rust(
            y_arr,
            n_arr,
            s_arr,
            prior_a,
            prior_b,
            prior_sigma_sd,
            X_arr=X_arr,
            prior_beta_scale=prior_beta_scale,
            warmup=warmup,
            samples=samples,
            chains=chains,
            thin=thin,
            seed=seed,
            adapt_delta=adapt_delta,
            max_treedepth=max_treedepth,
        )
        if rust_res is not None:
            return rust_res

    y_f = y_arr.astype(np.float64)
    n_f = n_arr.astype(np.float64)
    eval_counter = [0]

    def logp_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        eval_counter[0] += 1
        if (eval_counter[0] & 31) == 0:
            jasp.check_cancelled()
        return ssm_log_prob_and_grad(
            u, y_f, n_f, prior_a, prior_b, prior_sigma_sd, X=X_arr, prior_beta_scale=prior_beta_scale
        )

    dim = 1 + 1 + (T - 1) + K
    inits = create_mixture_initial_values(y_arr, n_arr, chains, K=K)
    n_retained = (samples + thin - 1) // thin
    win_ends = _warmup_windows(warmup)

    # Storage: (n_retained, chains, ...)
    mu1_draws = np.empty((n_retained, chains), dtype=np.float64)
    sigma_draws = np.empty((n_retained, chains), dtype=np.float64)
    z_raw_draws = np.empty((n_retained, chains, max(0, T - 1)), dtype=np.float64)
    beta_draws = np.empty((n_retained, chains, K), dtype=np.float64)
    theta_draws = np.empty((n_retained, chains, T), dtype=np.float64)
    y_pred_draws = np.empty((n_retained, chains), dtype=np.int64)
    jump_resp_draws = np.empty((n_retained, chains, max(0, T - 1)), dtype=np.float64)

    sampler_params: list[dict[str, np.ndarray]] = []
    seed_seq = np.random.SeedSequence(int(seed))
    child_seeds = seed_seq.spawn(chains)

    rem_last = int(s_arr[-1] - n_arr[-1])
    y_last = int(y_arr[-1])

    total_py_iters = max(1, chains * (warmup + samples))
    with jasp.progress("Sampling NUTS chains…", total=float(total_py_iters), min_interval_s=0.2) as pbar:
        for c_idx in range(chains):
            rng = np.random.default_rng(child_seeds[c_idx])
            q = inits[c_idx].copy()
            logp, grad = logp_grad(q)
            if not _ISFINITE(logp):
                q = np.zeros(dim, dtype=np.float64)
                q[1] = math.log(0.2)
                logp, grad = logp_grad(q)

            inv_mass = np.ones(dim, dtype=np.float64)
            welford = _WelfordDiag(dim)

            # Dual averaging state (Hoffman & Gelman 2014)
            eps = _find_reasonable_epsilon(q, logp, grad, inv_mass, rng, logp_grad)
            mu_da = math.log(10.0 * eps)
            log_eps_bar = 0.0
            h_bar = 0.0
            gamma = 0.05
            t0 = 10.0
            kappa = 0.75
            da_m = 0

            init_buf = min(75, max(10, int(0.15 * warmup)))
            term_buf = min(50, max(10, int(0.10 * warmup)))
            slow_end = warmup - term_buf

            # Warmup phase
            for it in range(1, warmup + 1):
                jasp.check_cancelled()
                q, logp, grad, acc_stat, _, _, _ = _nuts_step(
                    q, logp, grad, eps, inv_mass, max_treedepth, rng, logp_grad
                )
                pbar.advance(1.0)
                da_m += 1
                w = 1.0 / (da_m + t0)
                h_bar = (1.0 - w) * h_bar + w * (adapt_delta - acc_stat)
                log_eps = mu_da - (math.sqrt(da_m) / gamma) * h_bar
                log_eps = min(max(log_eps, -12.0), 3.0)
                eps = math.exp(log_eps)
                m_k = da_m ** (-kappa)
                log_eps_bar = m_k * log_eps + (1.0 - m_k) * log_eps_bar

                if init_buf < it <= slow_end:
                    welford.add(q)
                    if it in win_ends:
                        inv_mass = welford.sample_variance()
                        welford.reset()
                        eps = _find_reasonable_epsilon(q, logp, grad, inv_mass, rng, logp_grad)
                        mu_da = math.log(10.0 * eps)
                        log_eps_bar = 0.0
                        h_bar = 0.0
                        da_m = 0

            eps_final = math.exp(log_eps_bar) if warmup > 0 else eps
            eps_final = float(min(max(eps_final, 1e-6), 2.0))

            # Sampling phase
            div_arr = np.empty(n_retained, dtype=np.float64)
            td_arr = np.empty(n_retained, dtype=np.float64)
            en_arr = np.empty(n_retained, dtype=np.float64)
            acc_arr = np.empty(n_retained, dtype=np.float64)

            save_idx = 0
            for it in range(samples):
                jasp.check_cancelled()
                q, logp, grad, acc_stat, td, div, energy = _nuts_step(
                    q, logp, grad, eps_final, inv_mass, max_treedepth, rng, logp_grad
                )
                pbar.advance(1.0)
                if it % thin != 0:
                    continue

                mu1_v = float(q[0])
                sig_v = math.exp(float(q[1]))
                z_v = q[2 : 2 + (T - 1)]
                mu1_draws[save_idx, c_idx] = mu1_v
                sigma_draws[save_idx, c_idx] = sig_v
                if T > 1:
                    z_raw_draws[save_idx, c_idx, :] = z_v
                    eta_v, _, _ = normal_mixture_transport(z_v, sig_v)
                    nu_v = np.empty(T, dtype=np.float64)
                    nu_v[0] = mu1_v
                    nu_v[1:] = mu1_v + np.cumsum(eta_v)
                    broad_sd = math.hypot(sig_v, _JUMP_EXTRA_SD)
                    l_broad = math.log(_JUMP_PROBABILITY) + stats.norm.logpdf(eta_v, 0.0, broad_sd)
                    l_reg = math.log(1.0 - _JUMP_PROBABILITY) + stats.norm.logpdf(eta_v, 0.0, sig_v)
                    mx = np.maximum(l_broad, l_reg)
                    lse = mx + np.log1p(np.exp(np.minimum(l_broad, l_reg) - mx))
                    jump_resp_draws[save_idx, c_idx, :] = np.exp(l_broad - lse)
                else:
                    nu_v = np.array([mu1_v], dtype=np.float64)

                if K > 0 and X_arr is not None:
                    b_v = q[2 + (T - 1) :]
                    beta_draws[save_idx, c_idx, :] = b_v
                    mu_v = nu_v + (X_arr @ b_v)
                else:
                    mu_v = nu_v

                th_v = special.expit(mu_v)
                theta_draws[save_idx, c_idx, :] = th_v
                if rem_last == 0:
                    y_pred_draws[save_idx, c_idx] = y_last
                else:
                    p_last = float(min(max(th_v[-1], 0.0), 1.0))
                    y_pred_draws[save_idx, c_idx] = y_last + int(rng.binomial(rem_last, p_last))

                div_arr[save_idx] = 1.0 if div else 0.0
                td_arr[save_idx] = float(td)
                en_arr[save_idx] = float(energy)
                acc_arr[save_idx] = float(acc_stat)
                save_idx += 1

            sampler_params.append(
                {
                    "divergent__": div_arr,
                    "treedepth__": td_arr,
                    "energy__": en_arr,
                    "accept_stat__": acc_arr,
                }
            )

    # Assemble parameter draws dict keyed by Stan name (shape: n_retained x chains)
    sampled_params: dict[str, np.ndarray] = {
        "mu1": mu1_draws,
        "sigma_eta": sigma_draws,
    }
    for j in range(T - 1):
        sampled_params[f"z_raw[{j + 1}]"] = z_raw_draws[:, :, j]
    for k in range(K):
        sampled_params[f"beta_predictor[{k + 1}]"] = beta_draws[:, :, k]

    all_summary_params: dict[str, np.ndarray] = {}
    for t in range(T):
        all_summary_params[f"theta[{t + 1}]"] = theta_draws[:, :, t]
    all_summary_params["sigma_eta"] = sigma_draws
    all_summary_params["y_pred"] = y_pred_draws.astype(np.float64)
    for k in range(K):
        all_summary_params[f"beta_predictor[{k + 1}]"] = beta_draws[:, :, k]

    return {
        "T": T,
        "K": K,
        "chains": chains,
        "draws_per_chain": n_retained,
        "thin": thin,
        "max_treedepth": max_treedepth,
        "sampled_params": sampled_params,
        "summary_params": all_summary_params,
        "theta": theta_draws.reshape(n_retained * chains, T),
        "sigma_eta": sigma_draws.reshape(n_retained * chains),
        "beta_predictor": beta_draws.reshape(n_retained * chains, K) if K > 0 else np.empty((n_retained * chains, 0)),
        "y_pred": y_pred_draws.reshape(n_retained * chains),
        "jump_responsibility": jump_resp_draws.reshape(n_retained * chains, max(0, T - 1)),
        "sampler_params": sampler_params,
    }


# ---------------------------------------------------------------------------
# RStan-compatible Convergence & Efficiency Diagnostics (Vehtari et al. 2021)
# ---------------------------------------------------------------------------


def _split_chains(x: np.ndarray) -> np.ndarray:
    """Split each chain (n x m) into two halves ((n//2) x (2*m))."""
    n, m = x.shape
    half = n // 2
    if half < 2:
        return x
    first = x[:half, :]
    second = x[n - half :, :]
    return np.concatenate([first, second], axis=1)


def _rank_normalize(x: np.ndarray) -> np.ndarray:
    """Blom's rank-normal score transformation across all draws."""
    flat = x.ravel()
    s = flat.size
    ranks = stats.rankdata(flat, method="average")
    z = stats.norm.ppf((ranks - 0.375) / (s + 0.25))
    return z.reshape(x.shape)


def _rhat_basic(x: np.ndarray) -> float:
    """Split R-hat on a 2D array (draws x chains) after splitting."""
    sc = _split_chains(x)
    n, m = sc.shape
    if n < 2 or m < 2:
        return float("nan")
    chain_means = np.mean(sc, axis=0)
    chain_vars = np.var(sc, axis=0, ddof=1)
    w = float(np.mean(chain_vars))
    b = float(n * np.var(chain_means, ddof=1))
    if w == 0.0 and b == 0.0:
        return float("nan")
    var_plus = ((n - 1.0) / n) * w + (1.0 / n) * b
    if w <= 0.0:
        return float("nan")
    return float(math.sqrt(var_plus / w))


def _autocov_fft(y: np.ndarray) -> np.ndarray:
    """Biased autocovariance of 1D zero-mean series via FFT (normalized by N)."""
    n = y.size
    nfft = 1 << (2 * n - 1).bit_length()
    fy = np.fft.rfft(y, n=nfft)
    ac = np.fft.irfft(fy * np.conjugate(fy), n=nfft)[:n]
    return ac / float(n)


def _ess_basic(x: np.ndarray) -> float:
    """Split-chain ESS via Geyer's initial positive sequence (Vehtari et al. 2021)."""
    sc = _split_chains(x)
    n, m = sc.shape
    if n < 3 or m < 1:
        return float("nan")
    chain_means = np.mean(sc, axis=0)
    chain_vars = np.var(sc, axis=0, ddof=1)
    w = float(np.mean(chain_vars))
    if not _ISFINITE(w) or w <= 0.0:
        return float("nan")

    # Compute mean autocovariance across split chains
    acov_sum = np.zeros(n, dtype=np.float64)
    for j in range(m):
        y = sc[:, j] - chain_means[j]
        acov_sum += _autocov_fft(y)
    mean_acov = acov_sum / float(m)

    if m > 1:
        b = float(n * np.var(chain_means, ddof=1))
        var_plus = ((n - 1.0) / n) * w + (1.0 / n) * b
    else:
        var_plus = w

    if var_plus <= 0.0:
        return float("nan")

    rho_hat = 1.0 - (w - mean_acov) / var_plus
    rho_hat[0] = 1.0

    # Geyer's initial positive sequence on consecutive pairs P_t = rho_{2t} + rho_{2t+1}
    max_pairs = (n - 1) // 2
    p_vals: list[float] = []
    for t in range(max_pairs):
        pt = float(rho_hat[2 * t] + rho_hat[2 * t + 1])
        if pt <= 0.0:
            break
        if p_vals and pt > p_vals[-1]:
            pt = p_vals[-1]
        p_vals.append(pt)

    tau = -1.0 + 2.0 * sum(p_vals)
    if not _ISFINITE(tau) or tau <= 0.0:
        tau = 1.0
    ess = (n * m) / tau
    # Cap at reasonable upper bound as in Stan (n * m * log10(n * m))
    return float(min(ess, n * m * max(1.0, math.log10(max(10, n * m)))))


def compute_rank_rhat(x: np.ndarray) -> float:
    """Rank-normalized split R-hat = max(Rhat(rank_norm(x)), Rhat(rank_norm(|x - med|)))."""
    if x.shape[1] < 2 or x.shape[0] < 6:
        return float("nan")
    z = _rank_normalize(x)
    r_bulk = _rhat_basic(z)
    folded = np.abs(x - float(np.median(x)))
    r_tail = _rhat_basic(_rank_normalize(folded))
    if not (_ISFINITE(r_bulk) and _ISFINITE(r_tail)):
        return float("nan")
    return float(max(r_bulk, r_tail))


def compute_ess_bulk(x: np.ndarray) -> float:
    if x.shape[0] < 6:
        return float("nan")
    return _ess_basic(_rank_normalize(x))


def compute_ess_tail(x: np.ndarray) -> float:
    if x.shape[0] < 6:
        return float("nan")
    q05, q95 = np.quantile(x, [0.05, 0.95])
    i05 = (x <= q05).astype(np.float64)
    i95 = (x <= q95).astype(np.float64)
    e05 = _ess_basic(i05)
    e95 = _ess_basic(i95)
    vals = [v for v in (e05, e95) if _ISFINITE(v)]
    return float(min(vals)) if vals else float("nan")


def compute_ssm_diagnostics(
    sampled_params: dict[str, np.ndarray],
    sampler_params: Sequence[dict[str, np.ndarray]],
    max_treedepth: int,
    thin: int = 1,
    expected_chains: int | None = None,
) -> dict[str, Any]:
    """Exact port of `.asSSM_computeDiagnostics`."""
    if not sampled_params:
        raise ValueError("No sampled parameters found for diagnostics.")
    first = next(iter(sampled_params.values()))
    n_draws, chains = first.shape
    exp_chains = chains if expected_chains is None else int(expected_chains)

    param_rows: list[dict[str, Any]] = []
    for pname, x in sampled_params.items():
        nonfinite = bool(np.any(~np.isfinite(x)))
        const_chain = False
        rhat = float("nan")
        ess_b = float("nan")
        ess_t = float("nan")
        if n_draws >= 6 and not nonfinite:
            const_chain = any(bool(np.all(x[:, j] == x[0, j])) for j in range(chains))
            if not const_chain:
                if chains > 1:
                    rhat = compute_rank_rhat(x)
                ess_b = compute_ess_bulk(x)
                ess_t = compute_ess_tail(x)
        param_rows.append(
            {
                "parameter": pname,
                "rhat": rhat,
                "ess_bulk": ess_b,
                "ess_tail": ess_t,
                "constant_chain": const_chain,
                "nonfinite_draws": nonfinite,
            }
        )

    sampler_rows: list[dict[str, Any]] = []
    for j in range(chains):
        entry: dict[str, Any] = {
            "chain": j + 1,
            "draws": None,
            "divergences": None,
            "treedepth_hits": None,
            "bfmi": float("nan"),
        }
        if j < len(sampler_params):
            sp = sampler_params[j]
            divs = sp.get("divergent__")
            tds = sp.get("treedepth__")
            ens = sp.get("energy__")
            if divs is not None and len(divs) == n_draws and n_draws > 0:
                entry["draws"] = int(n_draws)
                if np.all(np.isfinite(divs)):
                    entry["divergences"] = int(np.sum(divs != 0))
            if tds is not None and len(tds) == n_draws and n_draws > 0:
                entry["draws"] = int(n_draws)
                if np.all(np.isfinite(tds)):
                    entry["treedepth_hits"] = int(np.sum(tds >= max_treedepth))
            if thin == 1 and n_draws >= 6 and ens is not None and len(ens) == n_draws:
                if np.all(np.isfinite(ens)):
                    v = float(np.var(ens, ddof=1))
                    if v > 0.0:
                        entry["bfmi"] = float(np.mean(np.diff(ens) ** 2) / v)
        sampler_rows.append(entry)

    return {
        "chains": int(chains),
        "expected_chains": int(exp_chains),
        "draws_per_chain": int(n_draws),
        "thin": int(thin),
        "max_treedepth": int(max_treedepth),
        "parameters": param_rows,
        "sampler": sampler_rows,
    }


def compute_raw_parameter_summary(summary_params: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Compute traditional raw-draw mean, sd, ESS (n_eff), and split R-hat for overview table."""
    out: dict[str, dict[str, float]] = {}
    for pname, x in summary_params.items():
        flat = x.ravel()
        mean_v = float(np.mean(flat))
        sd_v = float(np.std(flat, ddof=1)) if flat.size > 1 else float("nan")
        n_draws, chains = x.shape
        const = bool(np.all(flat == flat[0])) if flat.size > 0 else True
        if const or not np.all(np.isfinite(x)) or n_draws < 6:
            ess_v = float("nan")
            rhat_v = float("nan")
        else:
            ess_v = _ess_basic(x)
            rhat_v = _rhat_basic(x) if chains > 1 else float("nan")
        out[pname] = {"mean": mean_v, "sd": sd_v, "n_eff": ess_v, "Rhat": rhat_v}
    return out


def create_diagnostic_messages(diagnostics: dict[str, Any] | None) -> list[str]:
    """Exact warning rules matching `.asSSM_createDiagnosticMessages`."""
    if diagnostics is None:
        return [
            "Computational diagnostics are unavailable for this cached fit. "
            "Refit the analysis before relying on its decisions."
        ]
    if diagnostics.get("error"):
        return [
            "Computational diagnostics could not be calculated. The posterior draws are retained, "
            "but computational reliability has not been assessed. Refit the analysis and inspect the sampler output."
        ]

    d = diagnostics
    params = d["parameters"]
    sampler = d["sampler"]
    msgs: list[str] = []

    if d["chains"] != d["expected_chains"]:
        msgs.append(
            f"Only {d['chains']} of {d['expected_chains']} requested chains are available. "
            "Inspect the sampler output for failed chains and refit before relying on the results."
        )
    if d["thin"] > 1:
        msgs.append(
            "Thinning is enabled. Divergence and treedepth counts cover only retained transitions, "
            "so other events may be missed; E-BFMI is unavailable. Rerun with Thinning = 1 for complete sampler checks."
        )
    if any(s["divergences"] is None or s["treedepth_hits"] is None for s in sampler):
        msgs.append(
            "Sampler diagnostics are unavailable for one or more chains. Missing checks are not evidence of "
            "successful sampling; refit and inspect the sampler output."
        )
    tot_div = sum(s["divergences"] for s in sampler if s["divergences"] is not None)
    if tot_div > 0:
        msgs.append(
            f"Detected {tot_div} divergent transitions in the available retained post-warmup records. "
            "Estimates may be biased. Review the model, priors and sampler settings before relying on the results; "
            "increasing Adapt delta may help. No divergent draws were removed."
        )
    tot_td = sum(s["treedepth_hits"] for s in sampler if s["treedepth_hits"] is not None)
    if tot_td > 0:
        msgs.append(
            f"The maximum treedepth was reached in {tot_td} retained post-warmup iterations. "
            "This can reduce sampling efficiency. Inspect mixing and the model before considering a higher treedepth limit."
        )
    if d["chains"] < 2:
        msgs.append(
            "Only one chain was run, so between-chain mixing cannot be assessed and automatic R-hat is unavailable. "
            "Run multiple chains, preferably at least four."
        )
    if d["draws_per_chain"] < 6:
        msgs.append(
            "Fewer than six post-warmup draws per chain are available. R-hat, effective sample sizes and E-BFMI "
            "cannot be assessed reliably. Increase the number of retained samples."
        )

    const_params = [p["parameter"] for p in params if p["constant_chain"]]
    if const_params:
        msgs.append(
            f"At least one chain is constant for {len(const_params)} sampled parameter(s), including {const_params[0]}. "
            "Mixing and effective sample sizes are unavailable for these parameters. Inspect the chains and refit before relying on the results."
        )
    if any(p["nonfinite_draws"] for p in params):
        msgs.append(
            "Non-finite draws occur in sampled parameters. Their mixing and effective sample sizes are unavailable; "
            "investigate the model and sampler output before using the results."
        )

    if d["chains"] > 1 and d["draws_per_chain"] >= 6:
        finite_rhats = [(p["rhat"], p["parameter"]) for p in params if _ISFINITE(p["rhat"])]
        if any(r >= 1.01 for r, _ in finite_rhats):
            max_r, max_name = max(finite_rhats, key=lambda t: t[0])
            msgs.append(
                f"The maximum rank-normalized split R-hat is {max_r:.3f} ({max_name}), at or above 1.01. "
                "The chains may not have mixed. Inspect their traces, run longer chains, and review the model if the problem persists."
            )
        if any(not _ISFINITE(p["rhat"]) for p in params) and not (const_params or any(p["nonfinite_draws"] for p in params)):
            msgs.append(
                "R-hat is unavailable for one or more sampled parameters. Inspect the chains and refit; "
                "this is not a successful mixing check."
            )

    if d["draws_per_chain"] >= 6:
        thresh = 100 * d["chains"]
        if any(
            (_ISFINITE(p["ess_bulk"]) and p["ess_bulk"] < thresh)
            or (_ISFINITE(p["ess_tail"]) and p["ess_tail"] < thresh)
            for p in params
        ):
            msgs.append(
                f"Bulk or tail effective sample size is below {thresh} (100 times the number of chains) for one or more "
                "sampled parameters. Monte Carlo estimates may be imprecise. If the chains mix well, increase the number "
                "of retained samples; otherwise investigate mixing first."
            )
        if any(
            (not _ISFINITE(p["ess_bulk"])) or (not _ISFINITE(p["ess_tail"])) for p in params
        ) and not (const_params or any(p["nonfinite_draws"] for p in params)):
            msgs.append(
                "Bulk or tail effective sample size is unavailable for one or more sampled parameters. "
                "Inspect the chains and obtain more usable draws before relying on the results."
            )

    if d["thin"] == 1 and d["draws_per_chain"] >= 6:
        low_bfmi = [str(s["chain"]) for s in sampler if _ISFINITE(s["bfmi"]) and s["bfmi"] < 0.3]
        if low_bfmi:
            msgs.append(
                f"E-BFMI is below 0.3 in chain(s) {', '.join(low_bfmi)}, indicating poor exploration of the energy "
                "distribution. Review the model and priors and consider longer warmup before relying on the results."
            )
        if any(not _ISFINITE(s["bfmi"]) for s in sampler):
            msgs.append(
                "E-BFMI is unavailable for one or more chains because their energy diagnostics are missing, "
                "non-finite or constant. Refit with usable energy diagnostics; missing values are not a successful check."
            )

    return msgs


def create_diagnostic_markdown(diagnostics: dict[str, Any] | None, *, details: bool = True) -> str:
    """Format diagnostic summary & warnings as clean Markdown."""
    msgs = create_diagnostic_messages(diagnostics)
    lines: list[str] = []
    if msgs:
        lines.append("**Sampling requires attention.**\n")
        for m in msgs:
            lines.append(f"- {m}")
    else:
        lines.append("No diagnostic thresholds were exceeded. These checks do not prove convergence.")

    if not details or diagnostics is None or diagnostics.get("error"):
        return "\n".join(lines)

    d = diagnostics
    params = d["parameters"]
    sampler = d["sampler"]

    def _fmt_num(val: float, digits: int = 3) -> str:
        return "Unavailable" if not _ISFINITE(val) else f"{val:.{digits}f}"

    def _extreme(vals: list[float], fn) -> float:
        if not vals or any(not _ISFINITE(v) for v in vals):
            return float("nan")
        return float(fn(vals))

    def _sum_counts(key: str) -> str:
        vals = [s[key] for s in sampler]
        if any(v is None for v in vals):
            return "Unavailable"
        return str(sum(int(v) for v in vals))

    max_rhat = _extreme([p["rhat"] for p in params], max)
    min_ess_b = _extreme([p["ess_bulk"] for p in params], min)
    min_ess_t = _extreme([p["ess_tail"] for p in params], min)
    bfmi_str = "; ".join(f"chain {s['chain']}: {_fmt_num(s['bfmi'], 3)}" for s in sampler)

    lines.append("")
    lines.append(
        f"Retained post-warmup draws: {d['draws_per_chain']} per chain across {d['chains']} chain(s). "
        "All retained draws are used, including those associated with divergences."
    )
    lines.append(
        f"Divergences: {_sum_counts('divergences')}; maximum treedepth hits: "
        f"{_sum_counts('treedepth_hits')} (limit {d['max_treedepth']})."
    )
    lines.append(
        f"Across all sampled parameters: maximum rank-normalized split R-hat = {_fmt_num(max_rhat, 3)}; "
        f"minimum bulk ESS = {_fmt_num(min_ess_b, 0)}; minimum tail ESS = {_fmt_num(min_ess_t, 0)}."
    )
    lines.append(f"E-BFMI ({bfmi_str}).")
    return "\n".join(lines)
