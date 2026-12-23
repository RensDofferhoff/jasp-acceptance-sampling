"""Bayesian State-Space Sampling (`BayesianSSMforAS`) matching Classic JASP `bayesianSSMforAS.R`."""

from __future__ import annotations

import math
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator, model_validator

import jasp
import jasp_graphs as jg

from ._common import (
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_str,
    coerce_str_list,
    make_footnotes,
    safe_domain,
    unwrap_dict,
)
from ._ssm_engine import (
    compute_raw_parameter_summary,
    compute_ssm_diagnostics,
    create_diagnostic_markdown,
    create_diagnostic_messages,
    sample_ssm_nuts,
)

_INT32_MAX = 2_147_483_647
_EPS = float(np.finfo(np.float64).eps)


class BayesianSSMforASOptions(jasp.OptionsModel):
    # Variable assignments
    defectCount: str = ""
    sampleSize: str = ""
    lotSize: str = ""
    lotNumber: str = ""
    covariates: list[str] = Field(default_factory=list)

    # Quality levels & decision rule
    settingsAcceptableQualityLevel: float = 0.05
    settingsRejectableQualityLevel: float = 0.10
    settingsAcceptanceThreshold: float = 0.10
    settingsRejectionThreshold: float = 0.05

    # Plots
    plotStateTimeSeries: bool = True
    plotPosteriorPredictive: bool = True
    plotLatestDefectRate: bool = False
    plotPredictorCoefficient: bool = False

    # Model priors
    modelInitialBaselineAlpha: float = 1.0
    modelInitialBaselineBeta: float = 1.0
    modelInnovationPriorScale: float = 1.0
    modelPredictorCauchyScale: float = 0.707

    # MCMC Diagnostics
    mcmcDiagnosticReport: bool = False
    mcmcDiagnosticOverviewTable: bool = False
    mcmcDiagnosticOverviewTheta: bool = False
    mcmcDiagnosticOverviewSigma: bool = False
    mcmcDiagnosticOverviewPrediction: bool = False
    mcmcDiagnosticOverviewBeta: bool = False

    # Advanced MCMC
    advancedMcmcBurnin: int = 2000
    advancedMcmcSamples: int = 5000
    advancedMcmcChains: int = 3
    advancedMcmcThinning: int = 1
    advancedMcmcSeed: int = 1
    advancedMcmcAdaptDelta: float = 0.97
    advancedMcmcMaxTreeDepth: int = 15

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        return unwrap_dict(data)

    @field_validator("defectCount", "sampleSize", "lotSize", "lotNumber", mode="before")
    @classmethod
    def _v_col(cls, v: Any) -> str:
        return coerce_str(v, "")

    @field_validator("covariates", mode="before")
    @classmethod
    def _v_covs(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "settingsAcceptableQualityLevel",
        "settingsRejectableQualityLevel",
        "settingsAcceptanceThreshold",
        "settingsRejectionThreshold",
        "modelInitialBaselineAlpha",
        "modelInitialBaselineBeta",
        "modelInnovationPriorScale",
        "modelPredictorCauchyScale",
        "advancedMcmcAdaptDelta",
        mode="before",
    )
    @classmethod
    def _v_float(cls, v: Any) -> float:
        return coerce_float(v)

    @field_validator(
        "advancedMcmcBurnin",
        "advancedMcmcSamples",
        "advancedMcmcChains",
        "advancedMcmcThinning",
        "advancedMcmcSeed",
        "advancedMcmcMaxTreeDepth",
        mode="before",
    )
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return coerce_int(v)

    @field_validator(
        "plotStateTimeSeries",
        "plotPosteriorPredictive",
        "plotLatestDefectRate",
        "plotPredictorCoefficient",
        "mcmcDiagnosticReport",
        "mcmcDiagnosticOverviewTable",
        "mcmcDiagnosticOverviewTheta",
        "mcmcDiagnosticOverviewSigma",
        "mcmcDiagnosticOverviewPrediction",
        "mcmcDiagnosticOverviewBeta",
        mode="before",
    )
    @classmethod
    def _v_bool(cls, v: Any) -> bool:
        return coerce_bool(v)


# ---------------------------------------------------------------------------
# Data extraction, validation & PMF helpers
# ---------------------------------------------------------------------------


def _series_to_float_array(series: pl.Series, *, allow_ordinal_numeric_labels: bool = False) -> tuple[np.ndarray | None, str | None]:
    """Convert a Polars series to float64, handling nulls and numeric-labeled Ordinal columns."""
    if series.null_count() > 0:
        return None, "missing"
    dtype = series.dtype
    if dtype.is_numeric():
        arr = series.cast(pl.Float64).to_numpy().astype(np.float64)
        if np.any(~np.isfinite(arr)):
            return None, "missing"
        return arr, None
    if allow_ordinal_numeric_labels:
        vals: list[float] = []
        for item in series.to_list():
            if item is None:
                return None, "missing"
            try:
                fv = float(str(item).strip())
            except Exception:
                return None, "non_numeric"
            if not math.isfinite(fv):
                return None, "missing"
            vals.append(fv)
        return np.asarray(vals, dtype=np.float64), None
    return None, "non_numeric"


def _validate_and_prepare_ssm_data(
    sub_view: jasp.Dataset,
    defect_col: str,
    sample_col: str,
    lot_size_col: str,
    lot_num_col: str,
    cov_cols: Sequence[str],
) -> dict[str, Any]:
    df = sub_view.to_polars()
    if df.height == 0:
        return {"error": "The dataset is empty."}

    required = [defect_col, sample_col, lot_size_col, lot_num_col, *cov_cols]
    missing_cols = [sub_view.display_name(c) for c in required if c not in df.columns]
    if missing_cols:
        return {"error": f"The following assigned variables are missing from the dataset: {', '.join(missing_cols)}."}

    def _check_num(
        col: str,
        label: str,
        *,
        whole: bool = False,
        nonneg: bool = False,
        allow_ord: bool = False,
    ) -> tuple[np.ndarray | None, str | None]:
        arr, kind = _series_to_float_array(df[col], allow_ordinal_numeric_labels=allow_ord)
        if kind == "non_numeric":
            return None, f"{label} must contain numeric values."
        if kind == "missing" or arr is None:
            return None, f"{label} cannot contain missing or non-finite values."
        if whole and np.any(arr != np.floor(arr)):
            return None, f"{label} must contain whole numbers only."
        if nonneg and np.any(arr < 0.0):
            return None, f"{label} cannot contain negative values."
        if whole and np.any(arr >= _INT32_MAX):
            return None, f"{label} must be smaller than {_INT32_MAX} for this analysis."
        return arr, None

    y_arr, err = _check_num(defect_col, "Defect Count", whole=True, nonneg=True)
    if err:
        return {"error": err}
    n_arr, err = _check_num(sample_col, "Sample Size", whole=True, nonneg=True)
    if err:
        return {"error": err}
    s_arr, err = _check_num(lot_size_col, "Lot Size", whole=True, nonneg=True)
    if err:
        return {"error": err}
    t_arr, err = _check_num(lot_num_col, "Lot Number", allow_ord=True)
    if err:
        return {"error": err}

    assert y_arr is not None and n_arr is not None and s_arr is not None and t_arr is not None

    if np.unique(t_arr).size != t_arr.size:
        return {
            "error": (
                "Each lot number must occur only once. When inspecting more items from an existing lot, "
                "update that lot's sample size and defect count instead of adding another row."
            )
        }

    # Sort all arrays by Lot Number ascending
    order = np.argsort(t_arr, kind="mergesort")
    y_sorted = y_arr[order].astype(np.int64)
    n_sorted = n_arr[order].astype(np.int64)
    s_sorted = s_arr[order].astype(np.int64)
    t_sorted = t_arr[order]

    cov_list = list(cov_cols)
    cov_labels = [sub_view.display_name(c) for c in cov_list]
    X_std: np.ndarray | None = None
    if cov_list:
        if len(set(cov_list)) != len(cov_list):
            return {"error": "Assign each covariate only once."}
        if df.height < 2:
            return {"error": "At least two lots with varying predictor values are required when using the predictor model."}
        raw_cols: list[np.ndarray] = []
        for col, lbl in zip(cov_list, cov_labels):
            arr, err = _check_num(col, f"Covariate {lbl}")
            if err:
                return {"error": err}
            assert arr is not None
            arr_s = arr[order]
            if np.unique(arr_s).size < 2:
                return {"error": f"Covariate {lbl} must vary across lots."}
            sd_val = float(np.std(arr_s, ddof=1))
            if not math.isfinite(sd_val) or sd_val <= 0.0:
                return {"error": f"Covariate {lbl} cannot be standardized numerically. Rescale its values and try again."}
            raw_cols.append((arr_s - float(np.mean(arr_s))) / sd_val)

        X_std = np.column_stack(raw_cols)
        if not np.all(np.isfinite(X_std)):
            return {"error": "The covariates cannot be standardized numerically. Rescale their values and try again."}
        design_with_intercept = np.column_stack([np.ones(X_std.shape[0], dtype=np.float64), X_std])
        rank = int(np.linalg.matrix_rank(design_with_intercept, tol=1e-10))
        if rank < len(cov_list) + 1:
            return {
                "error": (
                    "The covariates are linearly dependent (for example, one is a rescaled or shifted copy of another), "
                    "or there are too few lots to distinguish their effects. Remove redundant covariates or add lots "
                    "with distinct covariate values."
                )
            }

    if np.any(y_sorted > n_sorted):
        return {"error": "Observed defects cannot exceed the sample size for any lot."}
    if np.any(n_sorted > s_sorted):
        return {"error": "Sample size cannot exceed the lot size for any lot."}

    return {
        "error": None,
        "y": y_sorted,
        "n": n_sorted,
        "s": s_sorted,
        "t": t_sorted,
        "X": X_std,
        "cov_labels": cov_labels,
    }


def compute_ssm_count_limit(proportion: float, lot_size: int) -> float:
    """Exact port of `.asSSM_computeCountLimit` (snaps ulp noise near integers, keeps fractional limits)."""
    limit = proportion * float(lot_size)
    int_limit = round(limit)
    tol = 2.0 * _EPS * abs(limit)
    return float(int_limit) if abs(limit - int_limit) <= tol else limit


def compute_predictive_pmf(
    predictive_draws: np.ndarray,
    s_last: int,
    n_last: int,
    y_last: int,
) -> tuple[np.ndarray, np.ndarray]:
    if y_last > n_last or n_last > s_last or s_last < 0 or n_last < 0 or y_last < 0:
        raise ValueError(
            "Invalid lot counts for the predictive distribution. Check the lot size, inspected count and observed defects."
        )
    draws = np.asarray(predictive_draws, dtype=np.float64)
    if draws.size == 0:
        raise ValueError(
            "No posterior predictive draws are available. Check the sampler output and MCMC settings, then refit."
        )
    if np.any(~np.isfinite(draws)):
        raise ValueError("Posterior predictive draws contain missing or non-finite values.")
    if np.any(draws != np.floor(draws)):
        raise ValueError("Posterior predictive defect counts must be whole numbers.")
    max_possible = y_last + (s_last - n_last)
    if np.any((draws < y_last) | (draws > max_possible)):
        raise ValueError("Posterior predictive defect counts fall outside the possible total given the inspected items.")
    ints = draws.astype(np.int64)
    support, counts = np.unique(ints, return_counts=True)
    probs = counts.astype(np.float64) / float(ints.size)
    return support, probs


def compute_pmf_median(support: np.ndarray, probs: np.ndarray) -> int:
    cdf = np.cumsum(probs)
    idx = int(np.searchsorted(cdf, 0.5, side="left"))
    idx = min(idx, int(support.size) - 1)
    return int(support[idx])


# ---------------------------------------------------------------------------
# Granular CAS step for MCMC sampling
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _fit_ssm_mcmc_step(
    y_tuple: tuple[int, ...],
    n_tuple: tuple[int, ...],
    s_tuple: tuple[int, ...],
    X_flat: tuple[float, ...] | None,
    K: int,
    prior_a: float,
    prior_b: float,
    prior_sigma_sd: float,
    prior_beta_scale: float,
    burnin: int,
    samples: int,
    chains: int,
    thinning: int,
    seed: int,
    adapt_delta: float,
    max_treedepth: int,
) -> dict[str, Any]:
    T = len(y_tuple)
    y_arr = np.asarray(y_tuple, dtype=np.int64)
    n_arr = np.asarray(n_tuple, dtype=np.int64)
    s_arr = np.asarray(s_tuple, dtype=np.int64)
    X_arr = np.asarray(X_flat, dtype=np.float64).reshape(T, K) if (X_flat is not None and K > 0) else None

    fit = sample_ssm_nuts(
        y_arr,
        n_arr,
        s_arr,
        prior_a,
        prior_b,
        prior_sigma_sd,
        X=X_arr,
        prior_beta_scale=prior_beta_scale,
        warmup=burnin,
        samples=samples,
        chains=chains,
        thin=thinning,
        seed=seed,
        adapt_delta=adapt_delta,
        max_treedepth=max_treedepth,
    )
    diagnostics = compute_ssm_diagnostics(
        fit["sampled_params"],
        fit["sampler_params"],
        max_treedepth=max_treedepth,
        thin=thinning,
        expected_chains=chains,
    )
    raw_summary = compute_raw_parameter_summary(fit["summary_params"])

    theta = fit["theta"]
    theta_pct = theta * 100.0
    beta = fit["beta_predictor"]

    return {
        "T": T,
        "K": K,
        "theta_mean_pct": np.mean(theta_pct, axis=0).tolist(),
        "theta_lo_pct": np.quantile(theta_pct, 0.025, axis=0).tolist(),
        "theta_hi_pct": np.quantile(theta_pct, 0.975, axis=0).tolist(),
        "theta_last_pct": theta_pct[:, -1].tolist(),
        "y_pred": fit["y_pred"].tolist(),
        "beta_draws": beta.tolist() if K > 0 else [],
        "diagnostics": diagnostics,
        "raw_summary": raw_summary,
    }


# ---------------------------------------------------------------------------
# Theme-free Vega-Lite v6 Plots
# ---------------------------------------------------------------------------


def _build_state_trajectory_plot(
    lot_nums: np.ndarray,
    mean_pct: Sequence[float],
    lo_pct: Sequence[float],
    hi_pct: Sequence[float],
) -> alt.LayerChart:
    df = pl.DataFrame(
        {
            "lot": lot_nums.tolist(),
            "mean": list(mean_pct),
            "lower": list(lo_pct),
            "upper": list(hi_pct),
        }
    )
    x_dom = safe_domain(lot_nums.tolist(), min_span=1.0)
    y_all = list(lo_pct) + list(hi_pct) + list(mean_pct)
    y_dom = [0.0, 1.0] if all(v == 0.0 for v in y_all) else safe_domain(y_all, min_span=1e-4, pad_zero=True)

    x_enc = alt.X("lot:Q", title="Lot", scale=alt.Scale(domain=x_dom, nice=True))
    y_enc = alt.Y("mean:Q", title="Defect Rate (%)", scale=alt.Scale(domain=y_dom, nice=True))

    if len(lot_nums) == 1:
        err_bar = (
            alt.Chart(df)
            .mark_rule(strokeWidth=2.0, opacity=0.7, clip=True)
            .encode(
                x=x_enc,
                y=alt.Y("lower:Q", title="Defect Rate (%)"),
                y2=alt.Y2("upper:Q"),
            )
        )
        pt = (
            alt.Chart(df)
            .mark_point(filled=True, size=60, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                tooltip=[
                    alt.Tooltip("lot:Q", title="Lot"),
                    alt.Tooltip("mean:Q", title="Mean (%)", format=".2f"),
                    alt.Tooltip("lower:Q", title="2.5% (%)", format=".2f"),
                    alt.Tooltip("upper:Q", title="97.5% (%)", format=".2f"),
                ],
            )
        )
        return alt.layer(err_bar, pt)

    ribbon = (
        alt.Chart(df)
        .mark_area(opacity=0.35, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("lower:Q", title="Defect Rate (%)"),
            y2=alt.Y2("upper:Q"),
        )
    )
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("lot:Q", title="Lot"),
                alt.Tooltip("mean:Q", title="Mean (%)", format=".2f"),
                alt.Tooltip("lower:Q", title="2.5% (%)", format=".2f"),
                alt.Tooltip("upper:Q", title="97.5% (%)", format=".2f"),
            ],
        )
    )
    return alt.layer(ribbon, line)


def _build_ssm_predictive_plot(
    y_pred: np.ndarray,
    support: np.ndarray,
    probs: np.ndarray,
    aql_limit: float,
    rql_limit: float,
) -> alt.LayerChart:
    q001, q999 = np.quantile(y_pred, [0.001, 0.999])
    x_min = max(0, int(math.floor(min(float(q001), aql_limit, rql_limit))))
    x_max = int(math.ceil(max(float(q999), aql_limit, rql_limit)))
    if x_max <= x_min:
        x_max = x_min + 1

    # Group whole counts into equal-width integer bins (max ~30 bins), never renormalizing displayed bars
    count_span = x_max - x_min + 1
    bin_width = max(1, int(math.ceil(count_span / 30.0)))
    n_bins = max(1, int(math.ceil(count_span / float(bin_width))))
    edges = (float(x_min) - 0.5) + np.arange(n_bins + 1, dtype=np.float64) * float(bin_width)

    bin_probs = np.zeros(n_bins, dtype=np.float64)
    in_range = (support >= x_min) & (support <= x_max)
    sup_in = support[in_range]
    pr_in = probs[in_range]
    if sup_in.size == 0:
        sup_in = support
        pr_in = probs
    for d_val, p_val in zip(sup_in.tolist(), pr_in.tolist()):
        b_idx = int(math.floor((float(d_val) - edges[0]) / float(bin_width)))
        if 0 <= b_idx < n_bins:
            bin_probs[b_idx] += float(p_val)

    df = pl.DataFrame(
        {
            "x_start": edges[:-1].tolist(),
            "x_end": edges[1:].tolist(),
            "prob": bin_probs.tolist(),
        }
    )
    x_dom = [float(min(edges[0], aql_limit, rql_limit)), float(max(edges[-1], aql_limit, rql_limit))]
    y_max = float(np.max(bin_probs)) if bin_probs.size else 1.0
    if not math.isfinite(y_max) or y_max <= 0.0:
        y_max = 1.0
    y_dom = [0.0, y_max * 1.12]

    bars = (
        alt.Chart(df)
        .mark_bar(clip=True, strokeOpacity=0.8)
        .encode(
            x=alt.X(
                "x_start:Q",
                bin=alt.Bin(binned=True),
                title="Defects in Current Lot",
                scale=alt.Scale(domain=x_dom, nice=False),
            ),
            x2=alt.X2("x_end:Q"),
            y=alt.Y(
                "prob:Q",
                title="Posterior Predictive Probability",
                scale=alt.Scale(domain=y_dom, nice=True),
            ),
            tooltip=[
                alt.Tooltip("x_start:Q", title="Bin Start", format=".1f"),
                alt.Tooltip("x_end:Q", title="Bin End", format=".1f"),
                alt.Tooltip("prob:Q", title="Probability", format=".4f"),
            ],
        )
    )

    df_rules = pl.DataFrame(
        {
            "x": [float(aql_limit), float(rql_limit)],
            "y": [float(y_max * 1.04), float(y_max * 1.04)],
            "label": ["AQL", "RQL"],
        }
    )
    rules = (
        alt.Chart(df_rules)
        .mark_rule(strokeDash=[4, 4], strokeWidth=1.3, clip=True)
        .encode(x=alt.X("x:Q", title="Defects in Current Lot"))
    )
    labels = (
        alt.Chart(df_rules)
        .mark_text(dx=4, align="left", baseline="bottom", fontSize=11, clip=True)
        .encode(
            x=alt.X("x:Q", title="Defects in Current Lot"),
            y=alt.Y("y:Q", title="Posterior Predictive Probability"),
            text=alt.Text("label:N"),
        )
    )
    return alt.layer(bars, rules, labels)


def _kde_curve(samples: np.ndarray, *, extend_zero: bool = False) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(samples, dtype=np.float64)
    x_arr = x_arr[np.isfinite(x_arr)]
    lo = float(np.min(x_arr))
    hi = float(np.max(x_arr))
    sd = float(np.std(x_arr, ddof=1)) if x_arr.size > 1 else 0.0
    bw = max(1e-6, 1.06 * sd * (x_arr.size ** (-0.2))) if sd > 0.0 else 1.0
    pad = 3.0 * bw
    grid_lo = lo - pad
    grid_hi = hi + pad
    if extend_zero:
        grid_lo = min(grid_lo, 0.0)
        grid_hi = max(grid_hi, 0.0)
    gx = np.linspace(grid_lo, grid_hi, 256, dtype=np.float64)
    gy = jg.gaussian_kde(x_arr, gx)
    return gx, np.asarray(gy, dtype=np.float64)


def _build_latest_defect_rate_plot(theta_last_pct: np.ndarray) -> alt.LayerChart:
    gx, gy = _kde_curve(theta_last_pct, extend_zero=False)
    df = pl.DataFrame({"x": gx.tolist(), "density": gy.tolist()})
    x_dom = safe_domain(gx.tolist(), min_span=1e-4)
    y_max = float(np.max(gy)) if gy.size else 1.0
    y_dom = [0.0, max(1e-6, y_max * 1.08)]

    x_enc = alt.X("x:Q", title="Defect Rate (%)", scale=alt.Scale(domain=x_dom, nice=True))
    y_enc = alt.Y("density:Q", title="Density", scale=alt.Scale(domain=y_dom, nice=True))

    area = alt.Chart(df).mark_area(opacity=0.35, clip=True).encode(x=x_enc, y=y_enc)
    line = alt.Chart(df).mark_line(strokeWidth=1.8, clip=True).encode(x=x_enc, y=y_enc)
    return alt.layer(area, line)


def _build_predictor_coefficients_plot(beta_draws: np.ndarray, cov_labels: Sequence[str]) -> alt.VConcatChart | alt.LayerChart:
    panels: list[alt.LayerChart] = []
    for idx, label in enumerate(cov_labels):
        col = beta_draws[:, idx]
        gx, gy = _kde_curve(col, extend_zero=True)
        df = pl.DataFrame({"x": gx.tolist(), "density": gy.tolist()})
        x_dom = safe_domain(gx.tolist() + [0.0], min_span=1e-4)
        y_max = float(np.max(gy)) if gy.size else 1.0
        y_dom = [0.0, max(1e-6, y_max * 1.08)]

        x_enc = alt.X("x:Q", title="Coefficient \u03b2 (per SD)", scale=alt.Scale(domain=x_dom, nice=True))
        y_enc = alt.Y("density:Q", title="Density", scale=alt.Scale(domain=y_dom, nice=True))

        area = alt.Chart(df).mark_area(opacity=0.35, clip=True).encode(x=x_enc, y=y_enc)
        line = alt.Chart(df).mark_line(strokeWidth=1.8, clip=True).encode(x=x_enc, y=y_enc)
        zero_rule = (
            alt.Chart(pl.DataFrame({"x": [0.0]}))
            .mark_rule(strokeDash=[4, 4], strokeWidth=1.2, clip=True)
            .encode(x=alt.X("x:Q", title="Coefficient \u03b2 (per SD)"))
        )
        panel = alt.layer(area, line, zero_rule).properties(title=str(label), width=460, height=220)
        panels.append(panel)

    if len(panels) == 1:
        return panels[0]
    return alt.vconcat(*panels)


# ---------------------------------------------------------------------------
# Analysis entrypoint
# ---------------------------------------------------------------------------


@jasp.analysis("BayesianSSMforAS", options_model=BayesianSSMforASOptions)
def run_bayesian_ssm(data: jasp.Dataset, opts: BayesianSSMforASOptions) -> jasp.Report:
    report = jasp.Report()

    summary_cols = [
        jasp.TableColumn(key="t", label="Lot Nr.", type="string"),
        jasp.TableColumn(key="y", label="Obs. Defects", type="int"),
        jasp.TableColumn(key="pred", label="Median Pred. Defects", type="int"),
        jasp.TableColumn(key="massAQL", label="Mass < AQL", type="number"),
        jasp.TableColumn(key="massRQL", label="Mass > RQL", type="number"),
        jasp.TableColumn(key="decision", label="Decision", type="string"),
    ]

    ready = bool(opts.defectCount and opts.sampleSize and opts.lotSize and opts.lotNumber)
    if not ready:
        report.table("summaryTable", "Posterior Summary (Current Lot)", columns=summary_cols, rows=[])
        return report

    # Strict column projection
    needed_cols: list[str] = []
    for c in (opts.defectCount, opts.sampleSize, opts.lotSize, opts.lotNumber, *opts.covariates):
        if c and c not in needed_cols:
            needed_cols.append(c)

    try:
        sub_view = data.select(needed_cols)
    except Exception:
        missing = [data.display_name(c) for c in needed_cols]
        report.callout(
            "analysisError",
            f"One or more assigned variables are missing from the dataset ({', '.join(missing)}).",
            level="error",
            title="Analysis Error",
        )
        return report

    prep = _validate_and_prepare_ssm_data(
        sub_view,
        opts.defectCount,
        opts.sampleSize,
        opts.lotSize,
        opts.lotNumber,
        opts.covariates,
    )
    if prep["error"] is not None:
        report.callout("analysisError", prep["error"], level="error", title="Analysis Error")
        return report

    if not (
        math.isfinite(opts.modelInitialBaselineAlpha)
        and opts.modelInitialBaselineAlpha > 0.0
        and math.isfinite(opts.modelInitialBaselineBeta)
        and opts.modelInitialBaselineBeta > 0.0
    ):
        report.callout(
            "analysisError",
            "Initial Beta prior shapes must be finite and strictly positive.",
            level="error",
            title="Analysis Error",
        )
        return report

    if not (math.isfinite(opts.modelInnovationPriorScale) and opts.modelInnovationPriorScale > 0.0):
        report.callout(
            "analysisError",
            "Baseline innovation half-normal prior scale must be finite and strictly positive.",
            level="error",
            title="Analysis Error",
        )
        return report

    X_arr = prep["X"]
    K = 0 if X_arr is None else int(X_arr.shape[1])
    if K > 0 and not (math.isfinite(opts.modelPredictorCauchyScale) and opts.modelPredictorCauchyScale > 0.0):
        report.callout(
            "analysisError",
            "Predictor Cauchy prior scale must be finite and strictly positive.",
            level="error",
            title="Analysis Error",
        )
        return report

    # Fit SSM via content-addressed step (changing thresholds/plots hits CAS!)
    fit = _fit_ssm_mcmc_step(
        tuple(int(v) for v in prep["y"].tolist()),
        tuple(int(v) for v in prep["n"].tolist()),
        tuple(int(v) for v in prep["s"].tolist()),
        tuple(float(v) for v in X_arr.ravel().tolist()) if X_arr is not None else None,
        K,
        float(opts.modelInitialBaselineAlpha),
        float(opts.modelInitialBaselineBeta),
        float(opts.modelInnovationPriorScale),
        float(opts.modelPredictorCauchyScale),
        max(10, int(opts.advancedMcmcBurnin)),
        max(10, int(opts.advancedMcmcSamples)),
        max(1, int(opts.advancedMcmcChains)),
        max(1, int(opts.advancedMcmcThinning)),
        int(opts.advancedMcmcSeed),
        min(0.999, max(0.5, float(opts.advancedMcmcAdaptDelta))),
        min(20, max(5, int(opts.advancedMcmcMaxTreeDepth))),
    )

    y_pred = np.asarray(fit["y_pred"], dtype=np.int64)
    t_last = float(prep["t"][-1])
    s_last = int(prep["s"][-1])
    n_last = int(prep["n"][-1])
    y_last = int(prep["y"][-1])

    try:
        support, probs = compute_predictive_pmf(y_pred, s_last, n_last, y_last)
    except ValueError as exc:
        report.callout("analysisError", str(exc), level="error", title="Analysis Error")
        return report

    # Diagnostics warnings (shown upfront if warnings exist and full report is off)
    diagnostics = fit["diagnostics"]
    diag_msgs = create_diagnostic_messages(diagnostics)
    if not opts.mcmcDiagnosticReport and diag_msgs:
        report.callout(
            "samplerDiagnostics",
            create_diagnostic_markdown(diagnostics, details=False),
            level="warning",
            title="Sampling Warnings",
        )

    # 1. Posterior Summary (Current Lot)
    aql_limit = compute_ssm_count_limit(opts.settingsAcceptableQualityLevel, s_last)
    rql_limit = compute_ssm_count_limit(opts.settingsRejectableQualityLevel, s_last)
    mass_below_aql = float(np.sum(y_pred < aql_limit)) / float(y_pred.size)
    mass_above_rql = float(np.sum(y_pred > rql_limit)) / float(y_pred.size)

    acc_thr = opts.settingsAcceptanceThreshold
    rej_thr = opts.settingsRejectionThreshold
    acc_pct = f"{100.0 * acc_thr:.10g}"
    rej_pct = f"{100.0 * rej_thr:.10g}"

    if mass_above_rql < acc_thr:
        decision = "Consider to Accept"
        decision_note = (
            f"Acceptance is suggested because the posterior predictive probability that the lot's defect "
            f"proportion exceeds the RQL is below the acceptance threshold of {acc_pct}%."
        )
    elif mass_above_rql > acc_thr and mass_below_aql < rej_thr:
        decision = "Consider to Reject"
        decision_note = (
            f"Rejection is suggested because the posterior predictive probability of exceeding the RQL is "
            f"greater than {acc_pct}%, while the probability of falling below the AQL is less than {rej_pct}%."
        )
    else:
        decision = "Consider to Continue"
        decision_note = (
            f"Further sampling is suggested because neither decision criterion is met at the selected thresholds: "
            f"{acc_pct}% for acceptance and {rej_pct}% for rejection."
        )

    lot_nr_str = f"{int(t_last)}" if t_last == math.floor(t_last) else f"{t_last:.15g}"
    report.table(
        "summaryTable",
        "Posterior Summary (Current Lot)",
        columns=summary_cols,
        rows=[
            {
                "t": lot_nr_str,
                "y": y_last,
                "pred": compute_pmf_median(support, probs),
                "massAQL": mass_below_aql,
                "massRQL": mass_above_rql,
                "decision": decision,
            }
        ],
        footnotes=make_footnotes([decision_note]),
    )

    # 2. Predictor Coefficients Table (auto-shown when covariates present)
    cov_labels: list[str] = prep["cov_labels"]
    if K > 0:
        beta_arr = np.asarray(fit["beta_draws"], dtype=np.float64)
        pred_rows: list[dict[str, Any]] = []
        for idx, lbl in enumerate(cov_labels):
            col = beta_arr[:, idx]
            q025, q50, q975 = np.quantile(col, [0.025, 0.5, 0.975])
            pred_rows.append(
                {
                    "predictor": lbl,
                    "mean": float(np.mean(col)),
                    "median": float(q50),
                    "lower": float(q025),
                    "upper": float(q975),
                }
            )
        report.table(
            "predictorSummary",
            "Predictor Coefficients",
            columns=[
                jasp.TableColumn(key="predictor", label="Predictor", type="string"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="median", label="Median", type="number"),
                jasp.TableColumn(key="lower", label="Lower", type="number", overtitle="95% Credible Interval"),
                jasp.TableColumn(key="upper", label="Upper", type="number", overtitle="95% Credible Interval"),
            ],
            rows=pred_rows,
            footnotes=make_footnotes(
                [
                    "Coefficients describe the change in log-odds of a defect per one SD increase in the covariate, "
                    "holding the latent baseline and other covariates fixed. Intervals are equal-tailed."
                ]
            ),
        )

    # 3. Plots
    if opts.plotStateTimeSeries:
        state_chart = _build_state_trajectory_plot(
            prep["t"], fit["theta_mean_pct"], fit["theta_lo_pct"], fit["theta_hi_pct"]
        )
        report.plot("ssm_statePlot", "Latent State Trajectory", state_chart, width=600, height=380)

    if opts.plotPosteriorPredictive:
        pred_chart = _build_ssm_predictive_plot(y_pred, support, probs, aql_limit, rql_limit)
        report.plot("predPlot", "Posterior Predictive", pred_chart, width=520, height=380)

    if opts.plotLatestDefectRate:
        th_last = np.asarray(fit["theta_last_pct"], dtype=np.float64)
        if th_last.size < 2 or np.any(~np.isfinite(th_last)):
            report.callout(
                "postDistError",
                "Finite posterior draws are required to plot the defect-rate density. Inspect the sampling diagnostics.",
                level="warning",
                title="Posterior Defect Rate",
            )
        elif np.all(th_last == th_last[0]):
            report.callout(
                "postDistError",
                "The posterior defect-rate draws have no variation, so a density cannot be estimated. Inspect the sampling diagnostics.",
                level="warning",
                title="Posterior Defect Rate",
            )
        else:
            post_chart = _build_latest_defect_rate_plot(th_last)
            report.plot("postDist", "Posterior Defect Rate", post_chart, width=500, height=360)

    if K > 0 and opts.plotPredictorCoefficient:
        beta_arr = np.asarray(fit["beta_draws"], dtype=np.float64)
        if beta_arr.shape[0] < 2 or np.any(~np.isfinite(beta_arr)):
            report.callout(
                "betaPlotError",
                "Finite posterior draws for every predictor are required to plot the coefficients. Inspect the sampling diagnostics.",
                level="warning",
                title="Predictor Coefficients",
            )
        elif any(bool(np.all(beta_arr[:, j] == beta_arr[0, j])) for j in range(K)):
            report.callout(
                "betaPlotError",
                "The posterior draws for one or more predictor coefficients have no variation, so their densities cannot be estimated.",
                level="warning",
                title="Predictor Coefficients",
            )
        else:
            beta_chart = _build_predictor_coefficients_plot(beta_arr, cov_labels)
            report.plot("betaPlot", "Predictor Coefficients", beta_chart, width=500, height=280 * K)

    # 4. Full Computational Diagnostics Report (when toggled on)
    if opts.mcmcDiagnosticReport:
        report.callout(
            "samplerDiagnostics",
            create_diagnostic_markdown(diagnostics, details=True),
            level="warning" if diag_msgs else "info",
            title="Computational Diagnostics",
        )

    # 5. MCMC Diagnostics Overview Table
    if opts.mcmcDiagnosticOverviewTable:
        raw_sm = fit["raw_summary"]
        selected: list[str] = []
        if opts.mcmcDiagnosticOverviewTheta:
            selected.extend(f"theta[{t + 1}]" for t in range(fit["T"]))
        if opts.mcmcDiagnosticOverviewSigma and "sigma_eta" in raw_sm:
            selected.append("sigma_eta")
        if opts.mcmcDiagnosticOverviewPrediction and "y_pred" in raw_sm:
            selected.append("y_pred")
        if K > 0 and opts.mcmcDiagnosticOverviewBeta:
            selected.extend(f"beta_predictor[{k + 1}]" for k in range(K))

        if not selected:
            report.callout(
                "mcmcSummaryError",
                "No parameters selected for the MCMC diagnostics table.",
                level="warning",
                title="MCMC Diagnostics",
            )
        else:
            mcmc_rows: list[dict[str, Any]] = []
            for pname in selected:
                stats_row = raw_sm[pname]
                disp_name = pname
                if pname.startswith("beta_predictor[") and pname.endswith("]"):
                    idx = int(pname[len("beta_predictor[") : -1]) - 1
                    if 0 <= idx < len(cov_labels):
                        disp_name = f"{pname} ({cov_labels[idx]})"
                mcmc_rows.append(
                    {
                        "parameter": disp_name,
                        "mean": stats_row["mean"],
                        "sd": stats_row["sd"],
                        "n_eff": stats_row["n_eff"],
                        "Rhat": stats_row["Rhat"],
                    }
                )
            report.table(
                "mcmcSummary",
                "MCMC Diagnostics",
                columns=[
                    jasp.TableColumn(key="parameter", label="Parameter", type="string"),
                    jasp.TableColumn(key="mean", label="Mean", type="number"),
                    jasp.TableColumn(key="sd", label="SD", type="number"),
                    jasp.TableColumn(key="n_eff", label="ESS", type="number"),
                    jasp.TableColumn(key="Rhat", label="R-hat", type="number"),
                ],
                rows=mcmc_rows,
                footnotes=make_footnotes(
                    [
                        "ESS and R-hat are traditional raw-draw ESS and split R-hat summaries. "
                        "The automatic computational checks use rank-normalized split R-hat and bulk/tail ESS "
                        "for all sampled parameters. Diagnostics can be undefined for constant generated quantities, "
                        "such as predicted defects after complete inspection."
                    ]
                ),
            )

    return report
