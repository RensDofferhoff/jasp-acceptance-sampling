"""Variable sampling plans (`CreateVariablePlan`, `AnalyzeVariablePlan`) and k-method lot decision (`DecideVariableLots`)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import field_validator, model_validator
from scipy import stats

import jasp

from ._classical_engine import (
    assess_plan_risks,
    check_pd_errors,
    compute_rectification_curves,
    find_variable_plan,
    generate_pd_grid,
    oc_variable,
)
from ._common import (
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_str,
    unwrap_dict,
)
from .attribute_plans import _append_plan_outputs, _lookup_pa


# ---------------------------------------------------------------------------
# Option models
# ---------------------------------------------------------------------------


class CreateVariablePlanOptions(jasp.OptionsModel):
    lotSize: int = 1000
    acceptableQualityLevel: float = 0.05
    rejectableQualityLevel: float = 0.15
    producerRisk: float = 0.05
    consumerRisk: float = 0.10
    historicalSdKnown: bool = True
    proportionNonconformingFrom: float = 0.0
    proportionNonconformingTo: float = 0.15
    proportionNonconformingStep: float = 0.01
    summaryTable: bool = False
    operatingCharacteristicCurve: bool = False
    averageOutgoingQualityCurve: bool = False
    averageTotalInspectionCurve: bool = False
    averageSampleNumberCurve: bool = False

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        return unwrap_dict(data)

    @field_validator("lotSize", mode="before")
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return coerce_int(v, 1000)

    @field_validator(
        "acceptableQualityLevel",
        "rejectableQualityLevel",
        "producerRisk",
        "consumerRisk",
        "proportionNonconformingFrom",
        "proportionNonconformingTo",
        "proportionNonconformingStep",
        mode="before",
    )
    @classmethod
    def _v_float(cls, v: Any) -> float:
        return coerce_float(v)

    @field_validator(
        "historicalSdKnown",
        "summaryTable",
        "operatingCharacteristicCurve",
        "averageOutgoingQualityCurve",
        "averageTotalInspectionCurve",
        "averageSampleNumberCurve",
        mode="before",
    )
    @classmethod
    def _v_bool(cls, v: Any) -> bool:
        return coerce_bool(v)


class AnalyzeVariablePlanOptions(jasp.OptionsModel):
    lotSize: int = 1000
    sampleSize: int = 24
    kValue: float = 1.309
    historicalSdKnown: bool = True
    planAssessment: bool = False
    planAssessmentAcceptableQualityLevel: float = 0.05
    planAssessmentRejectableQualityLevel: float = 0.15
    planAssessmentProducerRisk: float = 0.05
    planAssessmentConsumerRisk: float = 0.10
    proportionNonconformingFrom: float = 0.0
    proportionNonconformingTo: float = 0.15
    proportionNonconformingStep: float = 0.01
    summaryTable: bool = False
    operatingCharacteristicCurve: bool = False
    averageOutgoingQualityCurve: bool = False
    averageTotalInspectionCurve: bool = False
    averageSampleNumberCurve: bool = False

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        return unwrap_dict(data)

    @field_validator("lotSize", "sampleSize", mode="before")
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return coerce_int(v)

    @field_validator(
        "kValue",
        "planAssessmentAcceptableQualityLevel",
        "planAssessmentRejectableQualityLevel",
        "planAssessmentProducerRisk",
        "planAssessmentConsumerRisk",
        "proportionNonconformingFrom",
        "proportionNonconformingTo",
        "proportionNonconformingStep",
        mode="before",
    )
    @classmethod
    def _v_float(cls, v: Any) -> float:
        return coerce_float(v)

    @field_validator(
        "historicalSdKnown",
        "planAssessment",
        "summaryTable",
        "operatingCharacteristicCurve",
        "averageOutgoingQualityCurve",
        "averageTotalInspectionCurve",
        "averageSampleNumberCurve",
        mode="before",
    )
    @classmethod
    def _v_bool(cls, v: Any) -> bool:
        return coerce_bool(v)


class DecideVariableLotsOptions(jasp.OptionsModel):
    measurement: str = ""
    sampleStatistics: bool = True
    sampleSize: int = 24
    sampleMean: float = 1.5
    sampleSd: float = 1.0
    kValue: float = 1.309
    lowerSpecificationLimit: bool = False
    lowerSpecificationLimitValue: float = 0.0
    upperSpecificationLimit: bool = False
    upperSpecificationLimitValue: float = 1.0
    historicalSdKnown: bool = False
    historicalSd: float = 1.0
    acceptableQualityLevel: float = 0.05
    rejectableQualityLevel: float = 0.15

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_dict(data)
        meas = coerce_str(out.get("measurement"), "")
        out["measurement"] = meas
        # Mirror DecideVariableLots.qml: `sampleStatistics` defaults to (measurement.count != 1)
        if "sampleStatistics" not in out:
            out["sampleStatistics"] = not bool(meas)
        return out

    @field_validator("sampleSize", mode="before")
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return coerce_int(v, 24)

    @field_validator(
        "sampleMean",
        "sampleSd",
        "kValue",
        "lowerSpecificationLimitValue",
        "upperSpecificationLimitValue",
        "historicalSd",
        "acceptableQualityLevel",
        "rejectableQualityLevel",
        mode="before",
    )
    @classmethod
    def _v_float(cls, v: Any) -> float:
        return coerce_float(v)

    @field_validator(
        "sampleStatistics",
        "lowerSpecificationLimit",
        "upperSpecificationLimit",
        "historicalSdKnown",
        mode="before",
    )
    @classmethod
    def _v_bool(cls, v: Any) -> bool:
        return coerce_bool(v)


# ---------------------------------------------------------------------------
# Granular CAS steps
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _find_variable_plan_step(
    aql: float,
    pa_aql: float,
    rql: float,
    pa_rql: float,
    sd_known: bool,
) -> dict[str, Any]:
    n, k = find_variable_plan(aql, pa_aql, rql, pa_rql, sd_known)
    return {"n": int(n), "k": float(k)}


@jasp.step(cache="auto")
def _eval_variable_plan_step(
    n: int,
    k: float,
    sd_known: bool,
    lot_size: int,
    pd_from: float,
    pd_to: float,
    pd_step: float,
    extras: tuple[float, ...],
    pad_single: bool,
) -> dict[str, Any]:
    pd = generate_pd_grid(pd_from, pd_to, pd_step, extras=extras, pad_single=pad_single)
    pa = oc_variable(pd, n, k, sd_known)
    mask = np.isfinite(pd) & np.isfinite(pa)
    pd = pd[mask]
    pa = pa[mask]
    curves = compute_rectification_curves(pd, pa, lot_size, n)
    return {
        "pd": pd.tolist(),
        "pa": pa.tolist(),
        "aoq": curves["aoq"].tolist(),
        "aoql": float(curves["aoql"]),
        "ati": curves["ati"].tolist(),
    }


@jasp.step(cache="auto")
def _extract_measurement_stats_step(col_view: jasp.Dataset, col_name: str) -> dict[str, Any]:
    df = col_view.to_polars()
    if col_name not in df.columns:
        return {"error": f"Assigned variable '{col_view.display_name(col_name)}' is missing from the dataset."}
    series = df[col_name]
    if series.null_count() > 0:
        return {"error": "Measurement variable cannot contain missing values."}
    try:
        arr = series.cast(df.schema[col_name]).to_numpy().astype(np.float64)
    except Exception:
        return {"error": "Measurement variable must contain numeric values."}
    if arr.size == 0:
        return {"error": "Measurement variable has no observations."}
    if not np.all(np.isfinite(arr)):
        return {"error": "Measurement variable cannot contain infinite or NaN values."}
    n = int(arr.size)
    if n < 2:
        return {"error": "At least 2 observations are required to compute the sample standard deviation."}
    return {
        "error": None,
        "n": n,
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)),
    }


@jasp.step(cache="auto")
def _decide_variable_lot_step(
    n: int,
    sample_mean: float,
    sample_sd: float,
    k: float,
    lsl_enabled: bool,
    lsl_val: float,
    usl_enabled: bool,
    usl_val: float,
    historical_sd_known: bool,
    historical_sd: float,
    aql: float,
    rql: float,
) -> dict[str, Any]:
    if not math.isfinite(sample_sd) or sample_sd <= 0.0:
        return {"error": "Sample standard deviation has to be greater than 0."}
    if not math.isfinite(sample_mean):
        return {"error": "Sample mean is invalid."}
    if not math.isfinite(k) or k <= 0.0:
        return {"error": "Critical distance (k) has to be greater than 0."}
    if historical_sd_known and (not math.isfinite(historical_sd) or historical_sd <= 0.0):
        return {"error": "Historical standard deviation has to be greater than 0."}
    if lsl_enabled and usl_enabled and lsl_val >= usl_val:
        return {"error": "Lower specification limit (LSL) must be smaller than upper specification limit (USL)."}

    comparison_sd = historical_sd if historical_sd_known else sample_sd
    z_lsl: float | None = ((sample_mean - lsl_val) / comparison_sd) if lsl_enabled else None
    z_usl: float | None = ((usl_val - sample_mean) / comparison_sd) if usl_enabled else None
    decision: bool | None = None

    if lsl_enabled and not usl_enabled:
        assert z_lsl is not None
        decision = z_lsl >= k
    elif usl_enabled and not lsl_enabled:
        assert z_usl is not None
        decision = z_usl >= k
    elif lsl_enabled and usl_enabled:
        assert z_lsl is not None and z_usl is not None
        if historical_sd_known:
            if aql >= rql:
                return {
                    "error": "AQL (Acceptable Quality Level) value should be lower than RQL (Rejectable Quality Level) value."
                }
            half_width_z = (lsl_val - usl_val) / (2.0 * historical_sd)
            p = float(stats.norm.cdf(half_width_z))
            if 2.0 * p >= rql:
                decision = False
            elif 2.0 * p <= aql:
                decision = (z_lsl >= k) and (z_usl >= k)
            else:
                if n <= 1:
                    return {"error": "Can not accept or reject lot: sample size has to be greater than 1."}
                scale = math.sqrt(float(n) / float(n - 1))
                p_low = float(stats.norm.sf(z_lsl * scale))
                p_high = float(stats.norm.sf(z_usl * scale))
                m = float(stats.norm.sf(k * scale))
                decision = (p_low + p_high) <= m
        else:
            if n <= 1:
                return {
                    "error": (
                        "Sample size has to be > 1 if both LSL and USL are provided, "
                        "and historical standard deviation is unknown."
                    )
                }
            sqrt_n = math.sqrt(float(n))
            q_lsl = max(0.0, 0.5 - 0.5 * z_lsl * sqrt_n / float(n - 1))
            q_usl = max(0.0, 0.5 - 0.5 * z_usl * sqrt_n / float(n - 1))
            q_m = max(0.0, 0.5 * (1.0 - k * sqrt_n / float(n - 1)))
            if n == 2:
                # Limit of symmetric Beta(a, a) as a -> 0+: 0 at 0, 0.5 on (0, 1), 1 at >= 1
                def _beta0_cdf(q: float) -> float:
                    if q <= 0.0:
                        return 0.0
                    if q >= 1.0:
                        return 1.0
                    return 0.5

                p_low = _beta0_cdf(q_lsl)
                p_high = _beta0_cdf(q_usl)
                m = _beta0_cdf(q_m)
            else:
                a = float(n - 2) / 2.0
                p_low = float(stats.beta.cdf(q_lsl, a, a))
                p_high = float(stats.beta.cdf(q_usl, a, a))
                m = float(stats.beta.cdf(q_m, a, a))
            decision = (p_low + p_high) <= m

    return {
        "error": None,
        "z_lsl": z_lsl,
        "z_usl": z_usl,
        "decision": decision,
    }


# ---------------------------------------------------------------------------
# CreateVariablePlan
# ---------------------------------------------------------------------------


@jasp.analysis("CreateVariablePlan", options_model=CreateVariablePlanOptions)
def run_create_variable_plan(opts: CreateVariablePlanOptions) -> jasp.Report:
    report = jasp.Report()

    sd_label = "historical standard deviation" if opts.historicalSdKnown else "sample standard deviation"
    sd_status = "known" if opts.historicalSdKnown else "unknown"

    aql = opts.acceptableQualityLevel
    rql = opts.rejectableQualityLevel
    pa_aql_req = 1.0 - opts.producerRisk
    pa_rql_req = opts.consumerRisk

    if aql >= rql:
        report.callout(
            "createVariableError",
            "AQL (Acceptable Quality Level) value should be lower than RQL (Rejectable Quality Level) value.",
            level="error",
            title="Invalid Quality Constraints",
        )
        return report

    if pa_aql_req <= pa_rql_req:
        report.callout(
            "createVariableError",
            "1 - \u03b1 (producer's risk) has to be greater than \u03b2 (consumer's risk).",
            level="error",
            title="Invalid Risk Constraints",
        )
        return report

    pd_err = check_pd_errors(
        opts.proportionNonconformingFrom,
        opts.proportionNonconformingTo,
        opts.proportionNonconformingStep,
    )
    if pd_err is not None:
        report.callout("createVariableError", pd_err, level="error", title="Invalid Proportion Range")
        return report

    try:
        plan_res = _find_variable_plan_step(aql, pa_aql_req, rql, pa_rql_req, opts.historicalSdKnown)
    except ValueError as exc:
        report.callout(
            "createVariableError",
            f"Variable plan generated for the current quality constraints is invalid. Modify the quality constraints. ({exc})",
            level="error",
            title="Invalid Variable Plan",
        )
        return report

    n = plan_res["n"]
    k = plan_res["k"]
    if n <= 0 or (not opts.historicalSdKnown and n <= 1):
        report.callout(
            "createVariableError",
            "Variable plan generated for the current quality constraints has an invalid sample size (n). Modify the quality constraints.",
            level="error",
        )
        return report
    if not math.isfinite(k) or k <= 0.0:
        report.callout(
            "createVariableError",
            "Variable plan generated for the current quality constraints has an invalid k value. Modify the quality constraints.",
            level="error",
        )
        return report
    if opts.lotSize < n:
        report.callout(
            "createVariableError",
            f"Lot size (N = {opts.lotSize}) cannot be smaller than the sample size (n = {n}) of the generated variable plan.",
            level="error",
            title="Infeasible Plan",
        )
        return report

    report.text(
        "decisionInfo",
        f"Z.LSL = (mean - LSL) / {sd_label}\n\nAccept lot if Z.LSL \u2265 k, otherwise reject.",
    )

    report.table(
        "planTable",
        f"Variable Sampling Plan (Standard deviation assumed to be {sd_status})",
        columns=[
            jasp.TableColumn(key="n", label="Sample Size", type="int"),
            jasp.TableColumn(key="k", label="Critical Distance (k)", type="number"),
        ],
        rows=[{"n": n, "k": k}],
    )

    if (
        opts.summaryTable
        or opts.operatingCharacteristicCurve
        or opts.averageOutgoingQualityCurve
        or opts.averageTotalInspectionCurve
    ):
        eval_res = _eval_variable_plan_step(
            n,
            k,
            opts.historicalSdKnown,
            opts.lotSize,
            opts.proportionNonconformingFrom,
            opts.proportionNonconformingTo,
            opts.proportionNonconformingStep,
            (aql, rql),
            False,
        )
        if not eval_res["pd"]:
            report.callout(
                "createVariableEmptyError",
                "No valid values found in the plan. Check the inputs.",
                level="error",
            )
            return report
        _append_plan_outputs(
            report,
            "",
            eval_res,
            show_summary=opts.summaryTable,
            show_oc=opts.operatingCharacteristicCurve,
            show_aoq=opts.averageOutgoingQualityCurve,
            show_ati=opts.averageTotalInspectionCurve,
            aql_rql_lines=(aql, rql),
        )

    return report


# ---------------------------------------------------------------------------
# AnalyzeVariablePlan
# ---------------------------------------------------------------------------


@jasp.analysis("AnalyzeVariablePlan", options_model=AnalyzeVariablePlanOptions)
def run_analyze_variable_plan(opts: AnalyzeVariablePlanOptions) -> jasp.Report:
    report = jasp.Report()

    n = opts.sampleSize
    k = opts.kValue
    lot_size = opts.lotSize
    sd_status = "known" if opts.historicalSdKnown else "unknown"

    report.table(
        "planTable",
        f"Variable Sampling Plan (Standard deviation assumed to be {sd_status})",
        columns=[
            jasp.TableColumn(key="n", label="Sample Size", type="int"),
            jasp.TableColumn(key="k", label="Critical Distance (k)", type="number"),
        ],
        rows=[{"n": n, "k": k}],
    )

    if not opts.historicalSdKnown and n <= 1:
        report.callout(
            "analyzeVariableError",
            "If historical standard deviation is unknown, sample size has to be > 1.",
            level="error",
            title="Invalid Plan",
        )
        return report

    if lot_size < n:
        report.callout(
            "analyzeVariableError",
            f"Lot size (N = {lot_size}) cannot be smaller than the sample size (n = {n}) of the variable plan.",
            level="error",
            title="Invalid Plan",
        )
        return report

    if not math.isfinite(k) or k <= 0.0:
        report.callout(
            "analyzeVariableError",
            "Critical distance (k) has to be greater than 0.",
            level="error",
            title="Invalid Plan",
        )
        return report

    pd_err = check_pd_errors(
        opts.proportionNonconformingFrom,
        opts.proportionNonconformingTo,
        opts.proportionNonconformingStep,
    )
    if pd_err is not None:
        report.callout("analyzeVariableError", pd_err, level="error", title="Invalid Proportion Range")
        return report

    extras: tuple[float, ...] = ()
    aql_rql_lines: tuple[float, float] | None = None
    if opts.planAssessment:
        aql = opts.planAssessmentAcceptableQualityLevel
        rql = opts.planAssessmentRejectableQualityLevel
        pa_aql_req = 1.0 - opts.planAssessmentProducerRisk
        pa_rql_req = opts.planAssessmentConsumerRisk
        if aql >= rql:
            report.callout(
                "analyzeVariableAssessError",
                "AQL (Acceptable Quality Level) value should be lower than RQL (Rejectable Quality Level) value.",
                level="error",
                title="Invalid Risk Constraints",
            )
            return report
        if pa_aql_req <= pa_rql_req:
            report.callout(
                "analyzeVariableAssessError",
                "1 - \u03b1 (producer's risk) has to be greater than \u03b2 (consumer's risk).",
                level="error",
                title="Invalid Risk Constraints",
            )
            return report
        extras = (aql, rql)
        aql_rql_lines = (aql, rql)

    need_eval = (
        opts.planAssessment
        or opts.summaryTable
        or opts.operatingCharacteristicCurve
        or opts.averageOutgoingQualityCurve
        or opts.averageTotalInspectionCurve
    )
    if need_eval:
        eval_res = _eval_variable_plan_step(
            n,
            k,
            opts.historicalSdKnown,
            lot_size,
            opts.proportionNonconformingFrom,
            opts.proportionNonconformingTo,
            opts.proportionNonconformingStep,
            extras,
            True,
        )
        if not eval_res["pd"]:
            report.callout(
                "analyzeVariableEmptyError",
                "No valid values found in the plan. Check the inputs.",
                level="error",
            )
            return report

        if opts.planAssessment:
            aql = opts.planAssessmentAcceptableQualityLevel
            rql = opts.planAssessmentRejectableQualityLevel
            pa_aql_req = 1.0 - opts.planAssessmentProducerRisk
            pa_rql_req = opts.planAssessmentConsumerRisk
            pa_aql_act = _lookup_pa(eval_res["pd"], eval_res["pa"], aql)
            pa_rql_act = _lookup_pa(eval_res["pd"], eval_res["pa"], rql)
            assess = assess_plan_risks(aql, pa_aql_req, pa_aql_act, rql, pa_rql_req, pa_rql_act)
            report.table(
                "riskTable",
                assess["title"],
                columns=[
                    jasp.TableColumn(key="level", label="", type="string"),
                    jasp.TableColumn(key="pd", label="Proportion Non-conforming", type="number"),
                    jasp.TableColumn(key="required", label="Required P(accept)", type="number"),
                    jasp.TableColumn(key="actual", label="Actual P(accept)", type="number"),
                ],
                rows=assess["rows"],
            )
            if assess["explanation"] is not None:
                report.text("assessExplanation", assess["explanation"])

        _append_plan_outputs(
            report,
            "",
            eval_res,
            show_summary=opts.summaryTable,
            show_oc=opts.operatingCharacteristicCurve,
            show_aoq=opts.averageOutgoingQualityCurve,
            show_ati=opts.averageTotalInspectionCurve,
            aql_rql_lines=aql_rql_lines,
        )

    return report


# ---------------------------------------------------------------------------
# DecideVariableLots
# ---------------------------------------------------------------------------


@jasp.analysis("DecideVariableLots", options_model=DecideVariableLotsOptions)
def run_decide_variable_lots(data: jasp.Dataset, opts: DecideVariableLotsOptions) -> jasp.Report:
    report = jasp.Report()

    variable_label: str | None = None
    if not opts.sampleStatistics and opts.measurement:
        col_token = opts.measurement
        variable_label = data.display_name(col_token)
        try:
            col_view = data.select([col_token])
        except Exception:
            report.callout(
                "decideLotError",
                f"Assigned variable '{variable_label}' is missing from the dataset.",
                level="error",
                title="Invalid Input",
            )
            return report
        stats_res = _extract_measurement_stats_step(col_view, col_token)
        if stats_res["error"] is not None:
            report.callout("decideLotError", stats_res["error"], level="error", title="Invalid Data")
            return report
        n = stats_res["n"]
        sample_mean = stats_res["mean"]
        sample_sd = stats_res["sd"]
    else:
        n = opts.sampleSize
        sample_mean = opts.sampleMean
        sample_sd = opts.sampleSd

    title = (
        f"Accept or Reject Lot (Variable: {variable_label})"
        if variable_label is not None
        else "Accept or Reject Lot"
    )

    res = _decide_variable_lot_step(
        n,
        sample_mean,
        sample_sd,
        opts.kValue,
        opts.lowerSpecificationLimit,
        opts.lowerSpecificationLimitValue,
        opts.upperSpecificationLimit,
        opts.upperSpecificationLimitValue,
        opts.historicalSdKnown,
        opts.historicalSd,
        opts.acceptableQualityLevel,
        opts.rejectableQualityLevel,
    )
    if res["error"] is not None:
        report.callout("decideLotError", res["error"], level="error", title="Invalid Input")
        return report

    cols = [
        jasp.TableColumn(key="n", label="Sample Size", type="int"),
        jasp.TableColumn(key="mean", label="Sample Mean", type="number"),
        jasp.TableColumn(key="sd", label="Sample Standard Deviation", type="number"),
    ]
    row: dict[str, Any] = {
        "n": int(n),
        "mean": float(sample_mean),
        "sd": float(sample_sd),
    }
    if opts.historicalSdKnown:
        cols.append(jasp.TableColumn(key="historicalSd", label="Historical Standard Deviation", type="number"))
        row["historicalSd"] = float(opts.historicalSd)
    if opts.lowerSpecificationLimit:
        cols.append(jasp.TableColumn(key="lsl", label="Lower Specification Limit (LSL)", type="number"))
        row["lsl"] = float(opts.lowerSpecificationLimitValue)
    if opts.upperSpecificationLimit:
        cols.append(jasp.TableColumn(key="usl", label="Upper Specification Limit (USL)", type="number"))
        row["usl"] = float(opts.upperSpecificationLimitValue)
    if opts.lowerSpecificationLimit:
        cols.append(jasp.TableColumn(key="zLsl", label="Z.LSL", type="number"))
        row["zLsl"] = float(res["z_lsl"])
    if opts.upperSpecificationLimit:
        cols.append(jasp.TableColumn(key="zUsl", label="Z.USL", type="number"))
        row["zUsl"] = float(res["z_usl"])
    cols.append(jasp.TableColumn(key="k", label="Critical Distance (k)", type="number"))
    row["k"] = float(opts.kValue)

    report.table("decisionTable", title, columns=cols, rows=[row])

    if res["decision"] is not None:
        verdict = "Accept" if res["decision"] else "Reject"
        report.text("decisionOutput", f"**Decision:** **{verdict}** lot.")

    return report
