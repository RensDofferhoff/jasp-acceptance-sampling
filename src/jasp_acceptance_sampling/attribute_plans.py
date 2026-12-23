"""Attribute sampling plan creation (`CreateAttributePlan`) and analysis (`AnalyzeAttributePlan`)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import jasp

from ._classical_engine import (
    assess_plan_risks,
    check_hypergeom,
    check_pd_errors,
    compute_rectification_curves,
    find_attribute_plan,
    generate_pd_grid,
    multistage_stage_probs,
    normalize_distribution,
    oc_attribute_single,
    validate_multiple_plan,
    validate_single_plan,
)
from ._common import (
    build_plan_curve_chart,
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_str,
    unwrap_dict,
    unwrap_qml,
)

AttributeDistribution = Literal["binomial", "hypergeometric", "poisson"]


def _default_stages(count: int = 2) -> list[dict[str, int]]:
    out: list[dict[str, int]] = []
    for idx in range(max(2, count)):
        c_val = idx * 3
        r_val = (c_val + 1) if (idx + 1 == count) else (c_val + 2)
        out.append({"sampleSize": 30, "acceptanceNumber": c_val, "rejectionNumber": r_val})
    return out


class StageSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    sampleSize: int = 30
    acceptanceNumber: int = 0
    rejectionNumber: int = 2

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        return unwrap_dict(data)

    @field_validator("sampleSize", "acceptanceNumber", "rejectionNumber", mode="before")
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return coerce_int(v)


class CreateAttributePlanOptions(jasp.OptionsModel):
    lotSize: int = 1000
    acceptableQualityLevel: float = 0.05
    rejectableQualityLevel: float = 0.15
    producerRisk: float = 0.05
    consumerRisk: float = 0.10
    proportionNonconformingFrom: float = 0.0
    proportionNonconformingTo: float = 0.15
    proportionNonconformingStep: float = 0.01
    distribution: AttributeDistribution = "binomial"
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

    @field_validator("distribution", mode="before")
    @classmethod
    def _v_dist(cls, v: Any) -> str:
        return coerce_str(v, "binomial")

    @field_validator(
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


class AnalyzeAttributePlanOptions(jasp.OptionsModel):
    # Single sampling plan
    singlePlanLotSize: int = 1000
    singlePlanSampleSize: int = 100
    singlePlanAcceptanceNumber: int = 4
    singlePlanRejectionNumber: int = 5
    singlePlanDistribution: AttributeDistribution = "binomial"
    singlePlanAssessment: bool = False
    singlePlanAssessmentAcceptableQualityLevel: float = 0.05
    singlePlanAssessmentRejectableQualityLevel: float = 0.15
    singlePlanAssessmentProducerRisk: float = 0.05
    singlePlanAssessmentConsumerRisk: float = 0.10
    singlePlanProportionNonconformingFrom: float = 0.0
    singlePlanProportionNonconformingTo: float = 0.15
    singlePlanProportionNonconformingStep: float = 0.01
    singlePlanSummaryTable: bool = False
    singlePlanOperatingCharacteristicCurve: bool = False
    singlePlanAverageOutgoingQualityCurve: bool = False
    singlePlanAverageTotalInspectionCurve: bool = False
    singlePlanAverageSampleNumberCurve: bool = False

    # Multiple sampling plan
    multiplePlanLotSize: int = 1000
    multiplePlanStagesCount: int = 2
    multiplePlanStages: list[StageSpec] = Field(
        default_factory=lambda: [StageSpec(**s) for s in _default_stages(2)]
    )
    multiplePlanDistribution: AttributeDistribution = "binomial"
    multiplePlanAssessment: bool = False
    multiplePlanAssessmentAcceptableQualityLevel: float = 0.05
    multiplePlanAssessmentRejectableQualityLevel: float = 0.15
    multiplePlanAssessmentProducerRisk: float = 0.05
    multiplePlanAssessmentConsumerRisk: float = 0.10
    multiplePlanProportionNonconformingFrom: float = 0.0
    multiplePlanProportionNonconformingTo: float = 0.15
    multiplePlanProportionNonconformingStep: float = 0.01
    multiplePlanSummaryTable: bool = False
    multiplePlanOperatingCharacteristicCurve: bool = False
    multiplePlanAverageOutgoingQualityCurve: bool = False
    multiplePlanAverageTotalInspectionCurve: bool = False
    multiplePlanAverageSampleNumberCurve: bool = False

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_dict(data)
        # In QML PlanSingle.qml, singlePlanRejectionNumber is computed as c + 1;
        # when Python callers override singlePlanAcceptanceNumber without specifying r, mirror QML.
        if "singlePlanAcceptanceNumber" in out and "singlePlanRejectionNumber" not in out:
            out["singlePlanRejectionNumber"] = coerce_int(out["singlePlanAcceptanceNumber"], 4) + 1
        # Unwrap multiplePlanStages items if wrapped
        if "multiplePlanStages" in out:
            raw_stages = unwrap_qml(out["multiplePlanStages"])
            if raw_stages is None:
                out["multiplePlanStages"] = []
            elif isinstance(raw_stages, list):
                out["multiplePlanStages"] = [unwrap_qml(item) for item in raw_stages]
        elif "multiplePlanStagesCount" in out:
            cnt = coerce_int(out["multiplePlanStagesCount"], 2)
            out["multiplePlanStages"] = _default_stages(cnt)
        return out

    @field_validator(
        "singlePlanLotSize",
        "singlePlanSampleSize",
        "singlePlanAcceptanceNumber",
        "singlePlanRejectionNumber",
        "multiplePlanLotSize",
        "multiplePlanStagesCount",
        mode="before",
    )
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return coerce_int(v)

    @field_validator(
        "singlePlanAssessmentAcceptableQualityLevel",
        "singlePlanAssessmentRejectableQualityLevel",
        "singlePlanAssessmentProducerRisk",
        "singlePlanAssessmentConsumerRisk",
        "singlePlanProportionNonconformingFrom",
        "singlePlanProportionNonconformingTo",
        "singlePlanProportionNonconformingStep",
        "multiplePlanAssessmentAcceptableQualityLevel",
        "multiplePlanAssessmentRejectableQualityLevel",
        "multiplePlanAssessmentProducerRisk",
        "multiplePlanAssessmentConsumerRisk",
        "multiplePlanProportionNonconformingFrom",
        "multiplePlanProportionNonconformingTo",
        "multiplePlanProportionNonconformingStep",
        mode="before",
    )
    @classmethod
    def _v_float(cls, v: Any) -> float:
        return coerce_float(v)

    @field_validator("singlePlanDistribution", "multiplePlanDistribution", mode="before")
    @classmethod
    def _v_dist(cls, v: Any) -> str:
        return coerce_str(v, "binomial")

    @field_validator(
        "singlePlanAssessment",
        "singlePlanSummaryTable",
        "singlePlanOperatingCharacteristicCurve",
        "singlePlanAverageOutgoingQualityCurve",
        "singlePlanAverageTotalInspectionCurve",
        "singlePlanAverageSampleNumberCurve",
        "multiplePlanAssessment",
        "multiplePlanSummaryTable",
        "multiplePlanOperatingCharacteristicCurve",
        "multiplePlanAverageOutgoingQualityCurve",
        "multiplePlanAverageTotalInspectionCurve",
        "multiplePlanAverageSampleNumberCurve",
        mode="before",
    )
    @classmethod
    def _v_bool(cls, v: Any) -> bool:
        return coerce_bool(v)


# ---------------------------------------------------------------------------
# Granular CAS steps
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _find_attribute_plan_step(
    aql: float,
    pa_aql: float,
    rql: float,
    pa_rql: float,
    distribution: str,
    lot_size_for_dist: int | None,
) -> dict[str, Any]:
    n, c, r = find_attribute_plan(aql, pa_aql, rql, pa_rql, distribution, lot_size=lot_size_for_dist)
    pa_vals = oc_attribute_single([aql, rql], n, c, distribution, lot_size=lot_size_for_dist)
    return {
        "n": int(n),
        "c": int(c),
        "r": int(r),
        "pa_aql": float(pa_vals[0]),
        "pa_rql": float(pa_vals[1]),
    }


@jasp.step(cache="auto")
def _eval_single_attribute_plan_step(
    n: int,
    c: int,
    distribution: str,
    lot_size: int,
    pd_from: float,
    pd_to: float,
    pd_step: float,
    extras: tuple[float, ...],
    pad_single: bool,
) -> dict[str, Any]:
    pd = generate_pd_grid(pd_from, pd_to, pd_step, extras=extras, pad_single=pad_single)
    pa = oc_attribute_single(pd, n, c, distribution, lot_size=lot_size)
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
def _eval_multiple_attribute_plan_step(
    n_tuple: tuple[int, ...],
    c_tuple: tuple[int, ...],
    r_tuple: tuple[int, ...],
    distribution: str,
    lot_size: int,
    pd_from: float,
    pd_to: float,
    pd_step: float,
    extras: tuple[float, ...],
    pad_single: bool,
) -> dict[str, Any]:
    pd = generate_pd_grid(pd_from, pd_to, pd_step, extras=extras, pad_single=pad_single)
    acc, rej = multistage_stage_probs(pd, n_tuple, c_tuple, r_tuple, distribution, lot_size=lot_size)
    pa = np.sum(acc, axis=0)
    mask = np.isfinite(pd) & np.isfinite(pa)
    pd = pd[mask]
    pa = pa[mask]
    acc = acc[:, mask]
    rej = rej[:, mask]
    curves = compute_rectification_curves(pd, pa, lot_size, n_tuple, acc_stages=acc, rej_stages=rej)
    return {
        "pd": pd.tolist(),
        "pa": pa.tolist(),
        "aoq": curves["aoq"].tolist(),
        "aoql": float(curves["aoql"]),
        "ati": curves["ati"].tolist(),
        "asn": curves["asn"].tolist(),
    }


def _lookup_pa(pd_list: list[float], pa_list: list[float], target: float) -> float:
    for p, pa in zip(pd_list, pa_list):
        if abs(p - target) <= 1e-12:
            return float(pa)
    # Fallback nearest
    idx = int(np.argmin(np.abs(np.asarray(pd_list) - target)))
    return float(pa_list[idx])


def _append_plan_outputs(
    target: list[jasp.ResultNode] | jasp.Report,
    prefix: str,
    eval_res: dict[str, Any],
    *,
    show_summary: bool,
    show_oc: bool,
    show_aoq: bool,
    show_ati: bool,
    show_asn: bool = False,
    aql_rql_lines: tuple[float, float] | None = None,
) -> None:
    pd_list: list[float] = eval_res["pd"]
    pa_list: list[float] = eval_res["pa"]

    if show_summary:
        cols = [
            jasp.TableColumn(key="pd", label="Prop. Non-conforming", type="number"),
            jasp.TableColumn(key="pa", label="P(accept)", type="number"),
        ]
        rows = [{"pd": round(p, 6), "pa": round(pa, 6)} for p, pa in zip(pd_list, pa_list)]
        if isinstance(target, jasp.Report):
            target.table(f"{prefix}summaryTable", "Acceptance Probabilities", columns=cols, rows=rows)
        else:
            target.append(
                jasp.TableNode(
                    id=f"{prefix}summaryTable",
                    title="Acceptance Probabilities",
                    columns=cols,
                    rows=rows,
                )
            )

    if show_oc:
        vlines = None
        if aql_rql_lines is not None:
            vlines = [(aql_rql_lines[0], "AQL"), (aql_rql_lines[1], "RQL")]
        chart = build_plan_curve_chart(
            pd_list,
            pa_list,
            x_title="Proportion Non-conforming",
            y_title="Probability of Acceptance",
            x_field="pd",
            y_field="pa",
            vlines=vlines,
            y_zero=True,
            y_domain=[0.0, 1.0],
        )
        if isinstance(target, jasp.Report):
            target.plot(f"{prefix}ocCurve", "OC (Operating Characteristics) Curve", chart, width=480, height=320)
        else:
            target.append(
                jasp.VegaLitePlotNode(
                    id=f"{prefix}ocCurve",
                    title="OC (Operating Characteristics) Curve",
                    spec=chart.to_dict(),
                    width=480,
                    height=320,
                )
            )

    if show_aoq:
        aoq_list: list[float] = eval_res["aoq"]
        aoql: float = eval_res["aoql"]
        y_hi = max(1e-9, aoql * 1.2) if aoql > 0 else 1.0
        chart = build_plan_curve_chart(
            pd_list,
            aoq_list,
            x_title="(Incoming) Proportion Non-conforming",
            y_title="Average Outgoing Quality",
            x_field="pd",
            y_field="aoq",
            hlines=[(aoql, f"AOQL: {aoql:.3g}")],
            y_zero=True,
            y_domain=[0.0, y_hi],
        )
        if isinstance(target, jasp.Report):
            target.plot(f"{prefix}aoqCurve", "AOQ (Average Outgoing Quality) Curve", chart, width=480, height=320)
        else:
            target.append(
                jasp.VegaLitePlotNode(
                    id=f"{prefix}aoqCurve",
                    title="AOQ (Average Outgoing Quality) Curve",
                    spec=chart.to_dict(),
                    width=480,
                    height=320,
                )
            )

    if show_ati:
        ati_list: list[float] = eval_res["ati"]
        chart = build_plan_curve_chart(
            pd_list,
            ati_list,
            x_title="Proportion Non-conforming",
            y_title="Average Total Inspection",
            x_field="pd",
            y_field="ati",
        )
        if isinstance(target, jasp.Report):
            target.plot(f"{prefix}atiCurve", "ATI (Average Total Inspection) Curve", chart, width=480, height=320)
        else:
            target.append(
                jasp.VegaLitePlotNode(
                    id=f"{prefix}atiCurve",
                    title="ATI (Average Total Inspection) Curve",
                    spec=chart.to_dict(),
                    width=480,
                    height=320,
                )
            )

    if show_asn and eval_res.get("asn") is not None:
        asn_list: list[float] = eval_res["asn"]
        chart = build_plan_curve_chart(
            pd_list,
            asn_list,
            x_title="Proportion Non-conforming",
            y_title="Average Sample Number",
            x_field="pd",
            y_field="asn",
        )
        if isinstance(target, jasp.Report):
            target.plot(f"{prefix}asnCurve", "ASN (Average Sample Number) Curve", chart, width=480, height=320)
        else:
            target.append(
                jasp.VegaLitePlotNode(
                    id=f"{prefix}asnCurve",
                    title="ASN (Average Sample Number) Curve",
                    spec=chart.to_dict(),
                    width=480,
                    height=320,
                )
            )


# ---------------------------------------------------------------------------
# CreateAttributePlan
# ---------------------------------------------------------------------------


@jasp.analysis("CreateAttributePlan", options_model=CreateAttributePlanOptions)
def run_create_attribute_plan(opts: CreateAttributePlanOptions) -> jasp.Report:
    report = jasp.Report()

    aql = opts.acceptableQualityLevel
    rql = opts.rejectableQualityLevel
    pa_aql_req = 1.0 - opts.producerRisk
    pa_rql_req = opts.consumerRisk

    err = check_hypergeom(
        opts.proportionNonconformingFrom,
        opts.proportionNonconformingTo,
        opts.proportionNonconformingStep,
        opts.distribution,
        opts.lotSize,
        aql=aql,
        rql=rql,
    )
    if err is not None:
        report.callout("createAttributeError", err, level="error", title="Invalid Plan Settings")
        return report

    if aql >= rql:
        report.callout(
            "createAttributeError",
            "AQL (Acceptable Quality Level) value should be lower than RQL (Rejectable Quality Level) value.",
            level="error",
            title="Invalid Quality Constraints",
        )
        return report

    if pa_aql_req <= pa_rql_req:
        report.callout(
            "createAttributeError",
            "1 - \u03b1 (producer's risk) has to be greater than \u03b2 (consumer's risk).",
            level="error",
            title="Invalid Risk Constraints",
        )
        return report

    dist_key = normalize_distribution(opts.distribution)
    lot_for_search = opts.lotSize if dist_key == "hypergeom" else None

    try:
        plan_res = _find_attribute_plan_step(
            aql, pa_aql_req, rql, pa_rql_req, opts.distribution, lot_for_search
        )
    except ValueError as exc:
        report.callout("createAttributeError", str(exc), level="error", title="No Feasible Plan")
        return report

    n = plan_res["n"]
    c = plan_res["c"]
    pa_aql_act = plan_res["pa_aql"]
    pa_rql_act = plan_res["pa_rql"]

    if n > opts.lotSize:
        report.callout(
            "createAttributeError",
            (
                f"The generated sample size ({n}) exceeds the lot size ({opts.lotSize}). "
                "Review the plan settings or sampling design."
            ),
            level="error",
            title="Infeasible Plan",
        )
        return report

    report.table(
        "findPlanTable",
        "Generated Sampling Plan",
        columns=[
            jasp.TableColumn(key="metric", label="", type="string"),
            jasp.TableColumn(key="value", label="Value", type="int"),
        ],
        rows=[
            {"metric": "Sample Size", "value": n},
            {"metric": "Acceptance Number", "value": c},
        ],
    )

    report.table(
        "findProbTable",
        "Acceptance Probabilities at AQL and RQL",
        columns=[
            jasp.TableColumn(key="level", label="", type="string"),
            jasp.TableColumn(key="pd", label="Proportion Non-conforming", type="number"),
            jasp.TableColumn(key="pa", label="Acceptance Probability", type="number"),
            jasp.TableColumn(key="pr", label="Rejection Probability", type="number"),
        ],
        rows=[
            {"level": "AQL", "pd": aql, "pa": pa_aql_act, "pr": 1.0 - pa_aql_act},
            {"level": "RQL", "pd": rql, "pa": pa_rql_act, "pr": 1.0 - pa_rql_act},
        ],
    )

    report.text(
        "planDescription",
        f"If the number of defective items out of {n} sampled is \u2264 {c}, accept the lot. Reject otherwise.",
    )

    if (
        opts.summaryTable
        or opts.operatingCharacteristicCurve
        or opts.averageOutgoingQualityCurve
        or opts.averageTotalInspectionCurve
    ):
        eval_res = _eval_single_attribute_plan_step(
            n,
            c,
            opts.distribution,
            opts.lotSize,
            opts.proportionNonconformingFrom,
            opts.proportionNonconformingTo,
            opts.proportionNonconformingStep,
            (aql, rql),
            False,
        )
        if not eval_res["pd"]:
            report.callout(
                "createAttributeEmptyPlan",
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
# AnalyzeAttributePlan
# ---------------------------------------------------------------------------


def _build_single_attribute_section(opts: AnalyzeAttributePlanOptions) -> jasp.SectionNode | None:
    if opts.singlePlanSampleSize <= 0 or opts.singlePlanAcceptanceNumber < 0:
        return None
    children: list[jasp.ResultNode] = []
    n = opts.singlePlanSampleSize
    c = opts.singlePlanAcceptanceNumber
    r = opts.singlePlanRejectionNumber
    lot_size = opts.singlePlanLotSize

    err = validate_single_plan(lot_size, n, c, r)
    if err is None:
        err = check_hypergeom(
            opts.singlePlanProportionNonconformingFrom,
            opts.singlePlanProportionNonconformingTo,
            opts.singlePlanProportionNonconformingStep,
            opts.singlePlanDistribution,
            lot_size,
            aql=opts.singlePlanAssessmentAcceptableQualityLevel if opts.singlePlanAssessment else None,
            rql=opts.singlePlanAssessmentRejectableQualityLevel if opts.singlePlanAssessment else None,
        )
    if err is None:
        err = check_pd_errors(
            opts.singlePlanProportionNonconformingFrom,
            opts.singlePlanProportionNonconformingTo,
            opts.singlePlanProportionNonconformingStep,
        )
    if err is not None:
        children.append(
            jasp.CalloutNode(
                id="singlePlanError",
                title="Invalid Single Sampling Plan",
                content=err,
                level="error",
            )
        )
        return jasp.SectionNode(id="singleContainer", title="Single Sampling Plan", children=children)

    children.append(
        jasp.TableNode(
            id="singlePlanTable",
            title="Acceptance Sampling Plan",
            columns=[
                jasp.TableColumn(key="metric", label="", type="string"),
                jasp.TableColumn(key="value", label="Value", type="int"),
            ],
            rows=[
                {"metric": "Sample Size", "value": n},
                {"metric": "Acceptance Number", "value": c},
            ],
        )
    )

    extras: tuple[float, ...] = ()
    aql_rql_lines: tuple[float, float] | None = None
    if opts.singlePlanAssessment:
        aql = opts.singlePlanAssessmentAcceptableQualityLevel
        rql = opts.singlePlanAssessmentRejectableQualityLevel
        pa_aql_req = 1.0 - opts.singlePlanAssessmentProducerRisk
        pa_rql_req = opts.singlePlanAssessmentConsumerRisk
        if aql >= rql:
            children.append(
                jasp.CalloutNode(
                    id="singlePlanAssessError",
                    title="Invalid Risk Constraints",
                    content="AQL (Acceptable Quality Level) value should be lower than RQL (Rejectable Quality Level) value.",
                    level="error",
                )
            )
            return jasp.SectionNode(id="singleContainer", title="Single Sampling Plan", children=children)
        if pa_aql_req <= pa_rql_req:
            children.append(
                jasp.CalloutNode(
                    id="singlePlanAssessError",
                    title="Invalid Risk Constraints",
                    content="1 - \u03b1 (producer's risk) has to be greater than \u03b2 (consumer's risk).",
                    level="error",
                )
            )
            return jasp.SectionNode(id="singleContainer", title="Single Sampling Plan", children=children)
        extras = (aql, rql)
        aql_rql_lines = (aql, rql)

    need_eval = (
        opts.singlePlanAssessment
        or opts.singlePlanSummaryTable
        or opts.singlePlanOperatingCharacteristicCurve
        or opts.singlePlanAverageOutgoingQualityCurve
        or opts.singlePlanAverageTotalInspectionCurve
    )
    if need_eval:
        eval_res = _eval_single_attribute_plan_step(
            n,
            c,
            opts.singlePlanDistribution,
            lot_size,
            opts.singlePlanProportionNonconformingFrom,
            opts.singlePlanProportionNonconformingTo,
            opts.singlePlanProportionNonconformingStep,
            extras,
            True,
        )
        if not eval_res["pd"]:
            children.append(
                jasp.CalloutNode(
                    id="singlePlanEmptyError",
                    title="Invalid Plan",
                    content="No valid values found in the plan. Check the inputs.",
                    level="error",
                )
            )
            return jasp.SectionNode(id="singleContainer", title="Single Sampling Plan", children=children)

        if opts.singlePlanAssessment:
            aql = opts.singlePlanAssessmentAcceptableQualityLevel
            rql = opts.singlePlanAssessmentRejectableQualityLevel
            pa_aql_req = 1.0 - opts.singlePlanAssessmentProducerRisk
            pa_rql_req = opts.singlePlanAssessmentConsumerRisk
            pa_aql_act = _lookup_pa(eval_res["pd"], eval_res["pa"], aql)
            pa_rql_act = _lookup_pa(eval_res["pd"], eval_res["pa"], rql)
            assess = assess_plan_risks(aql, pa_aql_req, pa_aql_act, rql, pa_rql_req, pa_rql_act)
            children.append(
                jasp.TableNode(
                    id="singleRiskTable",
                    title=assess["title"],
                    columns=[
                        jasp.TableColumn(key="level", label="", type="string"),
                        jasp.TableColumn(key="pd", label="Proportion Non-conforming", type="number"),
                        jasp.TableColumn(key="required", label="Required P(accept)", type="number"),
                        jasp.TableColumn(key="actual", label="Actual P(accept)", type="number"),
                    ],
                    rows=assess["rows"],
                )
            )
            if assess["explanation"] is not None:
                children.append(
                    jasp.TextNode(
                        id="singleAssessExplanation",
                        content=assess["explanation"],
                    )
                )

        _append_plan_outputs(
            children,
            "single_",
            eval_res,
            show_summary=opts.singlePlanSummaryTable,
            show_oc=opts.singlePlanOperatingCharacteristicCurve,
            show_aoq=opts.singlePlanAverageOutgoingQualityCurve,
            show_ati=opts.singlePlanAverageTotalInspectionCurve,
            aql_rql_lines=aql_rql_lines,
        )

    return jasp.SectionNode(id="singleContainer", title="Single Sampling Plan", children=children)


def _build_multiple_attribute_section(opts: AnalyzeAttributePlanOptions) -> jasp.SectionNode | None:
    if len(opts.multiplePlanStages) <= 1:
        return None
    children: list[jasp.ResultNode] = []
    n_list = [s.sampleSize for s in opts.multiplePlanStages]
    c_list = [s.acceptanceNumber for s in opts.multiplePlanStages]
    r_list = [s.rejectionNumber for s in opts.multiplePlanStages]
    lot_size = opts.multiplePlanLotSize

    err = validate_multiple_plan(lot_size, n_list, c_list, r_list)
    if err is None:
        err = check_hypergeom(
            opts.multiplePlanProportionNonconformingFrom,
            opts.multiplePlanProportionNonconformingTo,
            opts.multiplePlanProportionNonconformingStep,
            opts.multiplePlanDistribution,
            lot_size,
            aql=opts.multiplePlanAssessmentAcceptableQualityLevel if opts.multiplePlanAssessment else None,
            rql=opts.multiplePlanAssessmentRejectableQualityLevel if opts.multiplePlanAssessment else None,
        )
    if err is None:
        err = check_pd_errors(
            opts.multiplePlanProportionNonconformingFrom,
            opts.multiplePlanProportionNonconformingTo,
            opts.multiplePlanProportionNonconformingStep,
        )
    if err is not None:
        children.append(
            jasp.CalloutNode(
                id="multiplePlanError",
                title="Invalid Multiple Sampling Plan",
                content=err,
                level="error",
            )
        )
        return jasp.SectionNode(id="multContainer", title="Multiple Sampling Plan", children=children)

    cum_n = np.cumsum(n_list).tolist()
    children.append(
        jasp.TableNode(
            id="multiplePlanTable",
            title="Acceptance Sampling Plan",
            columns=[
                jasp.TableColumn(key="stage", label="Sample", type="int"),
                jasp.TableColumn(key="n", label="Sample Size", type="int"),
                jasp.TableColumn(key="cum_n", label="Cum. Sample Size", type="int"),
                jasp.TableColumn(key="c", label="Acc. Number", type="int"),
                jasp.TableColumn(key="r", label="Rej. Number", type="int"),
            ],
            rows=[
                {"stage": i + 1, "n": n_list[i], "cum_n": int(cum_n[i]), "c": c_list[i], "r": r_list[i]}
                for i in range(len(n_list))
            ],
        )
    )

    extras: tuple[float, ...] = ()
    aql_rql_lines: tuple[float, float] | None = None
    if opts.multiplePlanAssessment:
        aql = opts.multiplePlanAssessmentAcceptableQualityLevel
        rql = opts.multiplePlanAssessmentRejectableQualityLevel
        pa_aql_req = 1.0 - opts.multiplePlanAssessmentProducerRisk
        pa_rql_req = opts.multiplePlanAssessmentConsumerRisk
        if aql >= rql:
            children.append(
                jasp.CalloutNode(
                    id="multiplePlanAssessError",
                    title="Invalid Risk Constraints",
                    content="AQL (Acceptable Quality Level) value should be lower than RQL (Rejectable Quality Level) value.",
                    level="error",
                )
            )
            return jasp.SectionNode(id="multContainer", title="Multiple Sampling Plan", children=children)
        if pa_aql_req <= pa_rql_req:
            children.append(
                jasp.CalloutNode(
                    id="multiplePlanAssessError",
                    title="Invalid Risk Constraints",
                    content="1 - \u03b1 (producer's risk) has to be greater than \u03b2 (consumer's risk).",
                    level="error",
                )
            )
            return jasp.SectionNode(id="multContainer", title="Multiple Sampling Plan", children=children)
        extras = (aql, rql)
        aql_rql_lines = (aql, rql)

    need_eval = (
        opts.multiplePlanAssessment
        or opts.multiplePlanSummaryTable
        or opts.multiplePlanOperatingCharacteristicCurve
        or opts.multiplePlanAverageOutgoingQualityCurve
        or opts.multiplePlanAverageTotalInspectionCurve
        or opts.multiplePlanAverageSampleNumberCurve
    )
    if need_eval:
        eval_res = _eval_multiple_attribute_plan_step(
            tuple(n_list),
            tuple(c_list),
            tuple(r_list),
            opts.multiplePlanDistribution,
            lot_size,
            opts.multiplePlanProportionNonconformingFrom,
            opts.multiplePlanProportionNonconformingTo,
            opts.multiplePlanProportionNonconformingStep,
            extras,
            True,
        )
        if not eval_res["pd"]:
            children.append(
                jasp.CalloutNode(
                    id="multiplePlanEmptyError",
                    title="Invalid Plan",
                    content="No valid values found in the plan. Check the inputs.",
                    level="error",
                )
            )
            return jasp.SectionNode(id="multContainer", title="Multiple Sampling Plan", children=children)

        if opts.multiplePlanAssessment:
            aql = opts.multiplePlanAssessmentAcceptableQualityLevel
            rql = opts.multiplePlanAssessmentRejectableQualityLevel
            pa_aql_req = 1.0 - opts.multiplePlanAssessmentProducerRisk
            pa_rql_req = opts.multiplePlanAssessmentConsumerRisk
            pa_aql_act = _lookup_pa(eval_res["pd"], eval_res["pa"], aql)
            pa_rql_act = _lookup_pa(eval_res["pd"], eval_res["pa"], rql)
            assess = assess_plan_risks(aql, pa_aql_req, pa_aql_act, rql, pa_rql_req, pa_rql_act)
            children.append(
                jasp.TableNode(
                    id="multipleRiskTable",
                    title=assess["title"],
                    columns=[
                        jasp.TableColumn(key="level", label="", type="string"),
                        jasp.TableColumn(key="pd", label="Proportion Non-conforming", type="number"),
                        jasp.TableColumn(key="required", label="Required P(accept)", type="number"),
                        jasp.TableColumn(key="actual", label="Actual P(accept)", type="number"),
                    ],
                    rows=assess["rows"],
                )
            )
            if assess["explanation"] is not None:
                children.append(
                    jasp.TextNode(
                        id="multipleAssessExplanation",
                        content=assess["explanation"],
                    )
                )

        _append_plan_outputs(
            children,
            "multiple_",
            eval_res,
            show_summary=opts.multiplePlanSummaryTable,
            show_oc=opts.multiplePlanOperatingCharacteristicCurve,
            show_aoq=opts.multiplePlanAverageOutgoingQualityCurve,
            show_ati=opts.multiplePlanAverageTotalInspectionCurve,
            show_asn=opts.multiplePlanAverageSampleNumberCurve,
            aql_rql_lines=aql_rql_lines,
        )

    return jasp.SectionNode(id="multContainer", title="Multiple Sampling Plan", children=children)


@jasp.analysis("AnalyzeAttributePlan", options_model=AnalyzeAttributePlanOptions)
def run_analyze_attribute_plan(opts: AnalyzeAttributePlanOptions) -> jasp.Report:
    report = jasp.Report()
    single_sec = _build_single_attribute_section(opts)
    if single_sec is not None:
        report.section(single_sec.id, single_sec.title, single_sec.children)
    mult_sec = _build_multiple_attribute_section(opts)
    if mult_sec is not None:
        report.section(mult_sec.id, mult_sec.title, mult_sec.children)
    return report
