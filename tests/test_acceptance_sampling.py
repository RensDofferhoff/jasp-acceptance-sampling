"""Comprehensive 4-layer test suite for `jasp-acceptance-sampling` (`jaspAcceptanceSamplingNeo`).

- Layer 0: Manifest, `Description.qml`, and QML control option parity (`check_qml_options=True`, 0 warnings)
- Layer 1: Exact statistical parity against Classic JASP `jaspAcceptanceSampling` golden snapshots & mathematical references across all 7 analyses
- Layer 2: Granular `@jasp.step(cache="auto")` warm-cache hit checks via `LocalDiskCas`
- Layer 3: D11 `_end` token safety (Unicode/special-char columns), QML wire envelopes, `assert_valid_document`, `assert_no_leaked_tokens(..., check_ids=True)`
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import optimize, stats

import jasp
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    assert_valid_module,
    make_encoded_dataset,
)

from jasp_acceptance_sampling import (
    MODULE,
    AnalyzeAttributePlanOptions,
    AnalyzeVariablePlanOptions,
    BayesianSamplingOptions,
    BayesianSSMforASOptions,
    CreateAttributePlanOptions,
    CreateVariablePlanOptions,
    DecideVariableLotsOptions,
    run_analyze_attribute_plan,
    run_analyze_variable_plan,
    run_bayesian_sampling,
    run_bayesian_ssm,
    run_create_attribute_plan,
    run_create_variable_plan,
    run_decide_variable_lots,
)
from jasp_acceptance_sampling._ssm_engine import (
    compute_ssm_diagnostics,
    create_diagnostic_markdown,
    create_diagnostic_messages,
    create_mixture_initial_values,
    normal_mixture_transport,
    ssm_log_prob_and_grad,
)
from jasp_acceptance_sampling.bayesian_sampling import (
    compute_acceptance_number,
    compute_beta_binomial_pmf,
    compute_log_bayes_factor,
    compute_log_beta_tails,
    solve_impartial_prior,
    solve_three_region_prior,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _empty_dataset(tmp_path: Path) -> jasp.Dataset:
    return jasp.Dataset.from_polars(pl.DataFrame(), tmp_path / "empty.arrow", dataset_id="empty")


def _walk_nodes(nodes: list[Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for n in nodes:
        out[n.id] = n
        if getattr(n, "type", None) == "section":
            out.update(_walk_nodes(n.children))
    return out


def _find_node(doc: jasp.ResultDocument, node_id: str) -> Any:
    mapping = _walk_nodes(doc.nodes)
    if node_id not in mapping:
        raise KeyError(f"Node '{node_id}' not found in {sorted(mapping.keys())}")
    return mapping[node_id]


def _has_node(doc: jasp.ResultDocument, node_id: str) -> bool:
    return node_id in _walk_nodes(doc.nodes)


def _assert_doc_clean(doc: jasp.ResultDocument) -> None:
    assert_valid_document(doc)
    assert_no_leaked_tokens(doc, check_ids=True)


# ---------------------------------------------------------------------------
# Layer 0: Module Manifest, Description.qml & QML Option Parity
# ---------------------------------------------------------------------------


def test_layer0_module_manifest_and_qml_options() -> None:
    warnings = assert_valid_module(MODULE, check_qml_options=True)
    assert warnings == []
    assert set(MODULE.analyses.keys()) == {
        "CreateAttributePlan",
        "AnalyzeAttributePlan",
        "CreateVariablePlan",
        "AnalyzeVariablePlan",
        "DecideVariableLots",
        "BayesianSampling",
        "BayesianSSMforAS",
    }


# ---------------------------------------------------------------------------
# Layer 1A: CreateAttributePlan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dist", "exp_n", "exp_c", "exp_pa_aql", "exp_pa_rql"),
    [
        ("binomial", 77, 7, 0.9615227544275675, 0.0925337815147236),
        ("hypergeometric", 67, 6, 0.9563591668027163, 0.09942186772263614),
        ("poisson", 79, 7, 0.9517877436156565, 0.0962646593859186),
    ],
)
def test_create_attribute_plan_golden_parity(
    dist: str, exp_n: int, exp_c: int, exp_pa_aql: float, exp_pa_rql: float
) -> None:
    out = jasp.run_analysis(
        run_create_attribute_plan,
        None,
        {
            "lotSize": 1000,
            "acceptableQualityLevel": 0.05,
            "rejectableQualityLevel": 0.15,
            "producerRisk": 0.05,
            "consumerRisk": 0.10,
            "proportionNonconformingFrom": 0.0,
            "proportionNonconformingTo": 0.15,
            "proportionNonconformingStep": 0.01,
            "distribution": dist,
            "summaryTable": True,
            "operatingCharacteristicCurve": True,
            "averageOutgoingQualityCurve": True,
            "averageTotalInspectionCurve": True,
        },
    )
    _assert_doc_clean(out.document)
    plan_tbl = _find_node(out.document, "findPlanTable")
    assert plan_tbl.rows[0]["value"] == exp_n
    assert plan_tbl.rows[1]["value"] == exp_c

    prob_tbl = _find_node(out.document, "findProbTable")
    assert prob_tbl.rows[0]["pa"] == pytest.approx(exp_pa_aql, abs=1e-10)
    assert prob_tbl.rows[1]["pa"] == pytest.approx(exp_pa_rql, abs=1e-10)
    assert prob_tbl.rows[0]["pr"] == pytest.approx(1.0 - exp_pa_aql, abs=1e-10)

    assert _has_node(out.document, "summaryTable")
    assert _has_node(out.document, "ocCurve")
    assert _has_node(out.document, "aoqCurve")
    assert _has_node(out.document, "atiCurve")


def test_create_attribute_plan_summary_and_infeasible_lot_size() -> None:
    # Golden summary table check (0.02, 0.20, 0.09, 0.15)
    for dist, lot_n, step, exp_pa_002 in [
        ("binomial", 1000, 0.01, 0.96014),
        ("hypergeometric", 800, 0.01, 0.961762),
        ("poisson", 1000, 0.03, 0.953772),
    ]:
        out = jasp.run_analysis(
            run_create_attribute_plan,
            None,
            {
                "lotSize": lot_n,
                "acceptableQualityLevel": 0.02,
                "rejectableQualityLevel": 0.20,
                "producerRisk": 0.09,
                "consumerRisk": 0.15,
                "proportionNonconformingFrom": 0.05,
                "proportionNonconformingTo": 0.35,
                "proportionNonconformingStep": step,
                "distribution": dist,
                "summaryTable": True,
            },
        )
        _assert_doc_clean(out.document)
        summary = _find_node(out.document, "summaryTable")
        assert summary.rows[0]["pd"] == pytest.approx(0.02, abs=1e-6)
        assert summary.rows[0]["pa"] == pytest.approx(exp_pa_002, abs=1e-6)

    # Infeasible n > lotSize (regression test: AQL=0.01, RQL=0.06 -> n=110 binom, 112 poisson)
    for dist, exp_n in [("binomial", 110), ("poisson", 112)]:
        out_bad = jasp.run_analysis(
            run_create_attribute_plan,
            None,
            {
                "lotSize": 20,
                "acceptableQualityLevel": 0.01,
                "rejectableQualityLevel": 0.06,
                "producerRisk": 0.05,
                "consumerRisk": 0.10,
                "distribution": dist,
            },
        )
        _assert_doc_clean(out_bad.document)
        err_node = _find_node(out_bad.document, "createAttributeError")
        assert f"generated sample size ({exp_n}) exceeds the lot size (20)" in err_node.content

    # Error handling: AQL >= RQL, 1 - alpha <= beta, hypergeom non-integer
    for bad_opts in [
        {"acceptableQualityLevel": 0.20, "rejectableQualityLevel": 0.10},
        {"producerRisk": 0.90, "consumerRisk": 0.15},
        {"distribution": "hypergeometric", "lotSize": 105, "proportionNonconformingStep": 0.01},
    ]:
        out_e = jasp.run_analysis(run_create_attribute_plan, None, bad_opts)
        _assert_doc_clean(out_e.document)
        assert _has_node(out_e.document, "createAttributeError")


# ---------------------------------------------------------------------------
# Layer 1B: AnalyzeAttributePlan (Single & Multiple Stage)
# ---------------------------------------------------------------------------


def test_analyze_attribute_plan_single_and_multistage_golden_parity() -> None:
    # Single hypergeom assess (N=100, n=50, c=2, r=3 -> pa(0.05)=0.5, pa(0.15)=0.0019098846)
    out_single = jasp.run_analysis(
        run_analyze_attribute_plan,
        None,
        {
            "singlePlanLotSize": 100,
            "singlePlanSampleSize": 50,
            "singlePlanAcceptanceNumber": 2,
            "singlePlanRejectionNumber": 3,
            "singlePlanDistribution": "hypergeometric",
            "singlePlanProportionNonconformingFrom": 0.0,
            "singlePlanProportionNonconformingTo": 1.0,
            "singlePlanProportionNonconformingStep": 0.5,
            "singlePlanAssessment": True,
            "singlePlanAssessmentAcceptableQualityLevel": 0.05,
            "singlePlanAssessmentRejectableQualityLevel": 0.15,
            "singlePlanAssessmentProducerRisk": 0.05,
            "singlePlanAssessmentConsumerRisk": 0.10,
            "singlePlanSummaryTable": True,
            "singlePlanOperatingCharacteristicCurve": True,
            "singlePlanAverageOutgoingQualityCurve": True,
            "singlePlanAverageTotalInspectionCurve": True,
            "multiplePlanStages": [],
        },
    )
    _assert_doc_clean(out_single.document)
    risk_tbl = _find_node(out_single.document, "singleRiskTable")
    assert "CAN NOT" in risk_tbl.title
    assert risk_tbl.rows[0]["actual"] == pytest.approx(0.5, abs=1e-10)
    assert risk_tbl.rows[1]["actual"] == pytest.approx(0.0019098846104849284, abs=1e-10)
    assert _has_node(out_single.document, "singleAssessExplanation")
    assert _has_node(out_single.document, "single_ocCurve")
    assert _has_node(out_single.document, "single_aoqCurve")
    assert _has_node(out_single.document, "single_atiCurve")

    # 6-stage binomial assess (golden: pa(0.05)=0.125802108333, pa(0.15)=0.0005692161013)
    stages_6 = [
        {"sampleSize": 46, "acceptanceNumber": c, "rejectionNumber": r}
        for c, r in [(0, 3), (1, 3), (2, 4), (3, 5), (4, 6), (6, 7)]
    ]
    out_mult = jasp.run_analysis(
        run_analyze_attribute_plan,
        None,
        {
            "multiplePlanLotSize": 800,
            "multiplePlanStagesCount": 6,
            "multiplePlanStages": stages_6,
            "multiplePlanDistribution": "binomial",
            "multiplePlanProportionNonconformingFrom": 0.0,
            "multiplePlanProportionNonconformingTo": 0.75,
            "multiplePlanProportionNonconformingStep": 0.05,
            "multiplePlanAssessment": True,
            "multiplePlanAssessmentAcceptableQualityLevel": 0.05,
            "multiplePlanAssessmentRejectableQualityLevel": 0.15,
            "multiplePlanAssessmentProducerRisk": 0.05,
            "multiplePlanAssessmentConsumerRisk": 0.10,
            "multiplePlanSummaryTable": True,
            "multiplePlanOperatingCharacteristicCurve": True,
            "multiplePlanAverageOutgoingQualityCurve": True,
            "multiplePlanAverageTotalInspectionCurve": True,
            "multiplePlanAverageSampleNumberCurve": True,
        },
    )
    _assert_doc_clean(out_mult.document)
    m_risk = _find_node(out_mult.document, "multipleRiskTable")
    assert "CAN NOT" in m_risk.title
    assert m_risk.rows[0]["actual"] == pytest.approx(0.12580210833300293, abs=1e-10)
    assert m_risk.rows[1]["actual"] == pytest.approx(0.0005692161013474646, abs=1e-10)
    assert _has_node(out_mult.document, "multiple_asnCurve")

    # 3-stage hypergeom + poisson ASN/AOQ/ATI curves
    stages_3 = [
        {"sampleSize": 35, "acceptanceNumber": 0, "rejectionNumber": 2},
        {"sampleSize": 45, "acceptanceNumber": 3, "rejectionNumber": 5},
        {"sampleSize": 55, "acceptanceNumber": 6, "rejectionNumber": 7},
    ]
    for dist in ("hypergeometric", "poisson"):
        out_d = jasp.run_analysis(
            run_analyze_attribute_plan,
            None,
            {
                "multiplePlanLotSize": 600,
                "multiplePlanStagesCount": 3,
                "multiplePlanStages": stages_3,
                "multiplePlanDistribution": dist,
                "multiplePlanProportionNonconformingFrom": 0.05,
                "multiplePlanProportionNonconformingTo": 0.35,
                "multiplePlanProportionNonconformingStep": 0.05,
                "multiplePlanAverageOutgoingQualityCurve": True,
                "multiplePlanAverageTotalInspectionCurve": True,
                "multiplePlanAverageSampleNumberCurve": True,
            },
        )
        _assert_doc_clean(out_d.document)
        assert _has_node(out_d.document, "multiple_aoqCurve")
        assert _has_node(out_d.document, "multiple_atiCurve")
        assert _has_node(out_d.document, "multiple_asnCurve")


# ---------------------------------------------------------------------------
# Layer 1C: CreateVariablePlan & AnalyzeVariablePlan
# ---------------------------------------------------------------------------


def test_create_and_analyze_variable_plan_golden_parity() -> None:
    # CreateVariablePlan: Known SD -> n=24, k=1.3090992863183613
    out_known = jasp.run_analysis(
        run_create_variable_plan,
        None,
        {
            "lotSize": 1000,
            "acceptableQualityLevel": 0.05,
            "rejectableQualityLevel": 0.15,
            "producerRisk": 0.05,
            "consumerRisk": 0.10,
            "historicalSdKnown": True,
            "summaryTable": True,
            "operatingCharacteristicCurve": True,
            "averageOutgoingQualityCurve": True,
            "averageTotalInspectionCurve": True,
        },
    )
    _assert_doc_clean(out_known.document)
    pt_k = _find_node(out_known.document, "planTable")
    assert pt_k.rows[0]["n"] == 24
    assert pt_k.rows[0]["k"] == pytest.approx(1.3090992863183613, abs=1e-10)
    assert "historical standard deviation" in _find_node(out_known.document, "decisionInfo").content

    # CreateVariablePlan: Unknown SD -> n=44, k=1.310942 (within 2e-6 of R uniroot 1.3109411)
    out_unk = jasp.run_analysis(
        run_create_variable_plan,
        None,
        {
            "lotSize": 1000,
            "acceptableQualityLevel": 0.05,
            "rejectableQualityLevel": 0.15,
            "producerRisk": 0.05,
            "consumerRisk": 0.10,
            "historicalSdKnown": False,
            "summaryTable": True,
            "operatingCharacteristicCurve": True,
            "averageOutgoingQualityCurve": True,
            "averageTotalInspectionCurve": True,
        },
    )
    _assert_doc_clean(out_unk.document)
    pt_u = _find_node(out_unk.document, "planTable")
    assert pt_u.rows[0]["n"] == 44
    assert pt_u.rows[0]["k"] == pytest.approx(1.3109411265168158, abs=2e-6)
    assert "sample standard deviation" in _find_node(out_unk.document, "decisionInfo").content

    # AnalyzeVariablePlan: summary table parity (n=3, k=1.046)
    for sd_known, exp_pa_020 in [(True, 0.361672), (False, 0.466383)]:
        out_av = jasp.run_analysis(
            run_analyze_variable_plan,
            None,
            {
                "sampleSize": 3,
                "kValue": 1.046,
                "historicalSdKnown": sd_known,
                "proportionNonconformingFrom": 0.20,
                "proportionNonconformingTo": 0.80,
                "proportionNonconformingStep": 0.05,
                "summaryTable": True,
                "operatingCharacteristicCurve": True,
                "averageOutgoingQualityCurve": True,
                "averageTotalInspectionCurve": True,
            },
        )
        _assert_doc_clean(out_av.document)
        sm = _find_node(out_av.document, "summaryTable")
        assert sm.rows[0]["pd"] == pytest.approx(0.20, abs=1e-6)
        assert sm.rows[0]["pa"] == pytest.approx(exp_pa_020, abs=1e-6)

    # AnalyzeVariablePlan: assess risk points (n=6, k=0.789)
    out_ar1 = jasp.run_analysis(
        run_analyze_variable_plan,
        None,
        {
            "lotSize": 1000,
            "sampleSize": 6,
            "kValue": 0.789,
            "historicalSdKnown": True,
            "planAssessment": True,
            "planAssessmentAcceptableQualityLevel": 0.001,
            "planAssessmentRejectableQualityLevel": 0.09,
            "planAssessmentProducerRisk": 0.15,
            "planAssessmentConsumerRisk": 0.23,
        },
    )
    _assert_doc_clean(out_ar1.document)
    rt1 = _find_node(out_ar1.document, "riskTable")
    assert "CAN NOT" in rt1.title
    assert rt1.rows[1]["actual"] == pytest.approx(0.9117352683719349, abs=1e-9)

    out_ar2 = jasp.run_analysis(
        run_analyze_variable_plan,
        None,
        {
            "lotSize": 1000,
            "sampleSize": 6,
            "kValue": 0.789,
            "historicalSdKnown": False,
            "planAssessment": True,
            "planAssessmentAcceptableQualityLevel": 0.001,
            "planAssessmentRejectableQualityLevel": 0.09,
            "planAssessmentProducerRisk": 0.05,
            "planAssessmentConsumerRisk": 0.915,
        },
    )
    _assert_doc_clean(out_ar2.document)
    rt2 = _find_node(out_ar2.document, "riskTable")
    assert "CAN meet" in rt2.title
    assert rt2.rows[1]["actual"] == pytest.approx(0.8921473453591741, abs=1e-9)


# ---------------------------------------------------------------------------
# Layer 1D: DecideVariableLots (Summary Stats + Dataset)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("opts_dict", "expected_decision"),
    [
        # LSL only, unknown SD -> Accept (Z = (1.5-0.1)/1 = 1.4 >= 1.309)
        (
            {
                "sampleStatistics": True,
                "sampleSize": 24,
                "sampleMean": 1.5,
                "sampleSd": 1.0,
                "kValue": 1.309,
                "lowerSpecificationLimit": True,
                "lowerSpecificationLimitValue": 0.1,
                "historicalSdKnown": False,
            },
            "Accept",
        ),
        # LSL only, known SD=2.4 -> Reject (Z = (1.5-0.5)/2.4 = 0.4167 < 1.309)
        (
            {
                "sampleStatistics": True,
                "sampleSize": 24,
                "sampleMean": 1.5,
                "sampleSd": 1.0,
                "kValue": 1.309,
                "lowerSpecificationLimit": True,
                "lowerSpecificationLimitValue": 0.5,
                "historicalSdKnown": True,
                "historicalSd": 2.4,
            },
            "Reject",
        ),
        # USL only, unknown SD -> Reject (230) & Accept (232)
        (
            {
                "sampleStatistics": True,
                "sampleSize": 125,
                "sampleMean": 172.3,
                "sampleSd": 23.7,
                "kValue": 2.5,
                "upperSpecificationLimit": True,
                "upperSpecificationLimitValue": 230.0,
            },
            "Reject",
        ),
        (
            {
                "sampleStatistics": True,
                "sampleSize": 125,
                "sampleMean": 172.3,
                "sampleSd": 23.7,
                "kValue": 2.5,
                "upperSpecificationLimit": True,
                "upperSpecificationLimitValue": 232.0,
            },
            "Accept",
        ),
        # Both LSL & USL, unknown SD -> Reject (LSL=17) & Accept (LSL=16)
        (
            {
                "sampleStatistics": True,
                "sampleSize": 785,
                "sampleMean": 35.2,
                "sampleSd": 8.92,
                "kValue": 2.0,
                "lowerSpecificationLimit": True,
                "lowerSpecificationLimitValue": 17.0,
                "upperSpecificationLimit": True,
                "upperSpecificationLimitValue": 60.0,
                "historicalSdKnown": False,
            },
            "Reject",
        ),
        (
            {
                "sampleStatistics": True,
                "sampleSize": 785,
                "sampleMean": 35.2,
                "sampleSd": 8.92,
                "kValue": 2.0,
                "lowerSpecificationLimit": True,
                "lowerSpecificationLimitValue": 16.0,
                "upperSpecificationLimit": True,
                "upperSpecificationLimitValue": 60.0,
                "historicalSdKnown": False,
            },
            "Accept",
        ),
        # Both LSL & USL, known SD -> Reject (USL=55) & Accept (USL=56)
        (
            {
                "sampleStatistics": True,
                "sampleSize": 785,
                "sampleMean": 35.2,
                "sampleSd": 8.92,
                "kValue": 2.0,
                "lowerSpecificationLimit": True,
                "lowerSpecificationLimitValue": 10.0,
                "upperSpecificationLimit": True,
                "upperSpecificationLimitValue": 55.0,
                "historicalSdKnown": True,
                "historicalSd": 10.12,
                "acceptableQualityLevel": 0.05,
                "rejectableQualityLevel": 0.15,
            },
            "Reject",
        ),
        (
            {
                "sampleStatistics": True,
                "sampleSize": 785,
                "sampleMean": 35.2,
                "sampleSd": 8.92,
                "kValue": 2.0,
                "lowerSpecificationLimit": True,
                "lowerSpecificationLimitValue": 10.0,
                "upperSpecificationLimit": True,
                "upperSpecificationLimitValue": 56.0,
                "historicalSdKnown": True,
                "historicalSd": 10.12,
                "acceptableQualityLevel": 0.05,
                "rejectableQualityLevel": 0.15,
            },
            "Accept",
        ),
    ],
)
def test_decide_variable_lots_summary_stats_golden_parity(
    tmp_path: Path, opts_dict: dict[str, Any], expected_decision: str
) -> None:
    ds = _empty_dataset(tmp_path)
    out = jasp.run_analysis(run_decide_variable_lots, ds, opts_dict)
    _assert_doc_clean(out.document)
    dec_txt = _find_node(out.document, "decisionOutput").content
    assert f"**{expected_decision}** lot." in dec_txt


def test_decide_variable_lots_dataset_mode(tmp_path: Path) -> None:
    vals = [10.1, 10.4, 9.8, 10.2, 10.0, 10.3, 9.9, 10.5, 10.1, 10.0]
    ds = jasp.Dataset.from_polars(pl.DataFrame({"weight": vals}), tmp_path / "weights.arrow")
    out = jasp.run_analysis(
        run_decide_variable_lots,
        ds,
        {
            "measurement": "weight",
            "sampleStatistics": False,
            "kValue": 1.5,
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 9.0,
            "upperSpecificationLimit": True,
            "upperSpecificationLimitValue": 11.5,
            "historicalSdKnown": False,
        },
    )
    _assert_doc_clean(out.document)
    tbl = _find_node(out.document, "decisionTable")
    assert "weight" in tbl.title
    assert tbl.rows[0]["n"] == len(vals)
    assert tbl.rows[0]["mean"] == pytest.approx(float(np.mean(vals)), abs=1e-12)
    assert tbl.rows[0]["sd"] == pytest.approx(float(np.std(vals, ddof=1)), abs=1e-12)
    assert "**Accept** lot." in _find_node(out.document, "decisionOutput").content


# ---------------------------------------------------------------------------
# Layer 1E: BayesianSampling (Planning, Inference, Priors, High-Precision Math)
# ---------------------------------------------------------------------------


def test_bayesian_sampling_default_two_region_golden_parity() -> None:
    out = jasp.run_analysis(
        run_bayesian_sampling,
        None,
        {
            "planningPlanTable": True,
            "planningPriorPlot": True,
            "planningThreeHypothesisBayesFactorTable": True,
            "inferencePosterior": True,
            "inferenceDecisionTable": True,
            "inferencePosteriorPlot": True,
            "inferencePosteriorPredictivePlot": True,
        },
    )
    _assert_doc_clean(out.document)

    # Golden plan table (two-region unimodal: AQL=0.05, RQL=0.15)
    plan_tbl = _find_node(out.document, "planTable")
    assert len(plan_tbl.rows) == 3
    assert (plan_tbl.rows[0]["c"], plan_tbl.rows[0]["n"]) == (0, 19)
    assert plan_tbl.rows[0]["prior_p"] == pytest.approx(0.5, abs=1e-8)
    assert plan_tbl.rows[0]["post_p"] == pytest.approx(0.9707999099677395, abs=1e-7)
    assert plan_tbl.rows[0]["bf_odds"] == pytest.approx(33.24646975044229, abs=1e-5)
    assert (plan_tbl.rows[1]["c"], plan_tbl.rows[1]["n"]) == (1, 30)
    assert plan_tbl.rows[1]["bf_odds"] == pytest.approx(31.22311956146053, abs=1e-5)
    assert (plan_tbl.rows[2]["c"], plan_tbl.rows[2]["n"]) == (2, 40)
    assert plan_tbl.rows[2]["bf_odds"] == pytest.approx(30.074052635767636, abs=1e-5)

    # Golden three-hypothesis BF table
    three_tbl = _find_node(out.document, "threeBFTable")
    r0 = three_tbl.rows[0]
    assert r0["prior_good"] + r0["prior_middle"] + r0["prior_bad"] == pytest.approx(1.0, abs=1e-12)
    assert r0["post_good"] + r0["post_middle"] + r0["post_bad"] == pytest.approx(1.0, abs=1e-12)
    assert r0["BF_GB"] == pytest.approx(65.20043028013541, rel=1e-6)
    assert r0["BF_GM"] == pytest.approx(3.7176116455197614, rel=1e-6)
    assert r0["BF_MB"] == pytest.approx(17.538257488167424, rel=1e-6)

    # Golden inference decision table (n=30, d=0, N=100)
    inf_tbl = _find_node(out.document, "inferenceDecisionTable")
    by_metric = {row["metric"]: row["value"] for row in inf_tbl.rows}
    assert by_metric["Sample Size (n)"] == "30"
    assert by_metric["Defectives (d)"] == "0"
    assert by_metric["Acceptance Number (c)"] == "1"
    assert float(by_metric["Bayes Factor"]) == pytest.approx(188.832, abs=1e-3)
    assert float(by_metric["PPD Good (\u2264 5 defectives in lot)"]) == pytest.approx(0.889, abs=1e-3)
    assert float(by_metric["PPD Middle (> 5 & \u2264 15 defectives)"]) == pytest.approx(0.110, abs=1e-3)
    assert float(by_metric["PPD Bad (> 15 defectives in lot)"]) == pytest.approx(0.001, abs=1e-3)

    assert _has_node(out.document, "distPlotPrior")
    assert _has_node(out.document, "distPlotPosterior")
    assert _has_node(out.document, "ppdPlot")


def test_bayesian_sampling_three_region_and_u_shaped_priors() -> None:
    # Three-region impartial prior (AQL=0.05, RQL=0.15)
    out3 = jasp.run_analysis(
        run_bayesian_sampling,
        None,
        {
            "planningPriorDistribution": "impartialThreeRegion",
            "planningPlanTable": True,
            "planningPriorPlot": True,
            "planningThreeHypothesisBayesFactorTable": True,
            "inferencePosterior": True,
            "inferenceDecisionTable": True,
            "inferencePosteriorPlot": True,
            "inferencePosteriorPredictivePlot": True,
        },
    )
    _assert_doc_clean(out3.document)
    p3 = _find_node(out3.document, "planTable")
    assert (p3.rows[0]["c"], p3.rows[0]["n"]) == (0, 18)
    assert p3.rows[0]["bf_odds"] == pytest.approx(33.98673537001766, rel=1e-6)
    assert (p3.rows[1]["c"], p3.rows[1]["n"]) == (1, 31)
    assert p3.rows[1]["bf_odds"] == pytest.approx(32.86195747121032, rel=1e-6)
    t3 = _find_node(out3.document, "threeBFTable")
    assert t3.rows[0]["BF_GB"] == pytest.approx(53.264767337183784, rel=1e-6)
    i3 = {row["metric"]: row["value"] for row in _find_node(out3.document, "inferenceDecisionTable").rows}
    assert i3["Acceptance Number (c)"] == "0"
    assert float(i3["Bayes Factor"]) == pytest.approx(259.514, abs=1e-3)
    assert float(i3["PPD Good (\u2264 5 defectives in lot)"]) == pytest.approx(0.943, abs=1e-3)

    # Exact U-shaped custom location calibration & plot with diverging endpoint densities
    a_u, b_u = solve_impartial_prior(0.95, 0.1, shape="uShaped")
    assert a_u == pytest.approx(0.294771218818453057, abs=1e-9)
    assert b_u == pytest.approx(0.962882695727286968, abs=1e-9)

    out_u = jasp.run_analysis(
        run_bayesian_sampling,
        None,
        {
            "planningAcceptableQualityLevel": 0.05,
            "planningRejectableQualityLevel": 0.10,
            "planningPriorDistribution": "impartial",
            "planningPriorImpartialShape": "uShaped",
            "planningPriorImpartialCustomLocation": True,
            "planningPriorImpartialLocation": 0.95,
            "planningPriorPlot": True,
            "inferencePosterior": True,
            "inferencePosteriorPlot": True,
            "inferencePosteriorPredictivePlot": True,
        },
    )
    _assert_doc_clean(out_u.document)
    assert _has_node(out_u.document, "distPlotPrior")
    assert _has_node(out_u.document, "distPlotPosterior")

    # Three-region shape constraints: exact uniform boundary & U-shaped rejection
    for constraint in ("none", "nonUShaped", "bothAtLeastOne"):
        au, bu = solve_three_region_prior(1.0 / 3.0, 2.0 / 3.0, constraint=constraint)
        assert au == pytest.approx(1.0, abs=1e-8)
        assert bu == pytest.approx(1.0, abs=1e-8)
    with pytest.raises(ValueError, match="shape constraint"):
        solve_three_region_prior(0.1, 0.9, constraint="nonUShaped")

    # Extreme custom prior Beta(1, 10000): exact BF = (2^10001 - 1)/(2^10000 - 1) ~= 2
    lbf, _ = compute_log_bayes_factor(0.5, 1, 0, 1.0, 10000.0)
    assert float(lbf) == pytest.approx(math.log(2.0), abs=1e-10)

    # Exact acceptance ties for Uniform(1,1), q=0.5: BF = 2^(n+1) - 1
    for n_tie in (1, 5, 10):
        target = float(2 ** (n_tie + 1) - 1)
        assert compute_acceptance_number(n_tie, 0.5, target, 1.0, 1.0) == 0

    # Beta-Binomial PMF stability with concentrated parameters
    pmf = compute_beta_binomial_pmf(np.arange(0, 11), 10, 1e9, 1e9)
    assert float(np.sum(pmf)) == pytest.approx(1.0, abs=1e-12)
    assert pmf[5] == pytest.approx(float(stats.binom.pmf(5, 10, 0.5)), abs=1e-6)


# ---------------------------------------------------------------------------
# Layer 1F: BayesianSSMforAS (Exact Transport, Gradients, Diagnostics & E2E)
# ---------------------------------------------------------------------------


def test_ssm_mixture_transport_gradients_and_extreme_logits() -> None:
    z = np.array([-8.0, -3.0, -0.5, 0.0, 0.5, 3.0, 8.0])
    for sigma in (0.02, 0.2, 1.2):
        eta, dz, ds = normal_mixture_transport(z, sigma)
        broad = math.hypot(sigma, 1.5)
        for zi, ei in zip(z.tolist(), eta.tolist()):
            if zi == 0.0:
                assert ei == 0.0
            else:
                log_tail = float(stats.norm.logsf(abs(zi)))
                root = float(
                    optimize.brentq(
                        lambda x: math.log(
                            0.95 * float(stats.norm.sf(x / sigma))
                            + 0.05 * float(stats.norm.sf(x / broad))
                        )
                        - log_tail,
                        0.0,
                        max(1.0, abs(zi) * broad),
                        xtol=1e-12,
                    )
                )
                assert ei == pytest.approx(math.copysign(root, zi), abs=1e-9)

    # Analytical gradient vs finite difference (complex model K=2)
    y = np.array([1.0, 5.0, 8.0, 2.0, 3.0])
    n = np.full(5, 78.0)
    X_raw = np.column_stack([np.arange(1, 6, dtype=float), np.arange(1, 6, dtype=float) ** 2])
    X = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0, ddof=1)
    u = np.array([-1.9, math.log(0.3), -1.2, 0.25, 2.8, -0.4, 0.5, -0.3])
    _, grad = ssm_log_prob_and_grad(u, y, n, 2.5, 4.0, 0.7, X=X, prior_beta_scale=1.3)
    fd = np.zeros_like(u)
    eps = 1e-6
    for j in range(u.size):
        up = u.copy()
        um = u.copy()
        up[j] += eps
        um[j] -= eps
        fd[j] = (
            ssm_log_prob_and_grad(up, y, n, 2.5, 4.0, 0.7, X=X, prior_beta_scale=1.3)[0]
            - ssm_log_prob_and_grad(um, y, n, 2.5, 4.0, 0.7, X=X, prior_beta_scale=1.3)[0]
        ) / (2.0 * eps)
    np.testing.assert_allclose(grad, fd, atol=2e-6)

    # Extreme logits (+/- 1000) remain finite with exact Beta-Binomial gradient
    for mu1_val in (-1000.0, -40.0, 0.0, 40.0, 1000.0):
        u_ext = np.array([mu1_val, 0.0])
        lp, g = ssm_log_prob_and_grad(u_ext, np.array([39.0]), np.array([78.0]), 0.1, 2.5, 1.0)
        assert math.isfinite(lp)
        assert np.all(np.isfinite(g))
        a_tot = 0.1 + 39.0
        b_tot = 2.5 + 39.0
        exp_g0 = a_tot - (a_tot + b_tot) * (1.0 / (1.0 + math.exp(-mu1_val)) if mu1_val >= 0 else math.exp(mu1_val) / (1.0 + math.exp(mu1_val)))
        assert g[0] == pytest.approx(exp_g0, abs=1e-9)

    # Initialization covers 4 scales and singleton T=1
    inits = create_mixture_initial_values(np.array([1, 5, 8, 2]), np.full(4, 78), chains=4, K=2)
    assert [math.exp(v[1]) for v in inits] == pytest.approx([0.08, 0.2, 0.5, 1.0])
    init1 = create_mixture_initial_values(np.array([2]), np.array([20]), chains=2, K=0)
    assert init1[0].size == 2


def test_ssm_diagnostics_unit_parity() -> None:
    rng = np.random.default_rng(42)
    n_draws, chains = 500, 4
    sampled = {
        "mu1": rng.normal(size=(n_draws, chains)),
        "sigma_eta": np.exp(rng.normal(size=(n_draws, chains))),
        "z_raw[1]": rng.normal(size=(n_draws, chains)),
    }
    sp = [
        {
            "divergent__": np.zeros(n_draws),
            "treedepth__": np.full(n_draws, 3.0),
            "energy__": 10.0 + rng.normal(size=n_draws),
        }
        for _ in range(chains)
    ]
    d = compute_ssm_diagnostics(sampled, sp, max_treedepth=10)
    assert create_diagnostic_messages(d) == []
    assert "do not prove convergence" in create_diagnostic_markdown(d, details=True)

    # Exact E-BFMI check (1:8 has var=6, mean(diff^2)=1 -> 1/6; alternating -> 10/3)
    s8 = {"mu1": rng.normal(size=(8, 2))}
    sp8 = [
        {"divergent__": np.zeros(8), "treedepth__": np.full(8, 2.0), "energy__": np.arange(1.0, 9.0)},
        {"divergent__": np.zeros(8), "treedepth__": np.full(8, 2.0), "energy__": np.array([1, 8, 2, 7, 3, 6, 4, 5], dtype=float)},
    ]
    d8 = compute_ssm_diagnostics(s8, sp8, max_treedepth=10)
    assert d8["sampler"][0]["bfmi"] == pytest.approx(1.0 / 6.0, abs=1e-12)
    assert d8["sampler"][1]["bfmi"] == pytest.approx(10.0 / 3.0, abs=1e-12)
    assert any("E-BFMI is below 0.3 in chain(s) 1" in m for m in create_diagnostic_messages(d8))

    # Separated chains trigger R-hat & ESS warnings; divergences & thinning flagged
    bad = dict(sampled)
    bad["mu1"] = sampled["mu1"] * 0.1 + np.array([-8.0, -4.0, 4.0, 8.0])
    sp_bad = [dict(x) for x in sp]
    sp_bad[0]["divergent__"] = np.concatenate([[1.0, 1.0], np.zeros(n_draws - 2)])
    d_bad = compute_ssm_diagnostics(bad, sp_bad, max_treedepth=10, thin=2)
    msgs = " ".join(create_diagnostic_messages(d_bad))
    assert "2 divergent transitions" in msgs
    assert "R-hat" in msgs
    assert "Thinning is enabled" in msgs


def test_bayesian_ssm_e2e_simple_complex_sorting_and_validation(tmp_path: Path) -> None:
    # Unsorted lots + deterministic reproducibility + simple model
    df = pl.DataFrame(
        {
            "count": [3, 1, 2, 1, 2],
            "n": [20, 20, 20, 20, 20],
            "N": [100, 100, 100, 100, 100],
            "time": [30, 10, 20, 5, 15],
            "temp": [22.0, 19.0, 21.0, 18.0, 20.0],
            "hum": [45.0, 60.0, 50.0, 55.0, 48.0],
        }
    )
    ds = jasp.Dataset.from_polars(df, tmp_path / "ssm.arrow")

    base_opts = {
        "defectCount": "count",
        "sampleSize": "n",
        "lotSize": "N",
        "lotNumber": "time",
        "covariates": [],
        "plotStateTimeSeries": True,
        "plotPosteriorPredictive": True,
        "plotLatestDefectRate": True,
        "mcmcDiagnosticReport": True,
        "mcmcDiagnosticOverviewTable": True,
        "mcmcDiagnosticOverviewTheta": True,
        "mcmcDiagnosticOverviewSigma": True,
        "mcmcDiagnosticOverviewPrediction": True,
        "advancedMcmcBurnin": 100,
        "advancedMcmcSamples": 120,
        "advancedMcmcChains": 2,
        "advancedMcmcSeed": 123,
        "advancedMcmcAdaptDelta": 0.9,
        "advancedMcmcMaxTreeDepth": 8,
    }
    out1 = jasp.run_analysis(run_bayesian_ssm, ds, base_opts)
    out2 = jasp.run_analysis(run_bayesian_ssm, ds, base_opts)
    _assert_doc_clean(out1.document)
    sm1 = _find_node(out1.document, "summaryTable").rows[0]
    sm2 = _find_node(out2.document, "summaryTable").rows[0]
    assert sm1 == sm2  # deterministic seed reproducibility
    assert sm1["t"] == "30"
    assert sm1["y"] == 3
    assert sm1["decision"] in {"Consider to Accept", "Consider to Reject", "Consider to Continue"}
    assert _has_node(out1.document, "ssm_statePlot")
    assert _has_node(out1.document, "predPlot")
    assert _has_node(out1.document, "postDist")
    assert _has_node(out1.document, "samplerDiagnostics")
    assert _has_node(out1.document, "mcmcSummary")

    # Complex model with 2 covariates
    comp_opts = dict(
        base_opts,
        covariates=["temp", "hum"],
        plotPredictorCoefficient=True,
        mcmcDiagnosticOverviewBeta=True,
    )
    out_c = jasp.run_analysis(run_bayesian_ssm, ds, comp_opts)
    _assert_doc_clean(out_c.document)
    pred_tbl = _find_node(out_c.document, "predictorSummary")
    assert [r["predictor"] for r in pred_tbl.rows] == ["temp", "hum"]
    assert _has_node(out_c.document, "betaPlot")
    mcmc_params = [r["parameter"] for r in _find_node(out_c.document, "mcmcSummary").rows]
    assert "beta_predictor[1] (temp)" in mcmc_params
    assert "beta_predictor[2] (hum)" in mcmc_params

    # Singleton & fully-inspected lot
    ds_one = jasp.Dataset.from_polars(
        pl.DataFrame({"count": [4], "n": [20], "N": [20], "time": [1]}), tmp_path / "ssm_one.arrow"
    )
    out_one = jasp.run_analysis(
        run_bayesian_ssm,
        ds_one,
        dict(base_opts, advancedMcmcChains=1, advancedMcmcBurnin=60, advancedMcmcSamples=60),
    )
    _assert_doc_clean(out_one.document)
    assert _find_node(out_one.document, "summaryTable").rows[0]["pred"] == 4

    # Validation error checks (defects > n, constant covariate, collinear covariates)
    ds_bad = jasp.Dataset.from_polars(
        pl.DataFrame({"count": [10, 1], "n": [5, 5], "N": [20, 20], "time": [1, 2], "c1": [5.0, 5.0]}),
        tmp_path / "ssm_bad.arrow",
    )
    out_bad = jasp.run_analysis(run_bayesian_ssm, ds_bad, base_opts)
    _assert_doc_clean(out_bad.document)
    assert "cannot exceed" in _find_node(out_bad.document, "analysisError").content

    ds_const = jasp.Dataset.from_polars(
        pl.DataFrame({"count": [1, 1], "n": [5, 5], "N": [20, 20], "time": [1, 2], "c1": [5.0, 5.0]}),
        tmp_path / "ssm_const.arrow",
    )
    out_const = jasp.run_analysis(run_bayesian_ssm, ds_const, dict(base_opts, covariates=["c1"]))
    _assert_doc_clean(out_const.document)
    assert "must vary" in _find_node(out_const.document, "analysisError").content


# ---------------------------------------------------------------------------
# Layer 2: Step DAG & LocalDiskCas Warm Cache Hit Verification
# ---------------------------------------------------------------------------


def test_layer2_local_disk_cas_hits(tmp_path: Path) -> None:
    cas = jasp.LocalDiskCas(tmp_path / "cas")

    # 1. CreateAttributePlan: toggling curves hits plan-search CAS step
    out_a1 = jasp.run_analysis(
        run_create_attribute_plan,
        None,
        {"operatingCharacteristicCurve": False},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    out_a2 = jasp.run_analysis(
        run_create_attribute_plan,
        None,
        {"operatingCharacteristicCurve": True, "averageOutgoingQualityCurve": True},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert out_a1.stats.misses_persisted >= 1
    assert out_a2.stats.hits >= 1

    # 2. BayesianSampling: toggling plots hits prior + inference CAS steps
    out_b1 = jasp.run_analysis(
        run_bayesian_sampling,
        None,
        {"planningPlanTable": True, "inferencePosterior": True, "inferenceDecisionTable": True},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    out_b2 = jasp.run_analysis(
        run_bayesian_sampling,
        None,
        {
            "planningPlanTable": True,
            "planningPriorPlot": True,
            "inferencePosterior": True,
            "inferenceDecisionTable": True,
            "inferencePosteriorPlot": True,
            "inferencePosteriorPredictivePlot": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert out_b1.stats.misses_persisted >= 2
    assert out_b2.stats.hits >= 2
    assert out_b2.stats.misses_persisted == 0

    # 3. BayesianSSMforAS: changing thresholds / toggling plots hits MCMC fit CAS step!
    ds = jasp.Dataset.from_polars(
        pl.DataFrame({"count": [1, 2, 1], "n": [20, 20, 20], "N": [100, 100, 100], "time": [1, 2, 3]}),
        tmp_path / "ssm_cas.arrow",
    )
    ssm_opts = {
        "defectCount": "count",
        "sampleSize": "n",
        "lotSize": "N",
        "lotNumber": "time",
        "advancedMcmcBurnin": 60,
        "advancedMcmcSamples": 60,
        "advancedMcmcChains": 1,
        "advancedMcmcSeed": 7,
        "plotStateTimeSeries": False,
        "plotPosteriorPredictive": False,
    }
    out_s1 = jasp.run_analysis(run_bayesian_ssm, ds, ssm_opts, cache=cas, cas_threshold_ms=0.0)
    out_s2 = jasp.run_analysis(
        run_bayesian_ssm,
        ds,
        dict(
            ssm_opts,
            settingsAcceptableQualityLevel=0.02,
            settingsRejectableQualityLevel=0.12,
            plotStateTimeSeries=True,
            plotPosteriorPredictive=True,
            plotLatestDefectRate=True,
            mcmcDiagnosticReport=True,
        ),
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert out_s1.stats.misses_persisted >= 1
    assert out_s2.stats.hits >= 1
    assert out_s2.stats.misses_persisted == 0


# ---------------------------------------------------------------------------
# Layer 3: D11 `_end` Token Safety & Live QML Wire Envelopes
# ---------------------------------------------------------------------------


def test_layer3_d11_encoded_columns_and_qml_wire_envelopes(tmp_path: Path) -> None:
    # 1. DecideVariableLots with D11-encoded Unicode column + QML {value, types} envelope
    col_meas = "Tensile Strength (N/mm\u00b2 \u2014 \uad6d\uc5b4)"
    df_meas = pl.DataFrame({col_meas: [10.2, 10.5, 9.9, 10.3, 10.1, 10.4, 10.0, 10.2]})
    ds_meas, d2t_meas = make_encoded_dataset(df_meas, tmp_path / "meas_av2", dataset_id="meas")
    tok_meas = d2t_meas[col_meas]
    assert tok_meas.startswith("jasp_enc_hex_") and tok_meas.endswith("_end")

    out_dec = jasp.run_analysis(
        run_decide_variable_lots,
        ds_meas,
        {
            "measurement": {"value": [tok_meas], "types": ["scale"]},
            "sampleStatistics": {"value": False, "optionKey": "sampleStatistics"},
            "kValue": "3/2",
            "lowerSpecificationLimit": True,
            "lowerSpecificationLimitValue": 9.0,
        },
    )
    _assert_doc_clean(out_dec.document)
    dec_tbl = _find_node(out_dec.document, "decisionTable")
    assert col_meas in dec_tbl.title

    # 2. BayesianSSMforAS with D11-encoded Unicode columns & covariates + QML envelopes
    c_def = "Defects (# \u2014 \ubd88\ub7c9)"
    c_n = "Inspected [n]"
    c_N = "Lot Size (N)"
    c_t = "Lot Index #"
    c_x1 = "Oven Temp (\u00b0C)"
    c_x2 = "Line Pressure [bar] \u2014 \u30e9\u30a4\u30f3"
    df_ssm = pl.DataFrame(
        {
            c_def: [1, 2, 1, 3, 2],
            c_n: [20, 20, 20, 20, 20],
            c_N: [100, 100, 100, 100, 100],
            c_t: [1, 2, 3, 4, 5],
            c_x1: [180.0, 185.0, 178.0, 192.0, 186.0],
            c_x2: [4.2, 4.5, 4.1, 4.8, 4.4],
        }
    )
    ds_ssm, d2t_ssm = make_encoded_dataset(df_ssm, tmp_path / "ssm_av2", dataset_id="ssm_enc")
    out_ssm = jasp.run_analysis(
        run_bayesian_ssm,
        ds_ssm,
        {
            "defectCount": {"value": d2t_ssm[c_def], "types": ["scale"]},
            "sampleSize": {"value": [d2t_ssm[c_n]], "types": ["scale"]},
            "lotSize": {"value": d2t_ssm[c_N], "types": ["scale"]},
            "lotNumber": {"value": d2t_ssm[c_t], "types": ["scale"]},
            "covariates": {"value": [d2t_ssm[c_x1], d2t_ssm[c_x2]], "types": ["scale", "scale"]},
            "plotStateTimeSeries": True,
            "plotPosteriorPredictive": True,
            "plotLatestDefectRate": True,
            "plotPredictorCoefficient": True,
            "mcmcDiagnosticReport": True,
            "mcmcDiagnosticOverviewTable": True,
            "mcmcDiagnosticOverviewBeta": True,
            "mcmcDiagnosticOverviewSigma": True,
            "advancedMcmcBurnin": 80,
            "advancedMcmcSamples": 80,
            "advancedMcmcChains": 2,
            "advancedMcmcSeed": 11,
            "advancedMcmcAdaptDelta": 0.9,
            "advancedMcmcMaxTreeDepth": 8,
        },
    )
    _assert_doc_clean(out_ssm.document)
    pred_tbl = _find_node(out_ssm.document, "predictorSummary")
    assert [r["predictor"] for r in pred_tbl.rows] == [c_x1, c_x2]
    mcmc_params = [r["parameter"] for r in _find_node(out_ssm.document, "mcmcSummary").rows]
    assert f"beta_predictor[1] ({c_x1})" in mcmc_params
    assert f"beta_predictor[2] ({c_x2})" in mcmc_params

    # 3. FormulaField & QML sentinel unwrapping check on plan options
    opts_attr = CreateAttributePlanOptions.model_validate(
        {
            "acceptableQualityLevel": {"value": "1/20", "optionKey": "aql"},
            "rejectableQualityLevel": "3/20",
            "lotSize": [1000],
            "distribution": {"value": "binomial", "optionKey": "dist"},
        }
    )
    assert opts_attr.acceptableQualityLevel == pytest.approx(0.05)
    assert opts_attr.rejectableQualityLevel == pytest.approx(0.15)
    assert opts_attr.lotSize == 1000


def test_edge_cases_ordinal_lot_numbers_collinearity_and_error_paths(tmp_path: Path) -> None:
    # 1. BayesianSSMforAS: Ordinal numeric-labeled lotNumber sorted numerically, not by Enum order
    df_ord = pl.DataFrame(
        {
            "count": [2, 5, 1],
            "n": [20, 20, 20],
            "N": [100, 100, 100],
            "lot": pl.Series("lot", ["10", "30", "2"], dtype=pl.Enum(["10", "30", "2"])),
        }
    )
    ds_ord = jasp.Dataset.from_polars(df_ord, tmp_path / "ord.arrow")
    out_ord = jasp.run_analysis(
        run_bayesian_ssm,
        ds_ord,
        {
            "defectCount": "count",
            "sampleSize": "n",
            "lotSize": "N",
            "lotNumber": "lot",
            "advancedMcmcBurnin": 50,
            "advancedMcmcSamples": 50,
            "advancedMcmcChains": 1,
            "advancedMcmcSeed": 5,
            "plotStateTimeSeries": True,
            "plotPosteriorPredictive": True,
        },
    )
    _assert_doc_clean(out_ord.document)
    sm = _find_node(out_ord.document, "summaryTable").rows[0]
    assert sm["t"] == "30"
    assert sm["y"] == 5

    # 2. BayesianSSMforAS: collinear covariates, missing values, duplicate lots, fractional counts
    for bad_df, extra_opts, match_str in [
        (
            pl.DataFrame({"count": [1, 2, 1], "n": [20, 20, 20], "N": [100, 100, 100], "time": [1, 2, 3], "x1": [1.0, 2.0, 3.0], "x2": [2.0, 4.0, 6.0]}),
            {"covariates": ["x1", "x2"]},
            "linearly dependent",
        ),
        (
            pl.DataFrame({"count": [1, None, 1], "n": [20, 20, 20], "N": [100, 100, 100], "time": [1, 2, 3]}),
            {},
            "missing or non-finite",
        ),
        (
            pl.DataFrame({"count": [1, 2], "n": [20, 20], "N": [100, 100], "time": [5, 5]}),
            {},
            "occur only once",
        ),
        (
            pl.DataFrame({"count": [1.5, 2.0], "n": [20, 20], "N": [100, 100], "time": [1, 2]}),
            {},
            "whole numbers",
        ),
    ]:
        ds_b = jasp.Dataset.from_polars(bad_df, tmp_path / f"bad_{abs(hash(match_str))}.arrow")
        out_b = jasp.run_analysis(
            run_bayesian_ssm,
            ds_b,
            {"defectCount": "count", "sampleSize": "n", "lotSize": "N", "lotNumber": "time", **extra_opts},
        )
        _assert_doc_clean(out_b.document)
        assert match_str in _find_node(out_b.document, "analysisError").content

    # 3. BayesianSampling: graceful errors (d > n, N < n, incompatible impartial prior, no plan)
    out_dn = jasp.run_analysis(
        run_bayesian_sampling,
        None,
        {"inferencePosterior": True, "inferenceSampleSize": 10, "inferenceObservedDefectives": 15},
    )
    _assert_doc_clean(out_dn.document)
    assert "cannot exceed" in _find_node(out_dn.document, "inferenceInputError").content

    out_nn = jasp.run_analysis(
        run_bayesian_sampling,
        None,
        {"inferencePosterior": True, "inferenceSampleSize": 50, "inferenceLotSize": 20},
    )
    _assert_doc_clean(out_nn.document)
    assert "at least as large" in _find_node(out_nn.document, "inferenceInputError").content

    out_imp = jasp.run_analysis(
        run_bayesian_sampling,
        None,
        {
            "planningPlanTable": True,
            "planningAcceptableQualityLevel": 0.5,
            "planningRejectableQualityLevel": 0.9,
            "planningPriorImpartialCustomLocation": True,
            "planningPriorImpartialLocation": 0.8,
        },
    )
    _assert_doc_clean(out_imp.document)
    assert _has_node(out_imp.document, "planningPriorError")

    out_noplan = jasp.run_analysis(
        run_bayesian_sampling,
        None,
        {"planningPlanTable": True, "planningMaximumSampleSize": 5, "planningMinimumBayesFactor": 500.0},
    )
    _assert_doc_clean(out_noplan.document)
    assert "No sampling plan found" in _find_node(out_noplan.document, "planningNoPlan").content

    # 4. AnalyzeAttributePlan: invalid single & multiple plan constraints
    out_bad_attr = jasp.run_analysis(
        run_analyze_attribute_plan,
        None,
        {
            "singlePlanLotSize": 50,
            "singlePlanSampleSize": 100,
            "multiplePlanStages": [
                {"sampleSize": 30, "acceptanceNumber": 2, "rejectionNumber": 3},
                {"sampleSize": 30, "acceptanceNumber": 4, "rejectionNumber": 5},
            ],
        },
    )
    _assert_doc_clean(out_bad_attr.document)
    assert "cannot be larger than the lot size" in _find_node(out_bad_attr.document, "singlePlanError").content
    assert "at least 2 greater" in _find_node(out_bad_attr.document, "multiplePlanError").content

    # 5. BayesianSSMforAS: empty assignment returns clean empty summary table (no crash)
    out_unready = jasp.run_analysis(run_bayesian_ssm, _empty_dataset(tmp_path), {})
    _assert_doc_clean(out_unready.document)
    assert _find_node(out_unready.document, "summaryTable").rows == []

