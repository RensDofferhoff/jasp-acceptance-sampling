"""NEO JASP Python NG Acceptance Sampling module (`jaspAcceptanceSamplingNeo`)."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import jasp

from .attribute_plans import (
    AnalyzeAttributePlanOptions,
    CreateAttributePlanOptions,
    run_analyze_attribute_plan,
    run_create_attribute_plan,
)
from .bayesian_sampling import (
    BayesianSamplingOptions,
    run_bayesian_sampling,
)
from .bayesian_ssm import (
    BayesianSSMforASOptions,
    run_bayesian_ssm,
)
from .variable_plans import (
    AnalyzeVariablePlanOptions,
    CreateVariablePlanOptions,
    DecideVariableLotsOptions,
    run_analyze_variable_plan,
    run_create_variable_plan,
    run_decide_variable_lots,
)

_UI_DIR = Path(str(files("jasp_acceptance_sampling") / "jaspAcceptanceSamplingNeo"))

MODULE = jasp.JaspModule(
    name="jaspAcceptanceSamplingNeo",
    version="0.1.0",
    analyses={
        "CreateAttributePlan": run_create_attribute_plan,
        "AnalyzeAttributePlan": run_analyze_attribute_plan,
        "CreateVariablePlan": run_create_variable_plan,
        "AnalyzeVariablePlan": run_analyze_variable_plan,
        "DecideVariableLots": run_decide_variable_lots,
        "BayesianSampling": run_bayesian_sampling,
        "BayesianSSMforAS": run_bayesian_ssm,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "CreateAttributePlanOptions",
    "AnalyzeAttributePlanOptions",
    "CreateVariablePlanOptions",
    "AnalyzeVariablePlanOptions",
    "DecideVariableLotsOptions",
    "BayesianSamplingOptions",
    "BayesianSSMforASOptions",
    "run_create_attribute_plan",
    "run_analyze_attribute_plan",
    "run_create_variable_plan",
    "run_analyze_variable_plan",
    "run_decide_variable_lots",
    "run_bayesian_sampling",
    "run_bayesian_ssm",
]
