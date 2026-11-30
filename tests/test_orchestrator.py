"""Offline end-to-end SDK routing, grounding, failure containment, and limits."""
import asyncio
import json
from decimal import Decimal

import pytest
from pydantic import ValidationError

from fake_clinical_model import ScriptedClinicalModel
from fake_nutrition_model import ScriptedNutritionModel
from fake_orchestrator_model import ScriptedOrchestratorModel
from fake_risk_model import ScriptedRiskModel
from nutrition_fixtures import KB_PATH, ROOT, approve_for_test, write_test_kb
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.data_access.nutrition_repository import NutritionKnowledgeError, NutritionRepository
from maternal_risk_ai.schemas.orchestration import OrchestratorRequest
from maternal_risk_ai.services.orchestrator_service import orchestrate


@pytest.fixture
def knowledge():
    return NutritionRepository(KB_PATH, source_root=ROOT)


def request(workflow="combined", **changes):
    return OrchestratorRequest(**(dict(visit_id="PG00001_V05", request_type=workflow,
        selected_outcome="gdm", is_synthetic=True) | changes))


def execute(repository, dictionary, knowledge, *, workflow="combined", req=None, manager=None, risk=None, nutrition=None, **kwargs):
    return asyncio.run(orchestrate(repository, dictionary, knowledge, request=req or request(workflow),
        orchestrator_model=manager or ScriptedOrchestratorModel(), risk_model=risk or ScriptedRiskModel(),
        nutrition_model=nutrition or ScriptedNutritionModel(), clinical_review_model=ScriptedClinicalModel(), **kwargs))


@pytest.mark.parametrize("workflow,status,counts", [
    ("risk_explanation", "completed", (2, 2, 0)), ("nutrition", "abstained", (2, 0, 2)),
    ("combined", "partially_completed", (3, 2, 2)),
])
def test_workflows(repository, feature_dictionary, knowledge, workflow, status, counts):
    manager, risk, nutrition = ScriptedOrchestratorModel(), ScriptedRiskModel(), ScriptedNutritionModel()
    result = execute(repository, feature_dictionary, knowledge, workflow=workflow, manager=manager, risk=risk, nutrition=nutrition)
    assert result.status == status, result.execution.failure_codes
    assert (manager.calls, risk.calls, nutrition.calls) == counts
    assert result.execution.sdk_guardrail_checked and result.execution.application_validation_checked
    assert result.execution.model_calls == sum(counts) + (2 if risk.calls else 0)
    assert result.execution.input_tokens == 10 * (sum(counts) + (2 if risk.calls else 0))
    assert result.execution.output_tokens == 5 * (sum(counts) + (2 if risk.calls else 0))
    assert result.execution.total_tool_calls == (5 if workflow == "combined" else 3 if workflow == "risk_explanation" else 2)
    source = repository.get_explanation_context("PG00001_V05")
    assert result.authoritative_prediction == next(p for p in source.predictions if p.outcome_name == "gdm")
    assert result.prediction_run_id == source.prediction_run_id
    if risk.calls:
        assert result.risk_explanation.authoritative_prediction == result.authoritative_prediction
        assert result.shap_evidence == tuple(c.evidence for c in result.risk_explanation.explanation.contributing_features)
    if nutrition.calls:
        assert result.nutrition.output.abstention_reason == "unapproved_reference"
        assert result.nutrition.output.recommendations == ()
        assert "nutrition:unapproved_reference" in result.abstention_reasons
    # Only pseudorandom workflow ID, fixed labels/codes, timing and usage are exportable.
    events = json.dumps([e.model_dump() for e in result.execution.events])
    assert "PG00001" not in events and "predicted_probability" not in events and "narrative" not in events
    assert "PG00001" not in str(manager.inputs)


@pytest.mark.parametrize("diagnosis", ["gdm", "preeclampsia", "emergency_cesarean", "lga_macrosomia"])
def test_test_only_approved_nutrition(repository, feature_dictionary, knowledge, tmp_path, diagnosis):
    source, _ = knowledge.select(diagnosis)
    approved = write_test_kb(tmp_path / "kb.json", [approve_for_test(source)])
    result = execute(repository, feature_dictionary, approved, req=request("nutrition", selected_outcome=diagnosis))
    assert result.status == "completed", result.execution.failure_codes
    assert result.nutrition.output.approval_scope == "test_only"
    assert result.nutrition.output.recommendations and result.nutrition_evidence[0].citation_ids
    assert result.nutrition.output.conditions_requiring_provider_review


@pytest.mark.parametrize("manager,code", [
    (lambda: ScriptedOrchestratorModel(tool_override="web_search"), "unauthorized_tool_call"),
    (lambda: ScriptedOrchestratorModel(tool_override="run_nutrition_education"), "unauthorized_tool_call"),
    (lambda: ScriptedOrchestratorModel(arguments={"visit_id": "different"}), "invalid_delegation_arguments"),
    (lambda: ScriptedOrchestratorModel(parallel=True), "parallel_tool_calls_rejected"),
    (lambda: ScriptedOrchestratorModel(skip=True), "invalid_delegation_receipt"),
])
def test_coordinator_cannot_expand_authority(repository, feature_dictionary, knowledge, manager, code):
    risk, nutrition = ScriptedRiskModel(), ScriptedNutritionModel()
    result = execute(repository, feature_dictionary, knowledge, workflow="risk_explanation", manager=manager(), risk=risk, nutrition=nutrition)
    assert result.status == "failed" and result.risk_explanation is None and result.nutrition is None
    assert code in result.execution.failure_codes
    assert risk.calls == nutrition.calls == 0


@pytest.mark.parametrize("changes", [
    {"visit_id": ""}, {"visit_id": "   "}, {"selected_outcome": "unknown"}, {"is_synthetic": False},
    {"request_type": "free_text"}, {"prediction_run_id": ""}, {"selected_diagnosis": "gdm"},
])
def test_invalid_request(changes):
    with pytest.raises(ValidationError):
        request(**changes)


@pytest.mark.parametrize("changes", [{"visit_id": "UNKNOWN"}, {"prediction_run_id": "UNKNOWN"}])
def test_missing_evidence_no_model_call(repository, feature_dictionary, knowledge, changes):
    manager = ScriptedOrchestratorModel()
    result = execute(repository, feature_dictionary, knowledge, req=request(**changes), manager=manager)
    assert result.status == "failed" and result.authoritative_prediction is None
    assert manager.calls == 0 and "source_context_unavailable" in result.execution.failure_codes


@pytest.mark.parametrize("field,value", [("visit_id", "other"), ("prediction_run_id", "other"), ("selected_outcome", "preeclampsia")])
def test_child_request_mismatch(repository, feature_dictionary, knowledge, field, value):
    result = execute(repository, feature_dictionary, knowledge, risk=ScriptedRiskModel(mutate=lambda draft, _: draft.update({field: value})))
    assert result.status == "failed" and result.risk_explanation is None
    assert result.nutrition.status == "abstained"
    assert result.agent_statuses[0].status == "failed"


@pytest.mark.parametrize("field,value", [("shap_value", "999"), ("feature_value", "invented"), ("evidence", {"prediction_id": "fake", "feature_snapshot_id": "fake", "feature_name": "fake", "rank": 1})])
def test_shap_tampering(repository, feature_dictionary, knowledge, field, value):
    model = ScriptedRiskModel(mutate=lambda draft, _: draft["contributing_features"][0].update({field: value}))
    result = execute(repository, feature_dictionary, knowledge, workflow="risk_explanation", risk=model)
    assert result.status == "failed" and result.risk_explanation is None and not result.shap_evidence


@pytest.mark.parametrize("field,value", [("narrative", "invented clinical advice"), ("selected_diagnosis", "preeclampsia"), ("status", "education")])
def test_invalid_nutrition_preserves_risk(repository, feature_dictionary, knowledge, field, value):
    result = execute(repository, feature_dictionary, knowledge,
        nutrition=ScriptedNutritionModel(mutate=lambda draft, _: draft.update({field: value})))
    assert result.status == "partially_completed" and result.risk_explanation.status == "explained"
    assert result.nutrition is None and result.agent_statuses[1].status == "failed"


@pytest.mark.parametrize("field,value", [("predicted_probability", Decimal("0.999")), ("risk_category", "High"), ("model_version", "changed")])
def test_service_prediction_tamper_independent_of_child_guard(repository, feature_dictionary, knowledge, monkeypatch, field, value):
    from maternal_risk_ai.tools import orchestration_tools
    original = orchestration_tools.explain_risk

    async def altered(*args, **kwargs):
        result = await original(*args, **kwargs)
        return result.model_copy(update={"authoritative_prediction": result.authoritative_prediction.model_copy(update={field: value})})

    monkeypatch.setattr(orchestration_tools, "explain_risk", altered)
    result = execute(repository, feature_dictionary, knowledge, workflow="risk_explanation")
    assert result.status == "failed" and result.risk_explanation is None
    assert result.authoritative_prediction.predicted_probability == Decimal("0.1186577218")


def test_tool_failure_and_service_exception(repository, feature_dictionary, knowledge, monkeypatch):
    from maternal_risk_ai.tools import orchestration_tools

    async def broken(*args, **kwargs):
        raise RuntimeError("SECRET_patient_data")

    monkeypatch.setattr(orchestration_tools, "recommend_nutrition", broken)
    result = execute(repository, feature_dictionary, knowledge)
    assert result.status == "partially_completed" and result.nutrition is None
    assert "SECRET" not in result.model_dump_json()


def test_child_retrieval_failure(repository, feature_dictionary, knowledge, monkeypatch):
    def broken(*args, **kwargs):
        raise NutritionKnowledgeError("private error")
    monkeypatch.setattr(knowledge, "select", broken)
    result = execute(repository, feature_dictionary, knowledge)
    assert result.status == "partially_completed"
    assert result.nutrition.status == "abstained" and result.nutrition.output.abstention_reason == "evidence_unavailable"


@pytest.mark.parametrize("settings,code", [
    ({"orchestrator_max_turns": 1}, "orchestrator_turn_limit_exceeded"),
    ({"orchestrator_max_tool_calls": 1}, "delegation_limit_exceeded"),
    ({"orchestrator_max_total_tool_calls": 2}, "total_tool_limit_exceeded"),
    ({"orchestrator_max_total_tokens": 45}, "token_budget_exceeded"),
])
def test_limits_preserve_completed_component(repository, feature_dictionary, knowledge, settings, code):
    result = execute(repository, feature_dictionary, knowledge, settings=Settings(_env_file=None, **settings))
    # Exhausted shared budgets cannot release an explanation before mandatory review.
    review_blocked = code in ('total_tool_limit_exceeded', 'token_budget_exceeded')
    assert result.status == ('failed' if review_blocked else 'partially_completed')
    assert (result.risk_explanation is None) == review_blocked
    assert result.nutrition is None and code in result.execution.failure_codes


def test_repeat_delegation_is_cached_and_bounded(repository, feature_dictionary, knowledge):
    risk = ScriptedRiskModel()
    result = execute(repository, feature_dictionary, knowledge, manager=ScriptedOrchestratorModel(repeat=True), risk=risk)
    assert result.status == "partially_completed" and risk.calls == 2
    assert "delegation_limit_exceeded" in result.execution.failure_codes


class SlowNutrition(ScriptedNutritionModel):
    async def get_response(self, *args, **kwargs):
        await asyncio.sleep(1)
        return await super().get_response(*args, **kwargs)


@pytest.mark.parametrize("limits,code", [
    ({"orchestrator_specialist_timeout_seconds": 0.03}, "specialist_timeout"),
    ({"orchestrator_timeout_seconds": 0.15}, "workflow_timeout"),
])
def test_timeouts_preserve_partial_result(repository, feature_dictionary, knowledge, limits, code):
    result = execute(repository, feature_dictionary, knowledge, nutrition=SlowNutrition(), settings=Settings(_env_file=None, **limits))
    review_blocked = code == 'workflow_timeout'
    assert result.status == ('failed' if review_blocked else 'partially_completed')
    assert (result.risk_explanation is None) == review_blocked
    assert result.nutrition is None and code in result.execution.failure_codes


def test_no_key_or_implicit_model(repository, feature_dictionary, knowledge):
    result = asyncio.run(orchestrate(repository, feature_dictionary, knowledge, request=request(), orchestrator_model=None))
    assert result.status == "failed" and result.execution.model_calls == 0
    assert "invalid_model_configuration" in result.execution.failure_codes


def test_concurrent_state_isolation(repository, feature_dictionary, knowledge):
    async def run():
        return await asyncio.gather(*(orchestrate(repository, feature_dictionary, knowledge,
            request=request("risk_explanation", selected_outcome=outcome),
            orchestrator_model=ScriptedOrchestratorModel(), risk_model=ScriptedRiskModel(), clinical_review_model=ScriptedClinicalModel()) for outcome in ("gdm", "preeclampsia")))
    first, second = asyncio.run(run())
    assert first.status == second.status == "completed"
    assert first.execution.workflow_id != second.execution.workflow_id
    assert first.authoritative_prediction.outcome_name == "gdm"
    assert second.authoritative_prediction.outcome_name == "preeclampsia"
    assert first.execution.model_calls == second.execution.model_calls == 6


@pytest.mark.parametrize("mask", ["already_diagnosed", "not_applicable"])
def test_masked_outcomes(repository, source_tables, feature_dictionary, knowledge, mask):
    row = next(p for p in source_tables["predictions"] if p["prediction_status"] == mask)
    result = execute(repository, feature_dictionary, knowledge, req=request(visit_id=row["visit_id"], selected_outcome=row["outcome_name"]))
    assert result.status == "abstained", result.execution.failure_codes
    assert result.authoritative_prediction.predicted_probability is None
    assert result.risk_explanation.explanation.abstention_reason == "masked_outcome"
    assert not result.risk_explanation.explanation.contributing_features
    assert result.nutrition.output.clinical_context == mask


def test_incomplete_provenance(repository, feature_dictionary, knowledge, isolated_tables, write_tables):
    rows = isolated_tables["snapshot_observation_sources"]
    isolated_tables["snapshot_observation_sources"] = [r for r in rows if r["feature_snapshot_id"] != "SNAP_PG00001_V05"]
    local = write_tables(isolated_tables, provenance_policy="flag")
    result = execute(local, feature_dictionary, knowledge)
    assert result.status == "abstained"
    assert result.risk_explanation.explanation.abstention_reason == "incomplete_provenance"
    assert result.nutrition.output.abstention_reason == "incomplete_provenance"


def test_final_approval_expiry_withholds_previously_valid_text(repository, feature_dictionary, knowledge, tmp_path):
    from datetime import datetime, timezone
    from nutrition_fixtures import NOW
    current = [NOW]
    source, _ = knowledge.select("gdm")
    approved = write_test_kb(tmp_path / "kb.json", [approve_for_test(source)], clock=lambda: current[0])

    def expire_before_assembly(receipt):
        current[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)

    result = execute(repository, feature_dictionary, approved,
        manager=ScriptedOrchestratorModel(receipt_mutation=expire_before_assembly))
    assert result.status == "partially_completed" and result.nutrition is None
    assert result.agent_statuses[1].failure_codes == ("final_validation_failed",)
    assert not result.nutrition_evidence
    for item in source.recommendations:
        assert item.text not in result.model_dump_json()


def test_application_guard_without_sdk_guard(repository, feature_dictionary, knowledge, monkeypatch):
    from maternal_risk_ai.services import orchestrator_service
    factory = orchestrator_service.create_orchestrator_agent

    def without_guard(*args, **kwargs):
        agent = factory(*args, **kwargs)
        agent.output_guardrails = []
        return agent

    monkeypatch.setattr(orchestrator_service, "create_orchestrator_agent", without_guard)
    result = execute(repository, feature_dictionary, knowledge, manager=ScriptedOrchestratorModel(skip=True))
    assert result.status == "failed" and "invalid_delegation_receipt" in result.execution.failure_codes
    assert not result.execution.sdk_guardrail_checked
    assert result.execution.application_validation_checked


@pytest.mark.parametrize("tamper", ["visit", "shap", "status", "message", "warning", "invalid_schema", "wrong_type", "failure_codes"])
def test_independent_validation_of_child_service_result(repository, feature_dictionary, knowledge, monkeypatch, tamper):
    from maternal_risk_ai.tools import orchestration_tools
    original = orchestration_tools.explain_risk

    async def altered(*args, **kwargs):
        result = await original(*args, **kwargs)
        if tamper == "visit":
            return result.model_copy(update={"explanation": result.explanation.model_copy(update={"visit_id": "other"})})
        if tamper == "shap":
            claims = result.explanation.contributing_features
            claim = claims[0].model_copy(update={"evidence": claims[0].evidence.model_copy(update={"rank": 5})})
            return result.model_copy(update={"explanation": result.explanation.model_copy(update={"contributing_features": (claim, *claims[1:])})})
        if tamper == "status":
            return result.model_copy(update={"status": "abstained"})
        if tamper == "message":
            return result.model_copy(update={"message": "invented treatment"})
        if tamper == "warning":
            return result.model_copy(update={"warnings": ()})
        if tamper == "invalid_schema":
            return result.model_copy(update={"is_synthetic": False})
        if tamper == "failure_codes":
            return result.model_copy(update={"execution": result.execution.model_copy(update={"failure_codes": ("execution_timeout",)})})
        return {"unvalidated": "invented"}

    monkeypatch.setattr(orchestration_tools, "explain_risk", altered)
    result = execute(repository, feature_dictionary, knowledge, workflow="risk_explanation")
    assert result.status == "failed" and result.risk_explanation is None
    assert result.agent_statuses[0].failure_codes == ("specialist_validation_failed",)


@pytest.mark.parametrize("tamper", ["citation", "version", "review_conditions", "recommendation"])
def test_independent_nutrition_guard(repository, feature_dictionary, knowledge, tmp_path, monkeypatch, tamper):
    from maternal_risk_ai.tools import orchestration_tools
    original = orchestration_tools.recommend_nutrition
    source, _ = knowledge.select("gdm")
    approved = write_test_kb(tmp_path / "kb.json", [approve_for_test(source)])

    async def altered(*args, **kwargs):
        result = await original(*args, **kwargs)
        draft = result.output
        if tamper == "citation":
            draft = draft.model_copy(update={"citations": (draft.citations[0].model_copy(update={"citation_id": "fake"}),)})
        elif tamper == "version":
            draft = draft.model_copy(update={"source_version": "invented"})
        elif tamper == "review_conditions":
            draft = draft.model_copy(update={"conditions_requiring_provider_review": ()})
        else:
            draft = draft.model_copy(update={"recommendations": (draft.recommendations[0].model_copy(update={"text": "invented treatment"}),)})
        return result.model_copy(update={"output": draft})

    monkeypatch.setattr(orchestration_tools, "recommend_nutrition", altered)
    result = execute(repository, feature_dictionary, approved)
    assert result.status == "partially_completed" and result.nutrition is None


def test_coordinator_cannot_write_prediction_fields(repository, feature_dictionary, knowledge):
    model = ScriptedOrchestratorModel(receipt_mutation=lambda draft: draft.update({"predicted_probability": "0.99"}))
    result = execute(repository, feature_dictionary, knowledge, manager=model)
    assert result.status == "partially_completed" and result.authoritative_prediction.predicted_probability == Decimal("0.1186577218")
    assert "invalid_orchestrator_output" in result.execution.failure_codes


def test_low_token_budget_stops_before_delegation(repository, feature_dictionary, knowledge):
    risk = ScriptedRiskModel()
    result = execute(repository, feature_dictionary, knowledge, risk=risk,
        settings=Settings(_env_file=None, orchestrator_max_total_tokens=1))
    assert result.status == "failed" and risk.calls == 0
    assert result.execution.delegation_calls == 0
    assert "token_budget_exceeded" in result.execution.failure_codes


def test_source_is_retrieved_once_for_combined_workflow(repository, feature_dictionary, knowledge):
    calls = []

    class CountingRepository:
        def get_explanation_context(self, visit_id, prediction_run_id=None):
            calls.append((visit_id, prediction_run_id))
            return repository.get_explanation_context(visit_id, prediction_run_id)

    result = execute(CountingRepository(), feature_dictionary, knowledge)
    assert result.status == "partially_completed" and calls == [("PG00001_V05", None)]
    assert result.risk_explanation.explanation.prediction_run_id == result.nutrition.output.prediction_run_id


def test_explicit_run_and_ambiguity(feature_dictionary, knowledge, isolated_tables, write_tables):
    predictions = [r for r in isolated_tables["predictions"] if r["visit_id"] == "PG00001_V05"]
    isolated_tables["predictions"].extend(dict(r, prediction_id=r["prediction_id"] + "_rerun", prediction_run_id="isolated-rerun") for r in predictions)
    prediction_ids = {r["prediction_id"] for r in predictions}
    isolated_tables["shap_top5"].extend(dict(r, prediction_id=r["prediction_id"] + "_rerun")
        for r in list(isolated_tables["shap_top5"]) if r["prediction_id"] in prediction_ids)
    repository = write_tables(isolated_tables, provenance_policy="flag")
    missing_run = execute(repository, feature_dictionary, knowledge)
    assert missing_run.status == "failed" and missing_run.execution.model_calls == 0
    explicit = execute(repository, feature_dictionary, knowledge, req=request(prediction_run_id="isolated-rerun"))
    assert explicit.status == "partially_completed"
    assert explicit.authoritative_prediction.prediction_run_id == "isolated-rerun"


def test_model_exception_is_sanitized(repository, feature_dictionary, knowledge):
    class BrokenModel(ScriptedOrchestratorModel):
        async def get_response(self, *args, **kwargs):
            raise RuntimeError("SECRET_provider_message")
    result = execute(repository, feature_dictionary, knowledge, manager=BrokenModel())
    assert result.status == "failed" and "SECRET" not in result.model_dump_json()
    assert result.execution.events[0].failure_codes == ("model_execution_failed",)
