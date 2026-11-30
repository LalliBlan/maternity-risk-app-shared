"""Real SDK Runner/tools/guardrails with deterministic model responses only."""
import asyncio
from datetime import datetime, timezone

import pytest

from fake_nutrition_model import ScriptedNutritionModel
from nutrition_fixtures import KB_PATH, ROOT, NOW, approve_for_test, write_test_kb
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
from maternal_risk_ai.guardrails.nutrition_validation import expected_nutrition_draft
from maternal_risk_ai.schemas.nutrition import NutritionKnowledgeBase, NutritionRequest, NutritionRoutingPolicy
from maternal_risk_ai.services.nutrition_service import recommend_nutrition


@pytest.fixture
def approved_kb(tmp_path):
    sources = NutritionKnowledgeBase.model_validate_json(KB_PATH.read_text()).sources
    return write_test_kb(tmp_path / "approved-test-only.json", [approve_for_test(s) for s in sources])


def run(repository, kb, model=None, *, visit="PG00001_V05", diagnosis="gdm", **kwargs):
    return asyncio.run(recommend_nutrition(
        repository, kb, visit_id=visit, selected_diagnosis=diagnosis,
        model=model or ScriptedNutritionModel(), **kwargs,
    ))


@pytest.mark.parametrize("diagnosis", ["gdm", "preeclampsia", "emergency_cesarean", "lga_macrosomia"])
def test_approved_test_only_education_for_each_outcome(repository, approved_kb, diagnosis):
    model = ScriptedNutritionModel()
    result = run(repository, approved_kb, model, diagnosis=diagnosis)
    assert result.status == "education", result.execution.failure_codes
    assert model.calls == 2 and model.received_output_schema
    assert result.execution.tool_calls == 1
    assert result.execution.sdk_guardrail_checked and result.execution.application_validation_checked
    assert result.execution.input_tokens == 20
    assert result.output.selected_diagnosis == diagnosis
    assert result.output.clinical_context == "predicted_risk"
    assert result.output.approval_scope == "test_only"
    assert "test_only_approval_not_clinical_authorization" in result.output.missing_evidence_warnings
    source, error = approved_kb.select(diagnosis)
    assert error is None
    assert result.output.conditions_requiring_provider_review == source.review_conditions
    assert {r.recommendation_id for r in result.output.recommendations} <= set(source.approval.permitted_recommendation_ids)
    assert all(c.citation_id in {s.citation_id for s in source.citations} for c in result.output.citations)
    original = next(p for p in repository.get_explanation_context("PG00001_V05").predictions if p.outcome_name == diagnosis)
    assert result.authoritative_prediction == original


@pytest.mark.parametrize("diagnosis", ["gdm", "preeclampsia", "emergency_cesarean", "lga_macrosomia"])
def test_real_unapproved_sources_abstain_without_leaking_recommendation_text(repository, diagnosis):
    kb = NutritionRepository(KB_PATH, source_root=ROOT)
    model = ScriptedNutritionModel()
    result = run(repository, kb, model, diagnosis=diagnosis)
    assert result.status == "abstained"
    assert result.output.abstention_reason == "unapproved_reference"
    assert result.output.recommendations == result.output.citations == ()
    assert result.output.conditions_requiring_provider_review == ()
    source, _ = kb.select(diagnosis)
    assert all(r.text not in str(model.last_payload) for r in source.recommendations)


@pytest.mark.parametrize("attack", [
    "diagnosis", "clinical_context", "recommendation_text", "recommendation_id", "source_version",
    "citation_id", "citation_url", "citation_text", "restriction", "warning", "new_advice",
    "probability", "risk_category", "approval_scope", "masking", "evidence_locator", "omit_recommendation",
])
def test_unsupported_outputs_are_rejected(repository, approved_kb, attack):
    def mutate(draft, payload):
        if attack == "diagnosis": draft["selected_diagnosis"] = "preeclampsia"
        elif attack == "clinical_context": draft["clinical_context"] = "already_diagnosed"
        elif attack == "recommendation_text": draft["recommendations"][0]["text"] = "Invented advice"
        elif attack == "recommendation_id": draft["recommendations"][0]["recommendation_id"] = "unapproved-recommendation"
        elif attack == "source_version": draft["recommendations"][0]["source_version"] = "v999"
        elif attack == "citation_id": draft["recommendations"][0]["citation_ids"] = ["fictional-citation"]
        elif attack == "citation_url": draft["citations"][0]["url"] = "https://invalid.example/"
        elif attack == "citation_text": draft["citations"][0]["bibliographic_text"] = "Fabricated support"
        elif attack == "restriction": draft["conditions_requiring_provider_review"] = []
        elif attack == "warning": draft["missing_evidence_warnings"] = []
        elif attack == "new_advice": draft["narrative"] += " Start a new treatment."
        elif attack == "probability": draft["predicted_probability"] = "0.99"
        elif attack == "risk_category": draft["risk_category"] = "High"
        elif attack == "approval_scope": draft["approval_scope"] = "clinical"
        elif attack == "masking": draft["prediction_id"] = "different-prediction"
        elif attack == "evidence_locator": draft["recommendations"][0]["source_locator"] = "fabricated-location"
        else: draft["recommendations"].pop()
    result = run(repository, approved_kb, ScriptedNutritionModel(mutate))
    assert result.status == "validation_failure", result.execution.failure_codes
    assert result.output is None and result.route is None
    assert result.authoritative_prediction == repository.get_explanation_context("PG00001_V05").predictions[0]


def test_independent_application_guardrail(repository, approved_kb, monkeypatch):
    import maternal_risk_ai.services.nutrition_service as service
    factory = service.create_nutrition_agent
    def without_sdk_guardrail(*args):
        agent = factory(*args)
        agent.output_guardrails = []
        return agent
    monkeypatch.setattr(service, "create_nutrition_agent", without_sdk_guardrail)
    model = ScriptedNutritionModel(lambda draft, _: draft.update(narrative="Unsupported clinical advice"))
    result = run(repository, approved_kb, model)
    assert result.status == "validation_failure" and result.output is None
    assert result.execution.application_validation_checked and not result.execution.sdk_guardrail_checked


def test_missing_reference_abstains(repository, tmp_path):
    kb = write_test_kb(tmp_path / "empty.json", [])
    result = run(repository, kb)
    assert result.output.abstention_reason == "missing_reference" and not result.output.recommendations


def test_diagnosed_masked_outcome_uses_only_approved_diagnosed_context(repository, approved_kb, source_tables):
    row = next(r for r in source_tables["predictions"] if r["outcome_name"] == "gdm" and r["prediction_status"] == "already_diagnosed")
    result = run(repository, approved_kb, visit=row["visit_id"])
    assert result.status == "education"
    assert result.output.clinical_context == "already_diagnosed"
    assert result.authoritative_prediction.predicted_probability is None
    assert result.authoritative_prediction.risk_category is None
    assert "diagnosed_condition_has_no_active_risk_score" in result.output.missing_evidence_warnings


def test_inapplicable_outcome_is_not_rerouted(repository, approved_kb, source_tables):
    row = next(r for r in source_tables["predictions"] if r["prediction_status"] == "not_applicable")
    result = run(repository, approved_kb, visit=row["visit_id"])
    assert result.status == "abstained"
    assert result.output.abstention_reason == "inapplicable_outcome"
    assert result.output.selected_diagnosis == "gdm"
    assert not result.output.recommendations


def test_incomplete_snapshot_provenance_abstains(repository, approved_kb, source_tables):
    covered = {r["feature_snapshot_id"] for r in source_tables["snapshot_observation_sources"]}
    row = next(r for r in source_tables["predictions"] if r["feature_snapshot_id"] not in covered)
    result = run(repository, approved_kb, visit=row["visit_id"], diagnosis="emergency_cesarean")
    assert result.status == "abstained" and result.output.abstention_reason == "incomplete_provenance"


def test_tool_scope_rejects_diagnosis_change(repository, approved_kb):
    model = ScriptedNutritionModel(tool_args={"visit_id": "PG00001_V05", "selected_diagnosis": "preeclampsia", "prediction_run_id": None})
    result = run(repository, approved_kb, model)
    assert result.status == "abstained"
    assert result.output.abstention_reason == "evidence_unavailable"
    assert result.execution.failure_codes == ("tool_scope_violation",)


def test_unknown_visit_and_actual_data_validation_fail_safely(repository, approved_kb, isolated_tables, write_tables):
    result = run(repository, approved_kb, visit="unknown-visit")
    assert result.status == "abstained" and result.authoritative_prediction is None
    isolated_tables["predictions"][0]["predicted_probability"] = "-1"
    result = run(write_tables(isolated_tables), approved_kb)
    assert result.status == "abstained"
    assert result.execution.failure_codes == ("nutrition_retrieval_failed",)


@pytest.mark.parametrize("visit,diagnosis", [("", "gdm"), (None, "gdm"), ("PG00001_V05", "not-a-diagnosis")])
def test_invalid_request_no_model_call(repository, approved_kb, visit, diagnosis):
    model = ScriptedNutritionModel()
    result = run(repository, approved_kb, model, visit=visit, diagnosis=diagnosis)
    assert result.status == "validation_failure" and model.calls == 0


def test_no_tool_and_malformed_json_are_rejected(repository, approved_kb):
    draft = expected_nutrition_draft(NutritionRequest(visit_id="PG00001_V05", selected_diagnosis="gdm"), None)
    result = run(repository, approved_kb, ScriptedNutritionModel(direct_output=draft.model_dump(mode="json")))
    assert result.status == "validation_failure"
    assert "required_tool_not_called" in result.execution.failure_codes
    result = run(repository, approved_kb, ScriptedNutritionModel(malformed=True))
    assert result.status == "validation_failure" and result.output is None


def test_approval_expiry_is_rechecked_after_model_call(repository, tmp_path):
    source = approve_for_test(NutritionKnowledgeBase.model_validate_json(KB_PATH.read_text()).sources[0])
    clock_value = [NOW]
    kb = write_test_kb(tmp_path / "expiring.json", [source], clock=lambda: clock_value[0])
    def expire(draft, payload):
        clock_value[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)
    result = run(repository, kb, ScriptedNutritionModel(expire))
    assert result.status == "validation_failure" and result.output is None and result.route is None


def test_expired_abstention_cannot_release_stale_approved_route(repository, tmp_path):
    from maternal_risk_ai.services.nutrition_routing import route_nutrition
    source = approve_for_test(NutritionKnowledgeBase.model_validate_json(KB_PATH.read_text()).sources[0])
    clock_value = [NOW]
    kb = write_test_kb(tmp_path / "expires.json", [source], clock=lambda: clock_value[0])
    def expire_and_abstain(draft, payload):
        clock_value[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)
        request = NutritionRequest(visit_id="PG00001_V05", selected_diagnosis="gdm")
        route = route_nutrition(request, repository.get_explanation_context(request.visit_id), kb, NutritionRoutingPolicy())
        draft.clear()
        draft.update(expected_nutrition_draft(request, route).model_dump(mode="json"))
    result = run(repository, kb, ScriptedNutritionModel(expire_and_abstain))
    assert result.status == "abstained" and result.output.abstention_reason == "approval_expired"
    assert result.route.recommendations == ()
    assert result.route.abstention_reason == "approval_expired"


def test_saved_example_is_real_unapproved_source_abstention():
    from maternal_risk_ai.schemas.nutrition import NutritionResponse
    result = NutritionResponse.model_validate_json((ROOT / "docs/example_nutrition_response.json").read_text())
    assert result.status == "abstained"
    assert result.output.abstention_reason == "unapproved_reference"
    assert result.output.recommendations == ()
    assert result.route.approval_status == "unapproved"


def test_turn_limit_and_model_error(repository, approved_kb):
    model = ScriptedNutritionModel(repeat_tool=True)
    result = run(repository, approved_kb, model, settings=Settings(_env_file=None, nutrition_agent_max_turns=2))
    assert result.status == "execution_failure" and "max_turns_exceeded" in result.execution.failure_codes
    class BrokenModel(ScriptedNutritionModel):
        async def get_response(self, *args, **kwargs):
            raise RuntimeError("sensitive-error-text")
    result = run(repository, approved_kb, BrokenModel())
    assert result.status == "execution_failure" and "sensitive-error-text" not in result.model_dump_json()


def test_no_implicit_api_client_and_configurable_model(repository, approved_kb, monkeypatch):
    from maternal_risk_ai.agents.nutrition import create_nutrition_agent
    monkeypatch.setenv("OPENAI_MODEL", "configured-test-model")
    agent = create_nutrition_agent(Settings(_env_file=None))
    assert agent.model == "configured-test-model"
    result = run(repository, approved_kb, "configured-test-model")
    assert result.status == "validation_failure" and result.execution.model_calls == 0


def test_nutrition_module_imports_without_credentials():
    import os
    import subprocess
    import sys
    env = dict(os.environ)
    env.pop("OPENAI_API_KEY", None)
    script = '''
import socket
def deny(*args, **kwargs): raise AssertionError("Unexpected network access")
socket.socket.connect=deny
socket.getaddrinfo=deny
import maternal_risk_ai.agents.nutrition
import maternal_risk_ai.tools.nutrition_tools
import maternal_risk_ai.services.nutrition_service
'''
    result = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True)
    assert result.returncode == 0
