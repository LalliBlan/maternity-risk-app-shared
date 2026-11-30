"""Real Agents SDK loop, real tools/repository/guardrails, deterministic model."""
import asyncio
import os

import pytest

from fake_risk_model import ScriptedRiskModel
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.schemas.agent_output import RiskExplanationDraft
from maternal_risk_ai.services.agent_service import explain_risk


def run(repository, dictionary, model, visit="PG00001_V05", outcome="gdm", **kwargs):
    return asyncio.run(explain_risk(
        repository, dictionary, visit_id=visit, selected_outcome=outcome, model=model, **kwargs,
    ))


def test_sdk_tool_structured_output_and_independent_validation(repository, feature_dictionary):
    assert "OPENAI_API_KEY" not in os.environ
    model = ScriptedRiskModel()
    result = run(repository, feature_dictionary, model)
    assert result.status == "explained", result.execution.failure_codes
    assert model.calls == 2 and model.received_output_schema
    assert result.execution.tool_calls == 1
    assert result.execution.sdk_guardrail_checked
    assert result.execution.application_validation_checked
    assert result.execution.input_tokens == 20 and result.execution.output_tokens == 10
    assert result.execution.latency_ms >= 0
    assert result.authoritative_prediction == repository.get_explanation_context("PG00001_V05").predictions[0]
    assert len(result.explanation.contributing_features) == 5
    assert model.last_payload["feature_definitions"]
    assert "predicted_probability" not in RiskExplanationDraft.model_fields
    assert "risk_category" not in RiskExplanationDraft.model_fields


@pytest.mark.parametrize("attack", [
    "feature", "value", "direction", "shap", "reference", "snapshot_reference", "rank", "imputation",
    "warnings", "narrative_probability", "narrative_category", "causality", "treatment", "claim_text",
    "selected_outcome", "prediction_id", "duplicate", "synthetic_flag", "probability_field", "category_field",
])
def test_invalid_mock_outputs_are_not_released(repository, feature_dictionary, attack):
    def mutate(draft, payload):
        claim = draft["contributing_features"][0]
        if attack == "feature": claim["feature_name"] = "invented_feature"
        elif attack == "value": claim["feature_value"] = "999"
        elif attack == "direction": claim["direction"] = "neutral"
        elif attack == "shap": claim["shap_value"] = "999"
        elif attack == "reference": claim["evidence"]["prediction_id"] = "another_prediction"
        elif attack == "snapshot_reference": claim["evidence"]["feature_snapshot_id"] = "another_snapshot"
        elif attack == "rank": claim["evidence"]["rank"] = 5
        elif attack == "imputation": claim["used_mock_imputation"] = True
        elif attack == "warnings": draft["warnings"] = []
        elif attack == "narrative_probability": draft["narrative"] += " Risk is 90%."
        elif attack == "narrative_category": draft["narrative"] += " Overall risk is High."
        elif attack == "causality": draft["narrative"] += " Obesity causes this outcome."
        elif attack == "treatment": draft["narrative"] += " Start medication."
        elif attack == "claim_text":
            claim["text"] = "This feature proves the diagnosis."
            draft["narrative"] = payload["narrative_introduction"] + "\n" + "\n".join(c["text"] for c in draft["contributing_features"])
        elif attack == "selected_outcome": draft["selected_outcome"] = "preeclampsia"
        elif attack == "prediction_id": draft["prediction_id"] = "another_prediction"
        elif attack == "duplicate": draft["contributing_features"].append(claim.copy())
        elif attack == "synthetic_flag": draft["clinically_validated"] = True
        elif attack == "probability_field": draft["predicted_probability"] = "0.9"
        elif attack == "category_field": draft["risk_category"] = "High"
    result = run(repository, feature_dictionary, ScriptedRiskModel(mutate))
    assert result.status in {"validation_failure", "execution_failure"}
    assert result.explanation is None
    assert result.execution.failure_codes
    assert result.authoritative_prediction == repository.get_explanation_context("PG00001_V05").predictions[0]


def test_independent_guardrail_still_blocks_when_sdk_guardrail_disabled(monkeypatch, repository, feature_dictionary):
    import maternal_risk_ai.services.agent_service as service
    original = service.create_risk_explainability_agent
    def without_sdk_guardrail(*args):
        agent = original(*args)
        agent.output_guardrails = []
        return agent
    monkeypatch.setattr(service, "create_risk_explainability_agent", without_sdk_guardrail)
    result = run(repository, feature_dictionary, ScriptedRiskModel(lambda draft, _: draft.update(narrative="Risk is 90%.")))
    assert result.status == "validation_failure" and result.explanation is None
    assert result.execution.application_validation_checked
    assert not result.execution.sdk_guardrail_checked


@pytest.mark.parametrize("status", ["already_diagnosed", "not_applicable"])
def test_masked_outcome_safely_abstains(repository, feature_dictionary, source_tables, status):
    row = next(r for r in source_tables["predictions"] if r["prediction_status"] == status)
    result = run(repository, feature_dictionary, ScriptedRiskModel(), row["visit_id"], row["outcome_name"])
    assert result.status == "abstained"
    assert result.explanation.abstention_reason == "masked_outcome"
    assert not result.explanation.contributing_features
    assert result.authoritative_prediction.predicted_probability is None
    assert result.authoritative_prediction.risk_category is None


def test_masked_outcome_cannot_be_explained(repository, feature_dictionary, source_tables):
    row = next(r for r in source_tables["predictions"] if r["prediction_status"] == "already_diagnosed")
    model = ScriptedRiskModel(lambda draft, _: draft.update(status="explained", abstention_reason=None))
    result = run(repository, feature_dictionary, model, row["visit_id"], row["outcome_name"])
    assert result.status == "validation_failure" and result.explanation is None


def test_incomplete_provenance_abstains(repository, feature_dictionary, source_tables):
    represented = {r["feature_snapshot_id"] for r in source_tables["snapshot_observation_sources"]}
    row = next(r for r in source_tables["predictions"] if r["feature_snapshot_id"] not in represented and r["prediction_status"] == "scored")
    result = run(repository, feature_dictionary, ScriptedRiskModel(), row["visit_id"], row["outcome_name"])
    assert result.status == "abstained"
    assert result.explanation.abstention_reason == "incomplete_provenance"
    assert "incomplete_provenance" in {w.code for w in result.warnings}


def test_imputed_feature_is_explicit(repository, feature_dictionary, source_tables):
    driver = next(d for d in source_tables["shap_top5"] if d["used_mock_imputation"] == "True")
    row = next(r for r in source_tables["predictions"] if r["prediction_id"] == driver["prediction_id"])
    result = run(repository, feature_dictionary, ScriptedRiskModel(), row["visit_id"], row["outcome_name"])
    assert result.status == "explained"
    claim = next(c for c in result.explanation.contributing_features if c.feature_name == driver["feature_name"])
    assert claim.feature_value is None and claim.used_mock_imputation
    assert "has no observed value" in claim.text
    assert "imputed_features" in {w.code for w in result.warnings}


@pytest.mark.parametrize("visit,outcome", [("", "gdm"), (None, "gdm"), ("   ", "gdm"), ("PG00001_V05", "invalid")])
def test_invalid_request_does_not_call_model(repository, feature_dictionary, visit, outcome):
    model = ScriptedRiskModel()
    result = run(repository, feature_dictionary, model, visit, outcome)
    assert result.status == "validation_failure" and model.calls == 0
    assert result.execution.failure_codes == ("invalid_request",)


def test_unknown_visit_and_tool_failure_abstain(repository, feature_dictionary):
    result = run(repository, feature_dictionary, ScriptedRiskModel(), "unknown-visit")
    assert result.status == "abstained"
    assert result.explanation.abstention_reason == "evidence_unavailable"
    assert result.authoritative_prediction is None
    assert result.execution.failure_codes == ("evidence_retrieval_failed",)


def test_tool_does_not_hide_repository_validation(isolated_tables, write_tables, feature_dictionary):
    isolated_tables["predictions"][0]["predicted_probability"] = "-1"
    repository = write_tables(isolated_tables)
    result = run(repository, feature_dictionary, ScriptedRiskModel())
    assert result.status == "abstained" and result.authoritative_prediction is None
    assert "evidence_retrieval_failed" in result.execution.failure_codes


def test_tool_scope_is_request_pinned(repository, feature_dictionary):
    model = ScriptedRiskModel(tool_args={"visit_id": "PG00002_V05", "prediction_run_id": None})
    result = run(repository, feature_dictionary, model)
    assert result.status == "abstained" and result.authoritative_prediction is None
    assert result.execution.failure_codes == ("tool_scope_violation",)


def test_safe_voluntary_abstention(repository, feature_dictionary):
    def abstain(draft, payload):
        draft.clear()
        draft.update(payload["optional_safe_abstention"])
    result = run(repository, feature_dictionary, ScriptedRiskModel(abstain))
    assert result.status == "abstained"
    assert result.explanation.abstention_reason == "insufficient_evidence"


def test_explicit_turn_limit(repository, feature_dictionary):
    model = ScriptedRiskModel(repeat_tool=True)
    result = run(repository, feature_dictionary, model, settings=Settings(_env_file=None, risk_agent_max_turns=2))
    assert result.status == "execution_failure"
    assert "max_turns_exceeded" in result.execution.failure_codes
    assert model.calls == 2


def test_skipping_tool_is_rejected(repository, feature_dictionary):
    from maternal_risk_ai.guardrails.explanation_validation import abstention_draft
    from maternal_risk_ai.schemas.agent_output import ExplanationRequest
    draft = abstention_draft(ExplanationRequest(visit_id="PG00001_V05", selected_outcome="gdm"), None, "evidence_unavailable")
    result = run(repository, feature_dictionary, ScriptedRiskModel(direct_output=draft.model_dump(mode="json")))
    assert result.status == "validation_failure"
    assert "required_tool_not_called" in result.execution.failure_codes


def test_malformed_model_response_is_safe(repository, feature_dictionary):
    result = run(repository, feature_dictionary, ScriptedRiskModel(malformed=True))
    assert result.status == "validation_failure" and result.explanation is None
    assert result.execution.failure_codes == ("invalid_agent_output",)


def test_timeout_and_model_error_do_not_expose_exception_text(repository, feature_dictionary):
    class BrokenModel(ScriptedRiskModel):
        async def get_response(self, *args, **kwargs):
            raise RuntimeError("private-input-must-not-leak")
    result = run(repository, feature_dictionary, BrokenModel())
    assert result.status == "execution_failure"
    assert result.execution.model_calls == 1 and result.execution.input_tokens is None
    assert "private-input-must-not-leak" not in result.model_dump_json()


def test_execution_timeout(repository, feature_dictionary):
    class SlowModel(ScriptedRiskModel):
        async def get_response(self, *args, **kwargs):
            await asyncio.sleep(1)
    result = run(repository, feature_dictionary, SlowModel(), settings=Settings(_env_file=None, risk_agent_timeout_seconds=0.01))
    assert result.status == "execution_failure"
    assert "execution_timeout" in result.execution.failure_codes


def test_sdk_does_not_log_evidence(caplog, repository, feature_dictionary):
    run(repository, feature_dictionary, ScriptedRiskModel())
    assert "PG00001" not in caplog.text
    assert "0.1186577218" not in caplog.text


def test_model_name_cannot_implicitly_create_client(repository, feature_dictionary):
    result = run(repository, feature_dictionary, "unconfigured-remote-model")
    assert result.status == "validation_failure"
    assert result.execution.failure_codes == ("invalid_model_configuration",)
    assert result.execution.model_calls == 0


def test_saved_example_validates_against_source(repository, feature_dictionary, data_dir):
    from maternal_risk_ai.guardrails.explanation_validation import validate_explanation
    from maternal_risk_ai.schemas.agent_output import ExplanationRequest, ProviderExplanation
    example_path = data_dir.parents[3] / "docs/example_risk_explanation.json"
    result = ProviderExplanation.model_validate_json(example_path.read_text())
    context = repository.get_explanation_context(result.explanation.visit_id)
    request = ExplanationRequest(visit_id=context.visit_id, selected_outcome=result.explanation.selected_outcome)
    assert validate_explanation(result.explanation, request, context, feature_dictionary, evidence_was_retrieved=True).accepted
    assert result.authoritative_prediction == context.predictions[0]
