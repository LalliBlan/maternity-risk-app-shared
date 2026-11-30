"""Latency configuration, selected evidence, and bounded real SDK execution offline."""
import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from pydantic import ValidationError

from maternal_risk_ai import live_agents
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.demo_models.risk import ScriptedRiskModel
from maternal_risk_ai.demo_models.clinical import ScriptedClinicalModel
from maternal_risk_ai.demo_models.orchestrator import ScriptedOrchestratorModel
from maternal_risk_ai.schemas.prediction import OUTCOMES
from maternal_risk_ai.schemas.risk_evidence import RiskAgentEvidence
from maternal_risk_ai.services.agent_service import explain_risk
from maternal_risk_ai.services.orchestration_state import PinnedRepository
from test_live_execution import config, models, execute


def explain(repository, dictionary, *, compact=True, outcome='gdm', model=None, **limits):
    return asyncio.run(explain_risk(repository, dictionary, visit_id='PG00001_V05',
        prediction_run_id='RUN_PG00001_V05', selected_outcome=outcome,
        model=model or ScriptedRiskModel(), settings=Settings(_env_file=None,
            risk_agent_compact_evidence=compact, **limits)))


@pytest.mark.parametrize('outcome', OUTCOMES)
def test_two_step_compact_and_full_evidence_produce_identical_validated_results(repository, feature_dictionary, outcome):
    before = repository.get_explanation_context('PG00001_V05').model_dump_json()
    compact, full = ScriptedRiskModel(), ScriptedRiskModel()
    result = explain(repository, feature_dictionary, outcome=outcome, model=compact)
    original = explain(repository, feature_dictionary, outcome=outcome, model=full, compact=False)
    assert result.status == original.status == 'explained'
    assert result.explanation == original.explanation
    assert result.authoritative_prediction == original.authoritative_prediction
    assert compact.calls == full.calls == 2 and result.execution.tool_calls == 1
    assert result.execution.sdk_guardrail_checked and result.execution.application_validation_checked
    selected = RiskAgentEvidence.model_validate(compact.last_payload['context'])
    assert len(selected.predictions) == 1
    # Decimal | str raw values intentionally serialize as strings on the wire.
    assert selected.predictions[0].model_dump(mode='json') == result.authoritative_prediction.model_dump(mode='json')
    assert RiskAgentEvidence.from_context(repository.get_explanation_context('PG00001_V05'), outcome).predictions[0] == result.authoritative_prediction
    assert selected.completeness == repository.get_explanation_context('PG00001_V05').completeness
    assert len(json.dumps(compact.last_payload)) < len(json.dumps(full.last_payload))*0.5
    for field in ('allowed_claims', 'required_warnings', 'feature_definitions', 'optional_safe_abstention'):
        assert compact.last_payload[field] == full.last_payload[field]
    assert repository.get_explanation_context('PG00001_V05').model_dump_json() == before


def test_projection_rejects_wrong_selection_and_links(repository):
    compact = RiskAgentEvidence.from_context(repository.get_explanation_context('PG00001_V05'), 'gdm')
    for change in ({'selected_outcome':'preeclampsia'}, {'prediction_run_id':'wrong'},
            {'predictions':compact.predictions*2}, {'feature_values':()}):
        with pytest.raises(ValidationError):
            RiskAgentEvidence.model_validate(compact.model_dump() | change)


def test_compaction_preserves_incomplete_provenance_abstention(repository, feature_dictionary):
    source = repository.get_explanation_context('PG00001_V05')
    # A missing record outside the five selected drivers must still block explanation.
    source = source.model_copy(update={'completeness':source.completeness.model_copy(update={
        'status':'incomplete_provenance', 'missing_provenance_features':('unrelated_missing_feature',)})})
    result = explain(PinnedRepository(source), feature_dictionary)
    assert result.status == 'abstained'
    assert result.explanation.abstention_reason == 'incomplete_provenance'
    assert any(w.code == 'incomplete_provenance' for w in result.warnings)


@pytest.mark.parametrize('mutation', [
    lambda d,p: d['contributing_features'][0].update(shap_value='100'),
    lambda d,p: d['contributing_features'][0]['evidence'].update(prediction_id='wrong'),
    lambda d,p: d.update(predicted_probability='0.99'),
    lambda d,p: d.update(warnings=[]),
])
def test_compact_evidence_does_not_weaken_output_validation(repository, feature_dictionary, mutation):
    result = explain(repository, feature_dictionary, model=ScriptedRiskModel(mutate=mutation))
    assert result.status == 'validation_failure' and result.explanation is None


@pytest.mark.parametrize('effort', ['none','minimal','low'])
def test_pro_rejects_unsupported_reasoning_before_client(monkeypatch, effort):
    def forbidden(*args):
        pytest.fail('No client should be constructed')
    monkeypatch.setattr(live_agents, 'openai_models', forbidden)
    with pytest.raises(live_agents.LiveConfigurationError, match='supports medium'):
        execute(settings=config(openai_model='gpt-5.5-pro',live_pricing_model='gpt-5.5-pro',live_reasoning_effort=effort))


def test_controls_and_metadata_reach_all_four_models(models):
    result = execute(settings=config(live_reasoning_effort='medium',live_verbosity='low'))
    assert result.response.status == 'completed'
    events = result.response.execution.diagnostics
    api = [e for e in events if e.stage=='api' and e.status=='completed']
    assert len(api)==11
    assert all(e.reasoning_effort=='medium' and e.verbosity=='low' for e in api)
    assert all(e.input_token_reservation > 0 and e.requested_max_output_tokens > 0 for e in api)
    for component in ('orchestrator','risk','nutrition','clinical_review'):
        terminal = [e for e in events if e.component==component and e.stage=='agent' and e.status=='completed']
        assert terminal and all(e.duration_ms > 0 and e.input_tokens > 0 and e.output_tokens > 0 for e in terminal)
    risk = next(e for e in events if e.component=='risk' and e.stage=='agent' and e.status=='completed')
    assert risk.input_tokens==20 and risk.output_tokens==10  # No duplicate API/model counting.
    assert any(e.tool=='get_explanation_context' and (e.payload_utf8_bytes or 0) > 0 for e in events)


class SlowRisk(ScriptedRiskModel):
    async def get_response(self, *args, **kwargs):
        await asyncio.sleep(0.1)
        return await super().get_response(*args, **kwargs)


@pytest.mark.parametrize('limits,code', [
    ({'live_request_timeout_seconds':0.02}, 'live_request_timeout_usage_unknown'),
    ({'risk_agent_timeout_seconds':0.02}, 'execution_timeout'),
    ({'orchestrator_specialist_timeout_seconds':0.02}, 'specialist_timeout'),
    ({'orchestrator_timeout_seconds':0.02}, 'workflow_timeout'),
    ({'live_timeout_seconds':0.02}, 'live_request_timeout_usage_unknown'),
])
def test_each_timeout_layer_stops_and_propagates_without_release(models, limits, code):
    models['risk'] = SlowRisk()
    result = execute(settings=config(**limits))
    assert result.response.risk_explanation is None
    events = result.response.execution.diagnostics
    assert any(code in e.failure_codes for e in events)
    assert result.cost.accounted_cost_usd <= result.cost.max_cost_usd


def test_clinical_review_deadline_withholds_content(models):
    class SlowReview(ScriptedClinicalModel):
        async def get_response(self, *args, **kwargs):
            await asyncio.sleep(0.1)
            return await super().get_response(*args, **kwargs)
    models['clinical_review'] = SlowReview()
    result = execute(mode='risk', settings=config(clinical_review_timeout_seconds=0.02))
    assert result.response.risk_explanation is None
    assert any('clinical_review_timeout' in e.failure_codes for e in result.response.execution.diagnostics)
    assert all(not d.released for d in result.response.release_decisions)


def test_two_step_specialist_can_use_its_aligned_deadline(models):
    models['risk'] = SlowRisk()
    result = execute(mode='risk', settings=config(live_request_timeout_seconds=0.3,
        risk_agent_timeout_seconds=0.6,orchestrator_specialist_timeout_seconds=0.7))
    assert result.response.status == 'completed'
    assert models['risk'].calls==2
    assert result.response.risk_explanation.execution.application_validation_checked


def test_compact_payload_still_obeys_cost_limit_before_request(models):
    result = execute(settings=config(live_max_cost_usd='0.000001'))
    assert result.response.status=='failed'
    assert 'live_cost_limit' in result.cost.failure_codes
    assert all(m.calls==0 for m in models.values())
