"""Per-agent selection and mixed-model accounting; all inference remains mocked."""
import asyncio
import json
from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from maternal_risk_ai import live_agents
from maternal_risk_ai.config.agent_models import AGENT_NAMES, agent_model_name, resolve_agent_model, resolve_agent_price
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.services.live_budget import LiveBudget
from test_live_execution import config, models, execute


OVERRIDES = {name:dict(model='gpt-5.5', reasoning_effort='low', verbosity='low')
    for name in ('risk','clinical_review')}
PRICES = {'gpt-5.5':dict(input_usd_per_million='5',output_usd_per_million='30',pricing_as_of='2026-11-23')}


def mixed_config(**changes):
    return config(**(dict(openai_model='gpt-5.5-pro',live_pricing_model='gpt-5.5-pro',
        live_input_usd_per_million='30',live_output_usd_per_million='180',
        live_reasoning_effort='medium',live_verbosity='low',live_max_cost_usd='5',
        agent_model_overrides=OVERRIDES,live_model_prices=PRICES) | changes))


def test_environment_mapping_and_explicit_snapshot_replacement(monkeypatch, tmp_path):
    env = tmp_path/'.env'
    env.write_text('AGENT_MODEL_OVERRIDES='+json.dumps(OVERRIDES)+'\nLIVE_MODEL_PRICES='+json.dumps(PRICES)+'\n')
    settings = Settings(_env_file=env,openai_model='gpt-5.5-pro',live_reasoning_effort='medium')
    assert resolve_agent_model(settings,'risk').model=='gpt-5.5'
    assert resolve_agent_model(settings,'nutrition').model=='gpt-5.5-pro'
    assert resolve_agent_price(settings,'risk').pricing_as_of==date(2026,11,23)
    monkeypatch.setenv('AGENT_MODEL_OVERRIDES',json.dumps(OVERRIDES))
    monkeypatch.setenv('LIVE_MODEL_PRICES',json.dumps(PRICES))
    isolated = Settings(_env_file=env,agent_model_overrides={},live_model_prices={})
    assert isolated.agent_model_overrides == isolated.live_model_prices == {}
    assert Settings.model_validate(isolated.model_dump()).agent_model_overrides == {}


@pytest.mark.parametrize('agent', AGENT_NAMES)
def test_each_agent_can_be_changed_independently(agent):
    settings = config(agent_model_overrides={agent:{'model':'gpt-5.5','reasoning_effort':'low'}},live_model_prices=PRICES)
    for name in AGENT_NAMES:
        assert agent_model_name(settings,name)==('gpt-5.5' if name==agent else 'configured-test-model')


@pytest.mark.parametrize('change', [
    {'agent_model_overrides':{'typo':{'model':'gpt-5.5'}}},
    {'agent_model_overrides':{'risk':{'modle':'gpt-5.5'}}},
    {'live_model_prices':{'gpt-5.5':{'input_usd_per_million':'0','output_usd_per_million':'30','pricing_as_of':'2026-11-23'}}},
])
def test_bad_override_or_price_is_not_silently_ignored(change):
    with pytest.raises(ValidationError):
        mixed_config(**change)


def test_missing_override_price_blocks_before_client(monkeypatch):
    def forbidden(*args): pytest.fail('A client must not be created')
    monkeypatch.setattr(live_agents,'openai_models',forbidden)
    with pytest.raises(live_agents.LiveConfigurationError,match='LIVE_MODEL_PRICES'):
        execute(settings=mixed_config(live_model_prices={}))


def test_low_reasoning_cannot_accidentally_apply_to_pro():
    with pytest.raises(ValueError,match='supports medium'):
        resolve_agent_model(mixed_config(agent_model_overrides={'risk':{'model':'gpt-5.5-pro','reasoning_effort':'low'}}),'risk')
    profile = resolve_agent_model(mixed_config(agent_model_overrides={'risk':{'model':'gpt-5.5-pro','reasoning_effort':'medium'}}),'risk')
    assert profile.model=='gpt-5.5-pro'


def test_risk_only_prices_both_agents_correctly_and_retains_review(models):
    result = execute(mode='risk',settings=mixed_config())
    assert result.response.status=='completed'
    assert models['orchestrator'].calls==models['nutrition'].calls==0
    assert models['risk'].calls==models['clinical_review'].calls==2
    assert result.cost.configured_model=='gpt-5.5'
    assert result.cost.observed_estimated_cost_usd==Decimal('0.0008')
    assert {p.agent for p in result.cost.agent_pricing}=={'risk','clinical_review'}
    assert all(e.model_version=='gpt-5.5' for e in result.events if e.phase in ('api','model'))
    assert result.response.clinical_reviews[0].review.model_version=='gpt-5.5'
    assert all(d.released for d in result.response.release_decisions)
    assert result.cost.max_cost_usd==Decimal('5')


def test_combined_mixed_costs_and_telemetry_use_actual_agent_model(models):
    result = execute(settings=mixed_config())
    assert result.response.status=='completed'
    assert result.cost.configured_model=='mixed'
    assert result.cost.input_usd_per_million is None and result.cost.output_usd_per_million is None
    # Five Pro calls (3 coordinator + 2 nutrition), six GPT-5.5 calls (2 risk + 4 review).
    assert result.cost.observed_estimated_cost_usd==Decimal('0.0072')
    for event in result.events:
        expected = 'gpt-5.5' if event.agent in ('risk','clinical_review') else 'gpt-5.5-pro'
        assert event.model_version==expected
    for event in result.response.execution.diagnostics:
        if event.stage=='api':
            assert event.reasoning_effort==('low' if event.component in ('risk','clinical_review') else 'medium')
    assert all(p.model == agent_model_name(mixed_config(),p.agent) for p in result.cost.agent_pricing)


def test_unknown_usage_reserves_the_failed_agents_price(models):
    from maternal_risk_ai.demo_models.risk import ScriptedRiskModel
    class Failed(ScriptedRiskModel):
        async def get_response(self,*args,**kwargs):
            raise RuntimeError('injected offline failure')
    models['risk']=Failed()
    result=execute(mode='risk',settings=mixed_config())
    event=next(e for e in result.response.execution.diagnostics if e.stage=='api' and e.status=='failed')
    expected=resolve_agent_price(mixed_config(),'risk').estimate(event.input_token_reservation,event.requested_max_output_tokens)
    assert result.cost.unknown_usage_reserved_usd==expected
    assert result.cost.observed_estimated_cost_usd==0
    assert result.response.risk_explanation is None


def test_each_model_price_is_used_for_pre_request_cost_limit(models):
    result=execute(mode='risk',settings=mixed_config(live_max_cost_usd='0.1'))
    assert result.cost.model_calls==0
    assert 'live_cost_limit' in result.cost.failure_codes
    assert all(model.calls==0 for model in models.values())


def test_risk_preflight_reservation_and_four_call_envelope():
    settings=mixed_config()
    prepared=live_agents.prepare_case('risk','PG00001_V05','gdm',None,settings,live_agents.DATA)
    preview=live_agents.risk_cost_preview(prepared,settings)
    assert Decimal(preview['first_request_reservation_usd'])==Decimal('0.176485')
    assert Decimal(preview['normal_four_call_reservation_envelope_usd'])==Decimal('2.20576')
    assert Decimal(preview['run_estimated_cost_cap_usd'])==5
