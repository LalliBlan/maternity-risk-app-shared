"""Live entry points tested with scripted models and an in-memory HTTP transport only."""
import asyncio
from contextlib import asynccontextmanager
from datetime import date
from decimal import Decimal
import json
from types import SimpleNamespace

import httpx2 as httpx
import pytest
from agents import OpenAIResponsesModel
from openai import AsyncOpenAI
from agents.usage import Usage
from fake_risk_model import ScriptedRiskModel
from fake_nutrition_model import ScriptedNutritionModel
from fake_orchestrator_model import ScriptedOrchestratorModel
from fake_clinical_model import ScriptedClinicalModel
from maternal_risk_ai import live_agents
from maternal_risk_ai.config.settings import Settings


def config(**changes):
    return Settings(_env_file=None,**(dict(app_env='local',openai_api_key='unit-test-not-a-real-key',
        openai_model='configured-test-model',live_api_enabled=True,live_pricing_model='configured-test-model',
        live_pricing_as_of=date(2026,11,21),live_input_usd_per_million=Decimal('0.75'),
        live_output_usd_per_million=Decimal('4.50'),nutrition_source_policy='demo') | changes))

@pytest.fixture
def models(monkeypatch):
    values={'orchestrator':ScriptedOrchestratorModel(),'risk':ScriptedRiskModel(),
        'nutrition':ScriptedNutritionModel(),'clinical_review':ScriptedClinicalModel()}
    @asynccontextmanager
    async def fake_factory(settings):
        yield values
    monkeypatch.setattr(live_agents,'openai_models',fake_factory)
    return values


def execute(**kwargs):
    return asyncio.run(live_agents.run_live(enabled=True,settings=kwargs.pop('settings',config()),**kwargs))

@pytest.mark.parametrize('mode,count',[('risk',4),('nutrition',4),('review',8),('orchestrator',11)])
def test_each_mode_uses_real_services_and_guards(models,mode,count):
    result=execute(mode=mode)
    assert result.response.status=='completed', result.response.execution.failure_codes
    assert result.cost.model_calls==count and sum(m.calls for m in models.values())==count
    assert all(r.review.status=='passed' for r in result.response.clinical_reviews)
    assert all(d.released for d in result.response.release_decisions)
    assert result.cost.observed_estimated_cost_usd==Decimal(count)*Decimal('0.000030')
    assert result.cost.accounted_cost_usd<=result.cost.max_cost_usd
    assert result.case_reference.visit_id=='PG00001_V05'
    events='\n'.join(e.model_dump_json() for e in result.events)
    assert 'PG00001' not in events and 'unit-test-not-a-real-key' not in events
    assert all(e.workflow_id==result.workflow_id for e in result.events)
    assert all(e.model_version=='configured-test-model' for e in result.events)
    if mode=='nutrition':
        assert result.response.nutrition.output.source_policy=='demo'
        assert result.response.nutrition.route.approval_status=='unapproved'

@pytest.mark.parametrize('changes,message',[
    ({'live_api_enabled':False},'LIVE_API_ENABLED'),({'openai_api_key':None},'OPENAI_API_KEY'),
    ({'openai_model':None},'OPENAI_MODEL'),({'live_pricing_model':'wrong'},'LIVE_PRICING_MODEL'),
    ({'live_input_usd_per_million':None},'LIVE_INPUT'),({'live_output_usd_per_million':None},'LIVE_INPUT'),
    ({'live_pricing_as_of':None},'LIVE_PRICING'),
    ({'app_env':'production','nutrition_source_policy':'strict'},'restricted'),
])
def test_preflight_rejects_before_client(monkeypatch,changes,message):
    def forbidden(*args): raise AssertionError('Client must not be constructed')
    monkeypatch.setattr(live_agents,'openai_models',forbidden)
    with pytest.raises(ValueError,match=message): execute(settings=config(**changes))


def test_no_opt_in_even_with_every_setting(models):
    with pytest.raises(ValueError,match='explicit enablement'):
        asyncio.run(live_agents.run_live(settings=config()))
    assert all(m.calls==0 for m in models.values())

@pytest.mark.parametrize('kwargs,message',[
    ({'visit_id':'PG00002_V05'},'LIVE_ALLOWED_VISIT_IDS'),
    ({'data_dir':'/tmp'},'bundled synthetic'),({'mode':'bad'},'Unsupported'),
    ({'prediction_run_id':'wrong'},'preflight failed'),
])
def test_invalid_case_is_rejected_before_client(models,kwargs,message):
    with pytest.raises(ValueError,match=message): execute(**kwargs)
    assert all(m.calls==0 for m in models.values())


def test_nutrition_requires_demo(models):
    with pytest.raises(ValueError,match='demo'):
        execute(mode='nutrition',settings=config(nutrition_source_policy='strict'))
    assert all(m.calls==0 for m in models.values())


def test_strict_combined_remains_partial(models):
    result=execute(settings=config(nutrition_source_policy='strict'))
    assert result.response.status=='partially_completed'
    assert result.response.nutrition.output.abstention_reason=='unapproved_reference'

@pytest.mark.parametrize('limits,code',[
    ({'live_max_cost_usd':Decimal('0.000001')},'live_cost_limit'),
    ({'live_max_input_tokens_per_call':1024},'live_input_reservation_limit'),
])
def test_reservation_blocks_before_first_model(models,limits,code):
    result=execute(settings=config(**limits))
    assert result.response.status=='failed'
    assert code in result.cost.failure_codes
    assert result.cost.model_calls==0 and all(m.calls==0 for m in models.values())

@pytest.mark.parametrize('limits,code',[
    ({'live_max_model_calls':1},'live_model_call_limit'),
    ({'orchestrator_max_total_tokens':1},'token_budget_exceeded'),
    ({'orchestrator_max_total_tool_calls':1},'total_tool_limit_exceeded'),
])
def test_limits_withhold_unreviewed_content(models,limits,code):
    result=execute(mode='risk',settings=config(**limits))
    assert result.response.risk_explanation is None
    assert any(code in c for c in result.response.execution.failure_codes+result.cost.failure_codes) or result.response.status=='failed'

class FailedModel(ScriptedRiskModel):
    async def get_response(self,*args,**kwargs):
        self.calls+=1
        raise RuntimeError('SECRET_API_KEY_AND_RECORD')
class SlowModel(ScriptedRiskModel):
    async def get_response(self,*args,**kwargs):
        self.calls+=1
        await asyncio.sleep(1)

@pytest.mark.parametrize('model,code',[(FailedModel,'live_request_failed_usage_unknown'),(SlowModel,'live_request_timeout_usage_unknown')])
def test_failed_request_stops_all_calls_and_keeps_reservation(models,model,code):
    models['risk']=model()
    result=execute(mode='review',settings=config(live_request_timeout_seconds=0.02))
    assert models['risk'].calls==1 and models['nutrition'].calls==models['clinical_review'].calls==0
    assert code in result.cost.failure_codes and result.cost.unknown_usage_reserved_usd>0
    assert result.response.risk_explanation is None
    assert 'SECRET' not in result.model_dump_json()


def test_budget_underestimate_stops_instead_of_hiding_actual_usage(models):
    class HugeUsage(ScriptedRiskModel):
        async def get_response(self,*args,**kwargs):
            response=await super().get_response(*args,**kwargs)
            response.usage=Usage(requests=1,input_tokens=900000,output_tokens=5,total_tokens=900005)
            return response
    models['risk']=HugeUsage()
    result=execute(mode='risk')
    assert result.response.risk_explanation is None and 'live_reservation_exceeded' in result.cost.failure_codes
    assert result.cost.observed_estimated_cost_usd>result.cost.max_cost_usd
    assert models['risk'].calls==1


def test_semantic_flag_still_withholds_live_content(models):
    models['clinical_review']=ScriptedClinicalModel(category='overconfidence',component='nutrition')
    result=execute()
    assert result.response.status=='partially_completed' and result.response.nutrition is None
    assert result.response.risk_explanation is not None
    assert result.response.clinical_reviews[1].review.status=='blocked'


def test_cli_preflight_never_constructs_client(monkeypatch,capsys):
    monkeypatch.setattr(live_agents,'Settings',lambda:config())
    def forbidden(*args): raise AssertionError('Client must not be constructed')
    monkeypatch.setattr(live_agents,'openai_models',forbidden)
    monkeypatch.setattr('sys.argv',['live_agents','--preflight'])
    live_agents.main()
    output=capsys.readouterr().out
    assert json.loads(output)['live_calls_made']==0 and 'unit-test-not-a-real-key' not in output


def test_cli_requires_explicit_action(monkeypatch):
    monkeypatch.setattr('sys.argv',['live_agents'])
    with pytest.raises(SystemExit): live_agents.main()


@pytest.mark.parametrize('mixed', [False, True, 'presentation'])
def test_real_openai_sdk_http_serialization_without_network(monkeypatch, mixed):
    """Real Responses client+SDK model+Runner, only HTTP inference replaced."""
    scripted={'run_risk_explanation':ScriptedOrchestratorModel(), 'get_explanation_context':ScriptedRiskModel(),
        'get_nutrition_reference':ScriptedNutritionModel(),'get_clinical_review_evidence':ScriptedClinicalModel()}
    requests=[]
    async def handler(request):
        body=json.loads(request.content)
        requests.append(body)
        assert request.url.host=='api.openai.com'
        assert body['store'] is False and body['parallel_tool_calls'] is False
        assert body['service_tier']=='default' and body['text']['format']['strict'] is True
        fast = mixed and body['tools'][0]['name'] in ('get_explanation_context','get_clinical_review_evidence')
        assert body['reasoning']['effort'] == ('low' if fast else 'none' if mixed=='presentation' else 'medium')
        assert body['model'] == ('gpt-5.5' if fast else 'gpt-5.4-mini' if mixed=='presentation' else 'configured-test-model')
        assert body['text']['verbosity'] == 'low'
        tools=[SimpleNamespace(name=t['name']) for t in body['tools']]
        items=body['input']
        for item in items:
            if item.get('role')=='user' and isinstance(item.get('content'),list):
                item['content']=''.join(part.get('text','') for part in item['content'])
        model=scripted[tools[0].name]
        response=await model.get_response(body.get('instructions'),items,
            SimpleNamespace(store=False,parallel_tool_calls=False),tools,
            SimpleNamespace(is_strict_json_schema=lambda:True),[],None)
        return httpx.Response(200,json={'id':f'resp_{len(requests)}','object':'response','created_at':1,
            'model':body['model'],'status':'completed','output':[item.model_dump(mode='json') for item in response.output],
            'usage':{'input_tokens':10,'output_tokens':5,'total_tokens':15,
                'input_tokens_details':{'cached_tokens':0},'output_tokens_details':{'reasoning_tokens':0}},
            'parallel_tool_calls':False,'tool_choice':'auto','tools':body['tools']})
    # Keep the actual factory, SDK client, tools, parsers, and guardrails; replace only transport.
    monkeypatch.setattr('openai.DefaultAsyncHttpxClient',lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    overrides = {name:dict(model='gpt-5.5',reasoning_effort='low') for name in ('risk','clinical_review')} if mixed else {}
    prices = {'gpt-5.5':dict(input_usd_per_million='5',output_usd_per_million='30',pricing_as_of='2026-11-23')} if mixed else {}
    if mixed=='presentation':
        overrides.update({name:dict(model='gpt-5.4-mini',reasoning_effort='none') for name in ('orchestrator','nutrition')})
        prices['gpt-5.4-mini']=dict(input_usd_per_million='0.75',output_usd_per_million='4.50',pricing_as_of='2026-11-23')
    result=execute(settings=config(live_reasoning_effort='medium', live_verbosity='low',
        agent_model_overrides=overrides,live_model_prices=prices))
    assert result.response.status=='completed', result.response.execution.failure_codes
    assert len(requests)==11 and result.cost.model_calls==11


def test_cli_export_separates_case_from_events(models,monkeypatch,capsys,tmp_path):
    real_settings=live_agents.Settings
    class ConfigFactory:
        def __new__(cls): return config()
        model_validate=real_settings.model_validate
    monkeypatch.setattr(live_agents,'Settings',ConfigFactory)
    events=tmp_path/'events.jsonl'; result=tmp_path/'case.json'
    monkeypatch.setattr('sys.argv',['live_agents','--live','--mode','risk','--events-out',str(events),'--result-out',str(result)])
    live_agents.main()
    assert 'PG00001' not in events.read_text() and 'PG00001' in result.read_text()
    assert 'unit-test-not-a-real-key' not in capsys.readouterr().out
    assert json.loads(result.read_text())['response']['risk_explanation']['status']=='explained'


def test_cli_does_not_overwrite_or_spend_before_output_validation(models,monkeypatch,tmp_path):
    monkeypatch.setattr(live_agents,'Settings',lambda:config())
    path=tmp_path/'existing.jsonl'; path.write_text('keep')
    monkeypatch.setattr('sys.argv',['live_agents','--live','--events-out',str(path)])
    with pytest.raises(SystemExit): live_agents.main()
    assert path.read_text()=='keep' and all(m.calls==0 for m in models.values())


def test_legacy_entry_point_has_same_opt_in_and_review(models):
    from maternal_risk_ai.live_explain import run_live
    result=asyncio.run(run_live(enabled=True,data_dir=live_agents.DATA,visit_id='PG00001_V05',selected_outcome='gdm',settings=config()))
    assert result.status=='explained' and models['clinical_review'].calls==2


def test_unreported_usage_is_reserved_and_stops(models):
    class NoUsage(ScriptedRiskModel):
        async def get_response(self,*args,**kwargs):
            result=await super().get_response(*args,**kwargs)
            result.usage=Usage()
            return result
    models['risk']=NoUsage()
    result=execute(mode='risk')
    assert 'live_usage_unavailable' in result.cost.failure_codes
    assert result.cost.unknown_usage_reserved_usd>0 and models['risk'].calls==1
    api=next(e for e in result.events if e.phase=='api')
    assert api.estimated_cost_usd is None and api.reserved_cost_usd>0


def test_factory_uses_fixed_openai_endpoint_zero_retries_and_closes(monkeypatch):
    import openai
    captured={}
    class Client:
        def __init__(self,**kwargs): captured.update(kwargs)
        async def __aenter__(self): return self
        async def __aexit__(self,*args):
            captured['closed']=True
            await captured['http_client'].aclose()
    monkeypatch.setattr(openai,'AsyncOpenAI',Client)
    monkeypatch.setenv('OPENAI_BASE_URL','https://untrusted.invalid/v1')
    async def inspect():
        async with live_agents.openai_models(config()) as values:
            assert set(values)=={'orchestrator','risk','nutrition','clinical_review'}
            assert all(isinstance(model,OpenAIResponsesModel) for model in values.values())
    asyncio.run(inspect())
    assert captured['base_url']=='https://api.openai.com/v1' and captured['max_retries']==0 and captured['closed']
    assert captured['http_client'].trust_env is False
