"""Presentation configuration and replay, with real SDK services and mocked inference."""
import asyncio
import json
from decimal import Decimal

import pytest
from agents.usage import Usage

from test_live_execution import config, execute, models
from test_provider_dashboard import resources, selection, APP
from fake_clinical_model import ScriptedClinicalModel
from maternal_risk_ai import live_agents
from maternal_risk_ai.config.agent_models import resolve_agent_model
from maternal_risk_ai.data_access.demo_store import DemoStore
from maternal_risk_ai.services import provider_dashboard as dashboard
from maternal_risk_ai.services.demo_recordings import save_recording, replay_recording
from maternal_risk_ai.services.presentation_budget import presentation_settings, require_presentation_fit


def presentation(**changes):
    overrides = {name:dict(model='gpt-5.4-mini' if name in ('orchestrator','nutrition') else 'gpt-5.5',
        reasoning_effort='none' if name in ('orchestrator','nutrition') else 'low',verbosity='low')
        for name in ('orchestrator','risk','nutrition','clinical_review')}
    prices = {name:dict(input_usd_per_million=i,output_usd_per_million=o,pricing_as_of='2026-11-23')
        for name,i,o in [('gpt-5.4-mini','0.75','4.50'),('gpt-5.5','5','30')]}
    return config(**(dict(presentation_mode_enabled=True,presentation_max_cost_usd=Decimal('10'),
        live_max_cost_usd=Decimal('5'),agent_model_overrides=overrides,live_model_prices=prices,
        live_max_input_tokens_per_call=80000,orchestrator_max_output_tokens=512,
        risk_agent_max_output_tokens=4096,nutrition_agent_max_output_tokens=6000,
        clinical_review_max_output_tokens=6000) | changes))


def live_selection(**changes):
    return selection(**(dict(execution_mode='live',workflow='combined',nutrition_policy='demo') | changes))


def test_combined_conservative_envelope_and_isolated_budget():
    settings = presentation()
    effective = presentation_settings(settings,'combined')
    preview = require_presentation_fit(effective,'combined')
    assert preview['normal_model_calls']==11
    assert Decimal(preview['normal_workflow_reservation_usd'])==Decimal('3.726672')
    assert Decimal(preview['full_workflow_reservation_usd'])==Decimal('5.309640')
    assert preview['fits_configured_budget'] and effective.live_max_cost_usd==10
    assert settings.live_max_cost_usd==5
    assert presentation_settings(settings,'risk_explanation').live_max_cost_usd==5
    assert effective.orchestrator_max_total_tokens==settings.orchestrator_max_total_tokens==24000
    assert effective.live_timeout_seconds==settings.live_timeout_seconds
    assert resolve_agent_model(effective,'nutrition').reasoning_effort=='none'
    assert resolve_agent_model(effective,'clinical_review').reasoning_effort=='low'


@pytest.mark.parametrize('changes',[
    {'presentation_max_cost_usd':Decimal('5')},{'live_max_model_calls':10}])
def test_full_workflow_preflight_blocks_before_model_factory(models,changes):
    with pytest.raises(ValueError,match='conservative presentation'):
        execute(settings=presentation(**changes))
    assert all(m.calls==0 for m in models.values())


def test_production_cannot_enable_presentation():
    settings=presentation(app_env='production',nutrition_source_policy='strict')
    with pytest.raises(ValueError,match='restricted'):
        presentation_settings(settings,'combined')


def test_mini_rejects_unsupported_minimal_effort():
    settings=presentation(agent_model_overrides={'nutrition':{'model':'gpt-5.4-mini','reasoning_effort':'minimal'}})
    with pytest.raises(ValueError,match='supports'):
        resolve_agent_model(settings,'nutrition')


def test_completed_combined_and_compact_review_preserve_all_evidence(models,resources):
    before=dashboard.source_fingerprint()
    compact=execute(settings=presentation())
    compact_package=models['clinical_review'].last_payload
    assert compact.response.status=='completed' and compact.cost.model_calls==11
    assert models['nutrition'].calls==2 and models['clinical_review'].calls==4
    assert all(d.released for d in compact.response.release_decisions)
    assert all(r.review.status=='passed' for r in compact.response.clinical_reviews)
    assert compact.response.nutrition.route.approval_status=='unapproved'
    assert compact.response.nutrition.output.source_policy=='demo'
    full=execute(settings=presentation(clinical_review_compact_evidence=False))
    full_package=models['clinical_review'].last_payload
    assert full.response.status=='completed'
    for field in ('statements','checks','authoritative_prediction','source_policy'):
        assert compact_package[field]==full_package[field]
    assert compact_package['nutrition_reference']==full_package['candidate']['route']
    assert 'candidate' not in compact_package
    assert len(json.dumps(compact_package))<len(json.dumps(full_package))
    authoritative=dashboard.selected_context(resources,live_selection()).predictions[0]
    assert compact.response.risk_explanation.authoritative_prediction==authoritative
    assert compact.response.nutrition.authoritative_prediction==authoritative
    assert dashboard.source_fingerprint()==before


def test_review_token_limit_settles_cost_after_response(models):
    class UsageReview(ScriptedClinicalModel):
        async def get_response(self,*args,**kwargs):
            response=await super().get_response(*args,**kwargs)
            if self.calls==4:
                response.usage=Usage(requests=1,input_tokens=6117,output_tokens=278,total_tokens=6395)
            return response
    models['clinical_review']=UsageReview()
    # Ten earlier responses use 15 tokens each; final input/output crosses 6500.
    result=execute(settings=presentation(orchestrator_max_total_tokens=6500))
    assert result.response.status=='partially_completed'
    assert result.response.risk_explanation is not None and result.response.nutrition is None
    assert result.cost.failure_codes==('live_token_limit',)
    assert result.cost.unknown_usage_reserved_usd==0
    event=next(e for e in result.events if e.phase=='api' and e.failure_codes==('live_token_limit',))
    assert event.agent=='clinical_review' and event.model_calls==1
    assert event.input_tokens==6117 and event.output_tokens==278
    assert event.estimated_cost_usd==pytest.approx(.038925)
    terminal=next(e for e in result.response.execution.diagnostics if e.stage=='api' and 'live_token_limit' in e.failure_codes)
    assert terminal.api_attempted and terminal.api_response_received and terminal.usage_known
    assert terminal.outstanding_reserved_usd==0 and terminal.released_reservation_usd>0
    assert terminal.remaining_token_budget<0 and terminal.remaining_cost_budget_usd>0


@pytest.fixture
def recording(models,resources,tmp_path):
    settings=presentation()
    selected=live_selection()
    result=execute(settings=settings)
    store=DemoStore(tmp_path/'recordings')
    record=save_recording(resources,selected,settings,result,store=store)
    return settings,selected,store,record


def test_recording_round_trip_revalidates_without_api(recording,resources,monkeypatch):
    settings,selected,store,record=recording
    def forbidden(*args,**kwargs):
        raise AssertionError('Replay cannot construct a live client')
    monkeypatch.setattr(live_agents,'openai_models',forbidden)
    replayed=replay_recording(resources,selected.model_copy(update={'execution_mode':'replay'}),
        settings.model_copy(update={'openai_api_key':None,'live_api_enabled':False}),record.run_id,store=store)
    assert replayed.result.response==record.result.response
    assert replayed.label=='Recorded live OpenAI demonstration'
    assert replayed.source_policy_version=='nutrition-exercise-v1'
    assert replayed.prediction_model_version==record.result.response.authoritative_prediction.model_version
    assert store.path(record.run_id).stat().st_mode & 0o777==0o600
    assert store.key_path.stat().st_mode & 0o777==0o600
    text=store.path(record.run_id).read_text()
    assert 'unit-test-not-a-real-key' not in text and 'system_instructions' not in text
    with pytest.raises(FileExistsError):
        save_recording(resources,selected,settings,record.result,store=store)


@pytest.mark.parametrize('changes',[
    {'selected_outcome':'preeclampsia'},{'visit_id':'PG00001_V07'},
    {'workflow':'nutrition'},{'nutrition_policy':'strict'}])
def test_replay_requires_exact_selection_and_policy(recording,resources,changes):
    settings,selected,store,record=recording
    with pytest.raises(ValueError,match='selection or nutrition policy'):
        replay_recording(resources,selected.model_copy(update=changes),settings,record.run_id,store=store)


def test_replay_rejects_changed_sources(recording,resources,monkeypatch):
    settings,selected,store,record=recording
    monkeypatch.setattr(dashboard,'source_fingerprint',lambda:'0'*64)
    with pytest.raises(ValueError,match='source evidence has changed'):
        replay_recording(resources,selected,settings,record.run_id,store=store)


@pytest.mark.parametrize('changes',[
    {'presentation_mode_enabled':False},
    {'app_env':'production','nutrition_source_policy':'strict'}])
def test_recording_and_replay_require_permitted_local_presentation(recording,resources,changes):
    settings,selected,store,record=recording
    restricted=type(settings).model_validate(settings.model_dump() | changes)
    with pytest.raises(ValueError,match='explicit local presentation'):
        replay_recording(resources,selected,restricted,record.run_id,store=store)
    with pytest.raises(ValueError,match='explicit local presentation'):
        save_recording(resources,selected,restricted,record.result,store=store)


def test_replay_rejects_file_tampering(recording,resources):
    settings,selected,store,record=recording
    path=store.path(record.run_id)
    envelope=json.loads(path.read_text())
    envelope['payload']=envelope['payload'].replace('Recorded live','Falsified live')
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError,match='integrity'):
        replay_recording(resources,selected,settings,record.run_id,store=store)


@pytest.mark.parametrize('kind',['prediction','review','citation','shap'])
def test_replay_runs_current_guardrails_even_for_signed_invalid_record(recording,resources,kind):
    settings,selected,store,record=recording
    data=record.model_dump(mode='json')
    response=data['result']['response']
    if kind=='prediction':
        response['authoritative_prediction']['predicted_probability']='0.99'
    elif kind=='review':
        response['clinical_reviews'][0]['review']['payload_sha256']='0'*64
    elif kind=='citation':
        response['nutrition']['output']['citations'][0]['citation_id']='invented-citation'
    else:
        response['risk_explanation']['explanation']['contributing_features'][0]['evidence']['rank']=5
    from maternal_risk_ai.schemas.demo_recording import DemoRecording
    with pytest.raises(Exception):
        altered=DemoRecording.model_validate(data)
        store.path(record.run_id).unlink()
        store.save(altered)
        replay_recording(resources,selected,settings,record.run_id,store=store)


@pytest.mark.parametrize('mode',['offline','replay'])
def test_cannot_save_offline_or_replay_as_new_live(recording,resources,mode):
    settings,selected,store,record=recording
    with pytest.raises(ValueError,match='cannot be saved'):
        save_recording(resources,selected.model_copy(update={'execution_mode':mode}),settings,record.result,store=store)


def test_partial_result_cannot_be_recorded(models,resources,tmp_path):
    models['clinical_review']=ScriptedClinicalModel(category='overconfidence',component='nutrition')
    result=execute(settings=presentation())
    assert result.response.status=='partially_completed'
    with pytest.raises(ValueError,match='Only completed'):
        save_recording(resources,live_selection(),presentation(),result,store=DemoStore(tmp_path))


def test_replay_execution_entry_point_never_falls_back_to_mock_or_live(resources,models):
    with pytest.raises(ValueError,match='never executes agents'):
        asyncio.run(dashboard.execute_analysis(resources,live_selection(execution_mode='replay'),presentation()))
    assert all(m.calls==0 for m in models.values())


def test_ui_save_then_replay_has_no_paid_form_or_new_model_calls(models,resources,monkeypatch,tmp_path):
    from streamlit.testing.v1 import AppTest
    from apps.provider_app import recordings
    store=DemoStore(tmp_path)
    monkeypatch.setattr(recordings,'DemoStore',lambda:store)
    monkeypatch.setattr('maternal_risk_ai.services.demo_recordings.DemoStore',lambda:store)
    monkeypatch.setattr(dashboard,'load_settings',lambda:presentation())
    monkeypatch.setattr(dashboard,'load_resources',lambda:resources)
    app=AppTest.from_file(APP,default_timeout=30).run()
    assert not app.exception
    app.selectbox(key='source_policy').select('demo').run()
    app.radio(key='mode').set_value('live').run()
    assert app.selectbox(key='workflow').value=='combined'
    assert any('Full conservative workflow reservation: $5.30964' in x.value for x in app.markdown)
    app.checkbox(key='paid_confirmation').check()
    next(b for b in app.button if b.label=='Generate AI Analysis').click().run()
    assert not app.exception and app.session_state['analysis_result'].response.status=='completed'
    next(b for b in app.button if b.label=='Save validated live demonstration').click().run()
    assert len(store.identifiers())==1
    before={k:m.calls for k,m in models.items()}
    # Replay remains available with no credentials and no live preflight permission.
    monkeypatch.setattr(dashboard,'load_settings',lambda:presentation(openai_api_key=None,live_api_enabled=False))
    app.radio(key='mode').set_value('replay').run()
    assert 'analysis_result' not in app.session_state
    assert not app.checkbox and not any(b.label=='Generate AI Analysis' for b in app.button)
    next(b for b in app.button if b.label=='Replay validated recording').click().run()
    assert not app.exception and not app.error
    assert app.session_state['analysis_result'].response.status=='completed'
    assert any('Recorded live OpenAI demonstration' in i.value for i in app.info)
    assert {k:m.calls for k,m in models.items()}==before
    app.selectbox(key='source_policy').select('strict').run()
    assert 'analysis_result' not in app.session_state
    assert not any(b.label=='Replay validated recording' for b in app.button)
