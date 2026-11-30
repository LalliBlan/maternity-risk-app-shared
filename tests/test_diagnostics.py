"""Typed injected failures, real SDK paths, persistence, and metadata-only UI."""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import json
from uuid import uuid4

import httpx2 as httpx
import pytest
from openai import (APIConnectionError, APITimeoutError, AuthenticationError,
    PermissionDeniedError, BadRequestError, RateLimitError, InternalServerError)
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from maternal_risk_ai import live_agents
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.data_access import diagnostic_store
from maternal_risk_ai.data_access.diagnostic_store import DiagnosticStore
from maternal_risk_ai.demo_models.clinical import ScriptedClinicalModel
from maternal_risk_ai.demo_models.nutrition import ScriptedNutritionModel
from maternal_risk_ai.demo_models.orchestrator import ScriptedOrchestratorModel
from maternal_risk_ai.demo_models.risk import ScriptedRiskModel
from maternal_risk_ai.schemas.diagnostics import DiagnosticEvent
from maternal_risk_ai.services import diagnostics, provider_dashboard as service
from test_provider_dashboard import APP, app, resources, selection, live_config

SECRET = 'SENTINEL_PRIVATE_PATIENT_AND_API_KEY'
REQUEST_ID = 'req_' + 'a'*32


def api_error(error_class, status):
    request = httpx.Request('POST', 'https://api.openai.com/v1/responses',
        headers={'Authorization':f'Bearer {SECRET}'})
    if status is None:
        return error_class(request=request)
    response = httpx.Response(status, request=request, headers={'x-request-id':REQUEST_ID},
        json={'error':{'message':SECRET}})
    return error_class(SECRET, response=response, body={'message':SECRET})


@pytest.fixture
def models(monkeypatch):
    values = dict(orchestrator=ScriptedOrchestratorModel(), risk=ScriptedRiskModel(),
        nutrition=ScriptedNutritionModel(), clinical_review=ScriptedClinicalModel())
    @asynccontextmanager
    async def factory(settings):
        yield values
    monkeypatch.setattr(live_agents, 'openai_models', factory)
    return values


@pytest.fixture
def local_store(monkeypatch, tmp_path):
    monkeypatch.setattr(diagnostic_store, 'DEFAULT_DIRECTORY', tmp_path/'diagnostics')
    return DiagnosticStore()


def run_live(**changes):
    return asyncio.run(live_agents.run_live(enabled=True, mode='orchestrator',
        settings=live_config(nutrition_source_policy='demo', **changes)))


@pytest.mark.parametrize('error_class,status,category', [
    (AuthenticationError,401,'authentication_failure'),
    (PermissionDeniedError,403,'permission_or_model_access'),
    (BadRequestError,400,'invalid_api_request'), (RateLimitError,429,'rate_limit'),
    (InternalServerError,500,'api_server_error'), (APIConnectionError,None,'connection_failure'),
    (APITimeoutError,None,'api_timeout')])
def test_typed_api_errors_survive_nested_specialist_aggregation(models, local_store, error_class, status, category):
    class FailingModel(ScriptedRiskModel):
        async def get_response(self, *args, **kwargs):
            self.calls += 1
            # Deliberately wrap the API exception as a runner might do.
            raise RuntimeError(SECRET) from api_error(error_class, status)
    models['risk'] = FailingModel()
    result = run_live(developer_diagnostics_enabled=True)
    events = result.response.execution.diagnostics
    failure = next(e for e in events if e.status == 'failed')
    assert (failure.component, failure.stage, failure.error_category) == ('risk', 'api', category)
    assert failure.http_status == status
    assert failure.request_id == (REQUEST_ID if status is not None else None)
    assert failure.api_attempted and failure.usage_known is False
    assert failure.api_response_received == (True if status is not None else None)
    assert result.response.risk_explanation is None
    assert result.cost.unknown_usage_reserved_usd > 0
    assert 'live_request_failed_usage_unknown' in result.cost.failure_codes
    assert all(str(e.workflow_id) == result.workflow_id for e in events)
    saved = local_store.get(result.workflow_id)
    assert saved.events == events and saved.status == result.response.status
    assert SECRET not in saved.model_dump_json()
    assert 'PG00001' not in saved.model_dump_json()
    assert result.response.execution.diagnostic_storage_status == 'saved'


def test_sdk_http_authentication_error_is_observed_without_network(monkeypatch, local_store):
    from agents import OpenAIResponsesModel
    from openai import AsyncOpenAI
    requests = []
    def response(request):
        requests.append(request)
        return httpx.Response(401, headers={'x-request-id':REQUEST_ID},
            json={'error':{'message':SECRET, 'type':'invalid_request_error', 'code':'invalid_api_key'}})
    @asynccontextmanager
    async def factory(settings):
        async with AsyncOpenAI(api_key='offline-placeholder', max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(response))) as client:
            yield {name:OpenAIResponsesModel(model='configured-test-model', openai_client=client)
                for name in ('orchestrator','risk','nutrition','clinical_review')}
    monkeypatch.setattr(live_agents, 'openai_models', factory)
    result = run_live(developer_diagnostics_enabled=True)
    first = next(e for e in result.response.execution.diagnostics if e.status == 'failed')
    assert first.component == 'orchestrator' and first.error_category == 'authentication_failure'
    assert first.http_status == 401 and first.request_id == REQUEST_ID
    assert first.api_error_code == 'invalid_api_key'
    assert first.api_response_received and not first.usage_known
    assert len(requests) == 1
    assert not result.response.clinical_reviews
    assert SECRET not in local_store.get(result.workflow_id).model_dump_json()


@pytest.mark.parametrize('component', ['orchestrator','risk','nutrition','clinical_review'])
def test_earliest_failure_names_the_failed_agent(models, component):
    class Failed(ScriptedRiskModel):
        async def get_response(self, *args, **kwargs):
            raise RuntimeError(SECRET)
    models[component] = Failed()
    result = run_live()
    first = next(e for e in result.response.execution.diagnostics if e.status == 'failed')
    assert first.component == component and first.error_category == 'unknown_error'
    assert first.stage == 'api'
    assert SECRET not in json.dumps([e.model_dump(mode='json') for e in result.response.execution.diagnostics])


def test_outer_timeout_retains_unknown_usage(models):
    class Slow(ScriptedRiskModel):
        async def get_response(self, *args, **kwargs):
            await asyncio.sleep(1)
    models['orchestrator'] = Slow()
    result = run_live(live_request_timeout_seconds=0.01)
    first = next(e for e in result.response.execution.diagnostics if e.status == 'failed')
    assert first.error_category == 'execution_timeout'
    assert first.failure_codes == ('live_request_timeout_usage_unknown',)
    assert first.api_response_received is None and first.usage_known is False


@pytest.mark.parametrize('changes,code', [
    ({'live_max_cost_usd':'0.000001'},'live_cost_limit'),
    ({'live_max_input_tokens_per_call':1024},'live_input_reservation_limit')])
def test_budget_rejection_records_no_api_attempt(models, changes, code):
    result = run_live(**changes)
    first = next(e for e in result.response.execution.diagnostics if e.status == 'failed')
    assert first.error_category == 'application_budget_limit' and first.failure_codes == (code,)
    assert first.api_attempted is False and first.usage_known is None
    assert all(m.calls == 0 for m in models.values())


@pytest.mark.parametrize('component,mutation,code', [
    ('risk', lambda d,p: d['contributing_features'][0].update(shap_value='123456'), 'claim_or_evidence_mismatch'),
    ('nutrition', lambda d,p: d['citations'][0].update(citation_id='INVENTED'), 'nutrition_mismatch:citations')])
def test_grounding_failure_details_survive_withholding(models, component, mutation, code):
    models[component] = (ScriptedRiskModel if component == 'risk' else ScriptedNutritionModel)(mutate=mutation)
    result = run_live()
    events = result.response.execution.diagnostics
    assert any(e.component == component and e.stage == 'structured_output' and e.validation_passed for e in events)
    assert any(e.component == component and e.stage == 'validation' and code in e.failure_codes
        and e.error_category == 'guardrail_rejection' for e in events)
    assert getattr(result.response, 'risk_explanation' if component == 'risk' else 'nutrition') is None


def test_invalid_structured_output_is_observable(models):
    models['risk'] = ScriptedRiskModel(malformed=True)
    result = run_live()
    assert any(e.component == 'risk' and e.stage == 'structured_output' and e.status == 'failed'
        and 'invalid_agent_output' in e.failure_codes for e in result.response.execution.diagnostics)
    assert result.response.risk_explanation is None


def test_tool_failure_is_recorded_before_safe_abstention(models):
    models['risk'] = ScriptedRiskModel(tool_args={'visit_id':'other','prediction_run_id':None})
    result = run_live()
    first = next(e for e in result.response.execution.diagnostics if e.status == 'failed')
    assert first.component == 'risk' and first.stage == 'tool'
    assert first.tool == 'get_explanation_context' and first.error_category == 'tool_execution_failure'
    assert first.failure_codes == ('tool_scope_violation',)


def test_review_rejection_remains_withheld(models):
    models['clinical_review'] = ScriptedClinicalModel(category='overconfidence', component='nutrition')
    result = run_live()
    assert result.response.nutrition is None and result.response.risk_explanation
    assert any(e.stage == 'release' and e.component == 'nutrition' and e.released is False
        and e.error_category == 'clinical_review_rejection' for e in result.response.execution.diagnostics)


def test_success_timeline_correlation_and_storage_reopen(models, local_store):
    result = run_live(developer_diagnostics_enabled=True)
    assert result.response.status == 'completed'
    events = result.response.execution.diagnostics
    assert all(str(e.workflow_id) == result.workflow_id for e in events)
    assert all(e.workflow_id == result.workflow_id for e in result.events)
    assert [e.sequence for e in events] == list(range(1,len(events)+1))
    assert not any(e.status == 'failed' for e in events)
    for component, tool in [('risk','get_explanation_context'), ('nutrition','get_nutrition_reference'),
            ('clinical_review','get_clinical_review_evidence')]:
        assert any(e.component == component and e.stage == 'tool' and e.tool == tool and e.status == 'completed' for e in events)
    assert any(e.reviewed_component == 'nutrition' and e.stage == 'structured_output' for e in events)
    assert DiagnosticStore(local_store.directory).get(result.workflow_id).events == events
    api_cost = sum(e.estimated_cost_usd or 0 for e in events if e.stage == 'api')
    assert api_cost == pytest.approx(float(result.cost.observed_estimated_cost_usd))


def test_concurrent_workflows_do_not_mix_context(models):
    async def both():
        return await asyncio.gather(*(live_agents.run_live(enabled=True, mode='orchestrator', settings=live_config()) for _ in range(2)))
    # Fresh factories avoid shared scripted-model state across requests.
    results = asyncio.run(both())
    assert results[0].workflow_id != results[1].workflow_id
    for result in results:
        assert all(str(e.workflow_id) == result.workflow_id for e in result.response.execution.diagnostics)


def test_storage_retention_deletion_and_schema_safety(tmp_path):
    store = DiagnosticStore(tmp_path, retention_days=2, max_runs=2)
    now = datetime.now(timezone.utc)
    ids = [str(uuid4()) for _ in range(4)]
    for index, identifier in enumerate(ids):
        store.append(DiagnosticEvent(workflow_id=identifier, sequence=1, timestamp=now-timedelta(days=4-index),
            component='application', stage='workflow', status='completed', elapsed_ms=0))
    store.prune(now=now)
    assert set(store.recent()) == set(ids[-2:])
    store.delete(ids[-1])
    assert store.get(ids[-1]) is None
    with pytest.raises(ValueError):
        store.get("' OR 1=1")
    with pytest.raises(ValidationError):
        DiagnosticEvent(workflow_id=ids[0], sequence=1, timestamp=now, component='risk',
            stage='tool', status='failed', elapsed_ms=0, failure_codes=(SECRET,))
    with pytest.raises(ValidationError):
        DiagnosticEvent(workflow_id=ids[0], sequence=1, timestamp=now, component='risk',
            stage='tool', status='failed', elapsed_ms=0, raw_message=SECRET)


def test_unknown_and_sensitive_request_ids_are_not_logged():
    error = api_error(AuthenticationError, 401)
    error.request_id = SECRET
    error.code = SECRET
    error.param = SECRET
    metadata = diagnostics.classify_error(error)
    assert metadata['request_id'] is None and SECRET not in json.dumps(metadata)
    assert metadata['api_error_code'] is None and metadata['api_error_param'] is None
    assert diagnostics.classify_error(RuntimeError(SECRET)) == {'error_category':'unknown_error'}


def test_persistence_failure_does_not_change_release(models, monkeypatch, local_store):
    def broken(*args, **kwargs):
        raise OSError(SECRET)
    monkeypatch.setattr(DiagnosticStore, 'append', broken)
    result = run_live(developer_diagnostics_enabled=True)
    assert result.response.status == 'completed'
    assert result.response.execution.diagnostic_storage_status == 'failed'
    assert any('diagnostics_storage_failed' in e.failure_codes for e in result.response.execution.diagnostics)
    assert all(d.released for d in result.response.release_decisions)


def test_pydantic_error_inside_sdk_wrapper_is_identified():
    from agents import ModelBehaviorError
    try:
        DiagnosticEvent.model_validate({'patient': SECRET})
    except ValidationError as error:
        try:
            raise ModelBehaviorError(SECRET) from error
        except ModelBehaviorError as wrapped:
            assert diagnostics.classify_error(wrapped) == {'error_category':'structured_output_validation'}


def test_agent_turn_limit_retains_its_category(models):
    result = run_live(orchestrator_max_turns=1)
    assert any(e.error_category == 'agent_execution_limit' and
        'orchestrator_turn_limit_exceeded' in e.failure_codes for e in result.response.execution.diagnostics)


def test_recording_failure_does_not_modify_provider_response(models, monkeypatch):
    emit = diagnostics.DiagnosticCollector.emit
    def sometimes_broken(self, component, stage, status, **values):
        if stage == 'tool':
            raise ValueError(SECRET)
        return emit(self, component, stage, status, **values)
    monkeypatch.setattr(diagnostics.DiagnosticCollector, 'emit', sometimes_broken)
    result = run_live()
    assert result.response.status == 'completed'
    assert any('diagnostics_recording_failed' in e.failure_codes for e in result.response.execution.diagnostics)


def test_developer_panel_failed_request_and_persistence(app, models, monkeypatch, local_store):
    monkeypatch.setattr(service, 'load_settings', lambda: live_config(developer_diagnostics_enabled=True))
    class Failed(ScriptedOrchestratorModel):
        async def get_response(self, *args, **kwargs):
            raise api_error(AuthenticationError, 401)
    models['orchestrator'] = Failed()
    app.run()
    assert any(e.label == 'Developer Diagnostics — Local Testing Only' for e in app.expander)
    app.radio(key='mode').set_value('live').run()
    app.checkbox(key='paid_confirmation').check()
    next(b for b in app.button if b.label == 'Generate AI Analysis').click().run()
    assert not app.exception
    assert any('Earliest recorded failure' in e.value and 'authentication_failure' in e.value for e in app.error)
    result = app.session_state['analysis_result']
    rows = app.dataframe[-1].value
    assert rows['Earliest recorded failure'].sum() == 1
    assert 401 in rows['HTTP status'].values
    assert local_store.get(result.workflow_id)
    assert app.get('download_button')
    restarted = AppTest.from_file(APP, default_timeout=30).run()
    assert not restarted.exception
    assert result.workflow_id in restarted.selectbox(key='diagnostic_workflow').options
    assert any('authentication_failure' in e.value for e in restarted.error)
    # Another newly executed request selects its own record, not a stale failure.
    models['orchestrator'] = ScriptedOrchestratorModel()
    app.checkbox(key='paid_confirmation').check()
    next(b for b in app.button if b.label == 'Generate AI Analysis').click().run()
    current = app.session_state['analysis_result']
    assert current.workflow_id != result.workflow_id
    assert app.selectbox(key='diagnostic_workflow').value == current.workflow_id


@pytest.mark.parametrize('environment,enabled', [('production',True),('local',False)])
def test_panel_never_exposed_outside_explicit_local_opt_in(app, monkeypatch, environment, enabled):
    monkeypatch.setattr(service, 'load_settings', lambda: Settings(_env_file=None,
        app_env=environment, developer_diagnostics_enabled=enabled))
    def forbidden(*args, **kwargs):
        pytest.fail('Diagnostic storage must not initialize')
    monkeypatch.setattr(diagnostic_store, 'DiagnosticStore', forbidden)
    app.run()
    assert not app.exception
    assert not any(e.label == 'Developer Diagnostics — Local Testing Only' for e in app.expander)


def test_diagnostics_settings_default_and_field_type(monkeypatch):
    monkeypatch.delenv('DEVELOPER_DIAGNOSTICS_ENABLED', raising=False)
    settings = Settings(_env_file=None)
    assert Settings.model_fields['developer_diagnostics_enabled'].annotation is bool
    assert settings.developer_diagnostics_enabled is False
    assert not diagnostics.diagnostics_enabled(settings)


@pytest.mark.parametrize('value,expected', [('true', True), ('false', False), ('1', True), ('0', False)])
def test_diagnostics_environment_boolean_mapping(monkeypatch, value, expected):
    monkeypatch.setenv('DEVELOPER_DIAGNOSTICS_ENABLED', value)
    settings = Settings(_env_file=None, app_env='local')
    assert settings.developer_diagnostics_enabled is expected
    assert diagnostics.diagnostics_enabled(settings) is expected


def test_invalid_diagnostics_boolean_is_not_silently_disabled(monkeypatch):
    monkeypatch.setenv('DEVELOPER_DIAGNOSTICS_ENABLED', 'not-a-boolean')
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_dotenv_loading_and_environment_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv('DEVELOPER_DIAGNOSTICS_ENABLED', raising=False)
    env = tmp_path/'.env'
    env.write_text('DEVELOPER_DIAGNOSTICS_ENABLED=true\nDIAGNOSTICS_RETENTION_DAYS=3\nDIAGNOSTICS_MAX_RUNS=12\n')
    settings = Settings(_env_file=env, app_env='development')
    assert diagnostics.diagnostics_enabled(settings)
    assert settings.diagnostics_retention_days == 3
    assert settings.diagnostics_max_runs == 12
    monkeypatch.setenv('DEVELOPER_DIAGNOSTICS_ENABLED', 'false')
    assert not diagnostics.diagnostics_enabled(Settings(_env_file=env, app_env='development'))


@pytest.mark.parametrize('environment,expected', [
    ('local', True), ('development', True), ('test', True),
    ('production', False), ('staging', False), ('PRODUCTION', False)])
def test_environment_gate_with_enabled_env_flag(monkeypatch, environment, expected):
    monkeypatch.setenv('DEVELOPER_DIAGNOSTICS_ENABLED', 'true')
    settings = Settings(_env_file=None, app_env=environment, nutrition_source_policy='strict')
    assert diagnostics.diagnostics_enabled(settings) is expected


def test_stale_settings_reports_restart_instead_of_attribute_error(app, monkeypatch):
    from pydantic import create_model
    from pydantic_settings import BaseSettings
    OldSettings = create_model('Settings', __base__=BaseSettings,
        app_env=(str, 'development'))
    stale = OldSettings()
    with pytest.raises(diagnostics.DiagnosticsConfigurationError, match='Stop Streamlit completely'):
        diagnostics.diagnostics_enabled(stale)
    monkeypatch.setattr(service, 'load_settings', lambda: stale)
    app.run()
    assert not app.exception
    assert any('missing required diagnostics fields' in error.value for error in app.error)
    assert not app.get('download_button')


def test_diagnostic_launch_config_enables_existing_field():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    launch = json.loads((root/'.vscode/launch.json').read_text())
    config = next(c for c in launch['configurations']
        if c['name'] == 'Maternity: Provider Dashboard (Developer Diagnostics)')
    assert config['env']['DEVELOPER_DIAGNOSTICS_ENABLED'] == 'true'
    assert config['python'] == '${workspaceFolder}/.venv/bin/python'
    assert config['module'] == 'streamlit'
    assert config['cwd'] == '${workspaceFolder}'


def test_offline_dashboard_records_events_from_dotenv(app, monkeypatch, local_store, tmp_path):
    monkeypatch.delenv('DEVELOPER_DIAGNOSTICS_ENABLED', raising=False)
    env = tmp_path/'.env'
    env.write_text('DEVELOPER_DIAGNOSTICS_ENABLED=true\n')
    monkeypatch.setattr(service, 'load_settings', lambda: Settings(_env_file=env,
        app_env='local', live_api_enabled=False, openai_api_key=None))
    app.run()
    assert not app.exception
    app.selectbox(key='source_policy').set_value('demo').run()
    next(b for b in app.button if b.label == 'Generate AI Analysis').click().run()
    assert not app.exception
    result = app.session_state['analysis_result']
    assert result.status == 'completed'
    assert result.execution.diagnostic_storage_status == 'saved'
    persisted = DiagnosticStore(local_store.directory).get(result.execution.workflow_id)
    assert persisted.events == result.execution.diagnostics
    assert persisted.status == 'completed'
    assert not any(e.stage == 'api' for e in persisted.events)
    assert {'orchestrator', 'risk', 'nutrition', 'clinical_review'} <= {e.component for e in persisted.events}
    assert app.dataframe[-1].value['Sequence'].tolist() == [e.sequence for e in persisted.events]
    assert app.get('download_button')
