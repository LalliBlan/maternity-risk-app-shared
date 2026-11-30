"""Offline dashboard tests: real repository, SDK orchestration, and guardrails."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from apps.provider_app.charts import LABELS, longitudinal_chart, shap_rows
from maternal_risk_ai import live_agents
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
from maternal_risk_ai.data_access.repository import RepositoryError
from maternal_risk_ai.demo_models.clinical import ScriptedClinicalModel
from maternal_risk_ai.demo_models.nutrition import ScriptedNutritionModel
from maternal_risk_ai.demo_models.orchestrator import ScriptedOrchestratorModel
from maternal_risk_ai.demo_models.risk import ScriptedRiskModel
from maternal_risk_ai.schemas.prediction import OUTCOMES
from maternal_risk_ai.schemas.provider import DashboardSelection
from maternal_risk_ai.services import provider_dashboard as service
from maternal_risk_ai.services.showcase import SHOWCASE_PREGNANCIES, SHOWCASE_STAGES, showcase_visits

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT/'apps/provider_app/app.py')


def selection(**changes):
    return DashboardSelection(**(dict(pregnancy_id='PG00001', visit_id='PG00001_V05',
        prediction_run_id='RUN_PG00001_V05', selected_outcome='gdm') | changes))


def live_config(**changes):
    return Settings(_env_file=None, **(dict(app_env='local', openai_api_key='offline-placeholder',
        openai_model='configured-test-model', live_api_enabled=True, live_pricing_model='configured-test-model',
        live_pricing_as_of=date(2026, 11, 21), live_input_usd_per_million=Decimal('0.75'),
        live_output_usd_per_million=Decimal('4.50')) | changes))


@pytest.fixture(scope='session')
def resources(repository, feature_dictionary):
    return service.DashboardResources(repository, feature_dictionary,
        NutritionRepository(ROOT/'data/knowledge/nutrition.json', source_root=ROOT))


@pytest.fixture
def app(monkeypatch, resources):
    monkeypatch.setattr(service, 'load_settings', lambda: Settings(_env_file=None, app_env='local'))
    monkeypatch.setattr(service, 'load_resources', lambda: resources)
    return AppTest.from_file(APP, default_timeout=30)


def test_catalog_200_pregnancies_and_visit_membership(resources):
    ids = resources.repository.list_pregnancy_ids()
    assert len(ids) == 200 and ids[0] == 'PG00001'
    for pregnancy in ids:
        visits = resources.repository.list_visits(pregnancy)
        assert visits and all(v.pregnancy_id == pregnancy for v in visits)
        assert all(v.visit_id.startswith(pregnancy+'_') for v in visits)
    with pytest.raises(RepositoryError):
        resources.repository.list_visits('unknown')
    with pytest.raises(RepositoryError):
        service.selected_context(resources, selection(pregnancy_id='PG00002'))


def test_source_predictions_and_shap_are_unchanged(resources):
    context = service.selected_context(resources, selection())
    before = context.model_dump_json()
    assert tuple(p.outcome_name for p in context.predictions) == OUTCOMES
    assert context.predictions[0].predicted_probability == Decimal('0.1186577218')
    for prediction in context.predictions:
        rows = shap_rows(prediction)
        assert len(rows) == 5
        for row, driver in zip(rows, prediction.top_5_shap):
            assert row['Contribution'] == str(driver.shap_value)
            assert row['Direction'] == driver.direction
            assert row['Scale'] == 'log_odds'
            assert row['Mock imputation'] == (driver.feature_value is None)
    history = service.longitudinal_contexts(resources, selection())
    chart = longitudinal_chart(history, context.visit_id)
    assert len(chart.data) == 4
    for trace, outcome in zip(chart.data, OUTCOMES):
        assert trace.connectgaps is False
        assert trace.name == LABELS[outcome]
        for y, (_, source) in zip(trace.y, history):
            p = next(p for p in source.predictions if p.outcome_name == outcome) if source else None
            assert y == (float(p.predicted_probability) if p and p.prediction_status == 'scored' else None)
    assert chart.layout.shapes[0].x0 == float(context.gestational_age_weeks)
    assert context.model_dump_json() == before


@pytest.mark.parametrize('status', ['already_diagnosed', 'not_applicable'])
def test_masked_values_are_chart_gaps(resources, source_tables, status):
    raw = next(r for r in source_tables['predictions'] if r['prediction_status'] == status)
    selected = selection(pregnancy_id=raw['pregnancy_id'], visit_id=raw['visit_id'],
        prediction_run_id=raw['prediction_run_id'], selected_outcome=raw['outcome_name'])
    context = service.selected_context(resources, selected)
    p = next(p for p in context.predictions if p.outcome_name == selected.selected_outcome)
    assert p.predicted_probability is None and shap_rows(p) == []
    history = service.longitudinal_contexts(resources, selected)
    chart = longitudinal_chart(history, selected.visit_id)
    index = next(i for i, (v, _) in enumerate(history) if v.visit_id == selected.visit_id)
    assert chart.data[OUTCOMES.index(selected.selected_outcome)].y[index] is None


def test_repeated_runs_are_explicit_and_selected_run_is_pinned(resources, isolated_tables, write_tables):
    from copy import deepcopy
    original = isolated_tables['predictions'][0]
    visit = original['visit_id']
    run = original['prediction_run_id']
    copies = [deepcopy(r) for r in isolated_tables['predictions'] if r['visit_id'] == visit]
    mapping = {}
    for row in copies:
        mapping[row['prediction_id']] = row['prediction_id']+'_repeat'
        row['prediction_id'] += '_repeat'
        row['prediction_run_id'] += '_Z'
    drivers = [dict(r, prediction_id=mapping[r['prediction_id']]) for r in isolated_tables['shap_top5'] if r['prediction_id'] in mapping]
    isolated_tables['predictions'].extend(copies)
    isolated_tables['shap_top5'].extend(drivers)
    repo = write_tables(isolated_tables, provenance_policy='flag')
    data = replace(resources, repository=repo)
    pinned = selection(pregnancy_id=original['pregnancy_id'], visit_id=visit, prediction_run_id=run)
    history = service.longitudinal_contexts(data, pinned)
    assert next(c for v, c in history if v.visit_id == visit).prediction_run_id == run
    other = next(v for v in repo.list_visits(original['pregnancy_id']) if v.runs and v.visit_id != visit)
    history = service.longitudinal_contexts(data, pinned.model_copy(update={
        'visit_id': other.visit_id, 'prediction_run_id': other.runs[0].prediction_run_id}))
    assert next(c for v, c in history if v.visit_id == visit).prediction_run_id == run+'_Z'


@pytest.mark.parametrize('workflow,components', [
    ('risk_explanation', {'risk'}), ('nutrition', {'nutrition'}), ('combined', {'risk', 'nutrition'})])
def test_offline_actual_sdk_workflows(resources, workflow, components):
    selected = selection(workflow=workflow, nutrition_policy='demo')
    before = service.selected_context(resources, selected).predictions
    result = asyncio.run(service.execute_analysis(resources, selected, Settings(_env_file=None)))
    assert result.status == 'completed'
    assert {d.component for d in result.release_decisions if d.released} == components
    assert {r.review.reviewed_component for r in result.clinical_reviews} == components
    assert all(r.review.status == 'passed' and r.execution.application_validation_checked for r in result.clinical_reviews)
    assert result.execution.sdk_guardrail_checked and result.execution.application_validation_checked
    assert service.selected_context(resources, selected).predictions == before


def test_strict_nutrition_abstains_without_approval_changes(resources):
    before = (ROOT/'data/knowledge/nutrition.json').read_bytes()
    result = asyncio.run(service.execute_analysis(resources, selection(), Settings(_env_file=None)))
    assert result.status == 'partially_completed'
    assert result.nutrition.output.abstention_reason == 'unapproved_reference'
    assert result.risk_explanation.status == 'explained'
    assert (ROOT/'data/knowledge/nutrition.json').read_bytes() == before


def test_demo_rejected_outside_local_environments():
    with pytest.raises(ValueError):
        service.effective_settings(Settings(_env_file=None, app_env='production'), selection(nutrition_policy='demo'))


@pytest.mark.parametrize('field,value', [('visit_id','different'), ('pregnancy_id','different'),
    ('prediction_run_id','different'), ('selected_outcome','preeclampsia'), ('workflow','nutrition'),
    ('execution_mode','live'), ('nutrition_policy','demo')])
def test_selection_changes_invalidate_results_and_consent(field, value):
    base = Settings(_env_file=None)
    first = service.selection_key(selection(), base, 'source-version')
    state = {'analysis_identity': first, 'analysis_result': object(), 'paid_confirmation': True, 'analysis_error':'old'}
    changed = service.selection_key(selection().model_copy(update={field:value}), base, 'source-version')
    service.invalidate_stale(state, changed)
    assert state == {'analysis_identity':changed}


def test_settings_and_source_updates_invalidate_results():
    a = service.selection_key(selection(), Settings(_env_file=None), 'a')
    b = service.selection_key(selection(), Settings(_env_file=None, live_max_cost_usd=1), 'a')
    c = service.selection_key(selection(), Settings(_env_file=None), 'b')
    assert len({a,b,c}) == 3


def test_initialization_reruns_and_selection_never_invoke_agents(app, monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail('Browsing must not execute agents')
    monkeypatch.setattr(service, 'execute_analysis', forbidden)
    app.run()
    assert not app.exception
    assert len(app.selectbox(key='pregnancy').options) == 200
    assert len(app.metric) == 4
    assert app.selectbox(key='visit').value == 'PG00001_V05'
    app.selectbox(key='pregnancy').select('PG00002').run()
    assert app.selectbox(key='visit').value.startswith('PG00002_')
    assert not app.exception
    app.radio(key='mode').set_value('live').run()
    assert app.error and app.button[0].disabled
    app.run()
    assert not app.exception


def test_offline_ui_combined_demo_and_stale_result(app):
    app.run()
    app.selectbox(key='source_policy').select('demo').run()
    app.button[0].click().run()
    assert not app.exception
    result = app.session_state['analysis_result']
    assert result.status == 'completed'
    assert len(result.clinical_reviews) == 2
    assert len(app.tabs) == 4
    assert any('Newly executed mocked' in w.value for w in app.warning)
    assert any('risk: passed' in m.value for m in app.markdown)
    identity = result.execution.workflow_id
    app.run()
    assert app.session_state['analysis_result'].execution.workflow_id == identity
    app.selectbox(key='outcome').select('preeclampsia').run()
    assert 'analysis_result' not in app.session_state
    assert not app.exception


@pytest.mark.parametrize('kind', ['flagged', 'failed'])
def test_ui_withholds_content_for_flagged_or_failed_review(app, monkeypatch, kind):
    from maternal_risk_ai.demo_models import clinical
    if kind == 'flagged':
        monkeypatch.setattr(clinical, 'ScriptedClinicalModel', lambda: ScriptedClinicalModel(
            category='overconfidence', severity='moderate', component='nutrition'))
    else:
        class FailedReview(ScriptedClinicalModel):
            async def get_response(self, *args, **kwargs):
                raise RuntimeError('private diagnostic text must not be displayed')
        monkeypatch.setattr(clinical, 'ScriptedClinicalModel', FailedReview)
    app.run()
    app.selectbox(key='source_policy').select('demo').run()
    app.button[0].click().run()
    assert not app.exception
    response = app.session_state['analysis_result']
    assert response.nutrition is None
    if kind == 'flagged':
        assert response.status == 'partially_completed' and response.risk_explanation
    else:
        assert response.status == 'failed' and response.risk_explanation is None
    displayed = '\n'.join(str(e.value) for group in (app.text, app.markdown, app.warning, app.error) for e in group)
    assert 'private diagnostic text' not in displayed
    if kind == 'flagged':
        finding = next(r.review.findings[0] for r in response.clinical_reviews if r.review.findings)
        assert finding.exact_statement not in displayed
        assert finding.explanation in displayed
        assert 'nutrition: Withheld' in displayed


@pytest.mark.parametrize('changes', [{'live_api_enabled':False}, {'openai_api_key':None},
    {'live_pricing_model':'mismatch'}, {'live_allowed_visit_ids':('other',)}, {'live_max_cost_usd':Decimal('0.000001')}])
def test_live_preflight_limits_before_client(resources, monkeypatch, changes):
    def forbidden(*args, **kwargs):
        pytest.fail('Preflight must not construct a client')
    monkeypatch.setattr(live_agents, 'openai_models', forbidden)
    with pytest.raises(live_agents.LiveConfigurationError):
        service.live_preview(resources, selection(execution_mode='live'), live_config(**changes))


@pytest.mark.parametrize('workflow,count', [('risk_explanation',6), ('nutrition',6), ('combined',11)])
def test_live_requires_confirmation_and_preserves_workflow(resources, monkeypatch, workflow, count):
    calls = []
    @asynccontextmanager
    async def models(config):
        calls.append(config)
        yield dict(orchestrator=ScriptedOrchestratorModel(), risk=ScriptedRiskModel(),
            nutrition=ScriptedNutritionModel(), clinical_review=ScriptedClinicalModel())
    monkeypatch.setattr(live_agents, 'openai_models', models)
    selected = selection(execution_mode='live', workflow=workflow, nutrition_policy='demo')
    preview = service.live_preview(resources, selected, live_config())
    assert Decimal(preview['first_request_reservation_usd']) > 0 and not calls
    with pytest.raises(live_agents.LiveConfigurationError, match='Confirm'):
        asyncio.run(service.execute_analysis(resources, selected, live_config()))
    assert not calls
    result = asyncio.run(service.execute_analysis(resources, selected, live_config(), paid_confirmed=True))
    assert len(calls) == 1
    assert result.response.status == 'completed'
    assert result.response.request_type == workflow
    assert (result.response.nutrition is None) == (workflow == 'risk_explanation')
    assert (result.response.risk_explanation is None) == (workflow == 'nutrition')
    assert result.cost.model_calls == count
    assert calls[0].nutrition_source_policy == 'demo'
    if result.response.nutrition:
        assert result.response.nutrition.route.source_policy == 'demo'
        assert result.response.nutrition.output.exercise_policy_version == 'nutrition-exercise-v1'
        assert next(d for d in result.response.release_decisions if d.component == 'nutrition').exercise_only


def test_live_workflow_override_cannot_bypass_mode_controls():
    with pytest.raises(live_agents.LiveConfigurationError, match='workflow selection'):
        live_agents.prepare_case('risk', 'PG00001_V05', 'gdm', None, live_config(), live_agents.DATA,
            request_type='nutrition')


def test_live_ui_requires_fresh_paid_consent(app, resources, monkeypatch):
    monkeypatch.setattr(service, 'load_settings', live_config)
    calls = []
    @asynccontextmanager
    async def models(config):
        calls.append(True)
        yield dict(orchestrator=ScriptedOrchestratorModel(), risk=ScriptedRiskModel(),
            nutrition=ScriptedNutritionModel(), clinical_review=ScriptedClinicalModel())
    monkeypatch.setattr(live_agents, 'openai_models', models)
    app.run()
    app.radio(key='mode').set_value('live').run()
    assert not calls and not app.exception
    app.button[0].click().run()
    assert not calls and any('Confirm' in e.value for e in app.error)
    app.checkbox(key='paid_confirmation').check()
    app.button[0].click().run()
    assert len(calls) == 1 and not app.exception
    app.run()
    assert len(calls) == 1
    app.button[0].click().run()
    assert len(calls) == 1  # a previously checked form must never authorize a new paid run
    app.checkbox(key='paid_confirmation').check()
    app.button[0].click().run()
    assert len(calls) == 2 and not app.exception


def test_masked_ui_displays_original_status_and_safe_abstention(app, source_tables):
    raw = next(r for r in source_tables['predictions'] if r['prediction_status'] == 'already_diagnosed')
    app.run()
    app.selectbox(key='pregnancy').select(raw['pregnancy_id']).run()
    app.selectbox(key='visit').select(raw['visit_id']).run()
    app.selectbox(key='outcome').select(raw['outcome_name']).run()
    app.selectbox(key='workflow').select('risk_explanation').run()
    assert not app.exception
    assert app.metric[OUTCOMES.index(raw['outcome_name'])].value == 'Not scored'
    assert any('already_diagnosed' in e.value for e in app.info)
    app.button[0].click().run()
    result = app.session_state['analysis_result']
    assert result.risk_explanation.status == 'abstained'
    assert not result.risk_explanation.explanation.contributing_features
    assert not result.clinical_reviews


def test_imputed_raw_values_remain_missing(resources, source_tables):
    raw = next(d for d in source_tables['shap_top5'] if d['used_mock_imputation'] == 'True')
    p = next(p for p in source_tables['predictions'] if p['prediction_id'] == raw['prediction_id'])
    context = resources.repository.get_explanation_context(p['visit_id'], p['prediction_run_id'])
    prediction = next(p for p in context.predictions if p.prediction_id == raw['prediction_id'])
    row = next(r for r in shap_rows(prediction) if r['Feature'] == raw['feature_name'])
    assert row['Recorded value'] == 'Missing' and row['Mock imputation'] is True


def test_browsing_and_fingerprinting_do_not_open_future_labels(monkeypatch):
    real_open = Path.open
    opened = []
    def checked(path, *args, **kwargs):
        opened.append(path.name)
        assert path.name not in ('training_labels.csv', 'scenario_catalog.csv', 'visit_risk_summary.csv')
        return real_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', checked)
    resources = service.load_resources()
    service.source_fingerprint()
    service.longitudinal_contexts(resources, selection())
    assert 'predictions.csv' in opened


@pytest.mark.parametrize('outcome,recommendation_count', [
    ('gdm',2), ('preeclampsia',2), ('emergency_cesarean',1), ('lga_macrosomia',1)])
def test_sidebar_policy_round_trip_through_review_and_release(app, resources, monkeypatch, outcome, recommendation_count):
    """Only mock model inference; observe real tool evidence at the reviewer boundary."""
    from maternal_risk_ai.demo_models import clinical
    from apps.provider_app.components import EXERCISE_NUTRITION_LABEL
    review_packages = []
    class RecordingReview(ScriptedClinicalModel):
        async def get_response(self, *args, **kwargs):
            response = await super().get_response(*args, **kwargs)
            if self.last_payload is not None:
                review_packages.append(self.last_payload)
            return response
    monkeypatch.setattr(clinical, 'ScriptedClinicalModel', RecordingReview)
    protected = [ROOT/'data/knowledge/nutrition.json', ROOT/'data/knowledge/nutrition_demo_manifest.json',
        * (ROOT/'docs').glob('*Nutrition_Reference.docx'),
        live_agents.DATA/'predictions.csv', live_agents.DATA/'shap_top5.csv']
    before = {path: path.read_bytes() for path in protected}
    predictions = service.selected_context(resources, selection()).predictions
    app.run()
    assert app.sidebar.selectbox[0].key == 'source_policy'
    assert app.selectbox(key='source_policy').options == ['Strict — Approved Sources Only', 'Demo — Exercise Only']
    app.selectbox(key='outcome').select(outcome).run()
    assert app.radio(key='mode').value == 'offline'
    assert app.selectbox(key='source_policy').value == 'strict'
    app.button[0].click().run()
    strict = app.session_state['analysis_result']
    assert strict.nutrition.output.source_policy == 'strict'
    assert strict.nutrition.output.exercise_policy_version is None
    assert strict.nutrition.output.abstention_reason == 'unapproved_reference'

    app.selectbox(key='source_policy').select('demo').run()
    assert 'analysis_result' not in app.session_state
    assert any('Effective nutrition source policy: demo' in c.value for c in app.caption)
    app.button[0].click().run()
    assert not app.exception
    result = app.session_state['analysis_result']
    assert result.status == 'completed'
    nutrition = result.nutrition
    assert nutrition.route.source_policy == nutrition.output.source_policy == 'demo'
    assert nutrition.route.exercise_policy_version == nutrition.output.exercise_policy_version == 'nutrition-exercise-v1'
    assert nutrition.route.approval_status == 'unapproved'
    assert nutrition.output.recommendations == nutrition.route.recommendations
    assert len(nutrition.output.recommendations) == recommendation_count
    original_source, _ = resources.knowledge.select(outcome)
    original_recommendations = {r.recommendation_id:r for r in original_source.recommendations}
    assert nutrition.output.source_version == original_source.source_version
    for item in nutrition.output.recommendations:
        original = original_recommendations[item.recommendation_id]
        assert item.text == original.text and item.citation_ids == original.citation_ids
    assert all(c in original_source.citations for c in nutrition.output.citations)
    assert nutrition.output.citations == nutrition.route.citations
    assert all(c.verification_status == 'unverified' for c in nutrition.output.citations)
    assert nutrition.output.conditions_requiring_provider_review == nutrition.route.review_conditions
    assert 'exercise_only_not_clinically_validated' in nutrition.output.missing_evidence_warnings
    assert 'citations_externally_unverified' in nutrition.output.missing_evidence_warnings
    review = next(r for r in result.clinical_reviews if r.review.reviewed_component == 'nutrition')
    assert review.review.status == 'passed' and review.execution.application_validation_checked
    package = next(p for p in review_packages if p['component'] == 'nutrition')
    assert package['source_policy'] == package['nutrition_reference']['source_policy'] == 'demo'
    assert all(package['checks'].values())
    decision = next(d for d in result.release_decisions if d.component == 'nutrition')
    assert decision.released and decision.exercise_only
    assert any(EXERCISE_NUTRITION_LABEL == w.value for w in app.warning)
    assert any('Effective source policy: demo · Exercise version: nutrition-exercise-v1' in c.value for c in app.caption)

    app.selectbox(key='source_policy').select('strict').run()
    assert 'analysis_result' not in app.session_state
    assert not any('Exercise version: nutrition-exercise-v1' in c.value for c in app.caption)
    app.button[0].click().run()
    assert app.session_state['analysis_result'].nutrition.output.abstention_reason == 'unapproved_reference'
    assert service.selected_context(resources, selection()).predictions == predictions
    assert result.authoritative_prediction == predictions[OUTCOMES.index(outcome)]
    assert resources.knowledge.source_policy == 'strict'  # request copies never mutate the cached repository
    assert {path: path.read_bytes() for path in protected} == before


def test_ui_strict_default_even_when_environment_enables_demo(app, monkeypatch):
    monkeypatch.setattr(service, 'load_settings', lambda: Settings(
        _env_file=None, app_env='local', nutrition_source_policy='demo'))
    app.run()
    assert not app.exception
    assert app.selectbox(key='source_policy').value == 'strict'
    app.selectbox(key='source_policy').select('demo').run()
    assert app.selectbox(key='source_policy').value == 'demo'
    app.run()
    assert app.selectbox(key='source_policy').value == 'demo'


def test_ui_production_discards_previous_demo_and_stale_results(app, monkeypatch):
    app.run()
    app.selectbox(key='source_policy').select('demo').run()
    app.button[0].click().run()
    assert app.session_state['analysis_result'].nutrition.output.source_policy == 'demo'
    monkeypatch.setattr(service, 'load_settings', lambda: Settings(_env_file=None, app_env='production'))
    app.run()
    assert not app.exception
    assert len(app.selectbox(key='source_policy').options) == 1
    assert app.selectbox(key='source_policy').value == 'strict'
    assert 'analysis_result' not in app.session_state
    with pytest.raises(ValueError, match='Nutrition demo requires'):
        asyncio.run(service.execute_analysis(resources=None, selection=selection(nutrition_policy='demo'),
            base=Settings(_env_file=None, app_env='production')))


@pytest.mark.parametrize('visit_id', [f'{p}_{v}' for p in SHOWCASE_PREGNANCIES for v in SHOWCASE_STAGES])
@pytest.mark.parametrize('outcome', OUTCOMES)
def test_showcase_cases_complete_with_actual_offline_workflow(resources, visit_id, outcome):
    selected = selection(pregnancy_id=visit_id.split('_')[0], visit_id=visit_id,
        prediction_run_id=f'RUN_{visit_id}', selected_outcome=outcome, nutrition_policy='demo')
    context = service.selected_context(resources, selected)
    result = asyncio.run(service.execute_analysis(resources, selected, Settings(_env_file=None, app_env='local')))
    assert result.status == 'completed', result.execution.failure_codes
    assert result.risk_explanation.status == 'explained'
    assert result.nutrition.output.recommendations
    assert result.nutrition.output.source_policy == 'demo'
    assert all(r.review and r.review.status == 'passed' for r in result.clinical_reviews)
    assert all(d.released for d in result.release_decisions)
    assert result.authoritative_prediction == next(p for p in context.predictions if p.outcome_name == outcome)


def test_showcase_catalog_and_authorized_live_preflight(resources, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Showcase preflight must not create an API client')
    monkeypatch.setattr(live_agents, 'openai_models', forbidden)
    visits = showcase_visits(resources.repository)
    assert len(visits) == 15 and len({v.pregnancy_id for v in visits}) == 5
    allowed = tuple(v.visit_id for p in SHOWCASE_PREGNANCIES for v in resources.repository.list_visits(p) if v.runs)
    assert len(allowed) == 30
    config = live_config(live_allowed_visit_ids=allowed)
    for v in visits:
        prepared = live_agents.prepare_case('orchestrator', v.visit_id, 'gdm', v.runs[-1].prediction_run_id,
            config, live_agents.DATA, request_type='combined')
        assert prepared[-1].gestational_age_weeks == v.gestational_age_weeks
    # Broadening the chosen cohort does not turn unknown visits into valid evidence.
    with pytest.raises(live_agents.LiveConfigurationError, match='LIVE_ALLOWED_VISIT_IDS'):
        live_agents.prepare_case('orchestrator', 'unknown', 'gdm', None, config, live_agents.DATA)


def test_showcase_selector_updates_case_and_invalidates_output(app):
    app.run()
    assert len(app.selectbox(key='showcase_visit').options) == 16
    app.selectbox(key='source_policy').select('demo').run()
    app.button[0].click().run()
    assert app.session_state['analysis_result'].status == 'completed'
    app.selectbox(key='showcase_visit').select('PG00008_V10').run()
    assert not app.exception
    assert app.selectbox(key='pregnancy').value == 'PG00008'
    assert app.selectbox(key='visit').value == 'PG00008_V10'
    assert app.selectbox(key='prediction_run').value == 'RUN_PG00008_V10'
    assert 'analysis_result' not in app.session_state
    app.button[0].click().run()
    assert app.session_state['analysis_result'].status == 'completed'
    app.selectbox(key='visit').select('PG00008_V05').run()
    assert app.selectbox(key='showcase_visit').value is None
    assert 'analysis_result' not in app.session_state
