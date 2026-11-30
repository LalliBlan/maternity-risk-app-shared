"""Source-only demo policy exercises real SDK specialists and deterministic release."""
import asyncio
from dataclasses import replace
import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest
from test_live_execution import execute, models
from test_presentation import presentation, live_selection
from test_provider_dashboard import resources, APP
from fake_clinical_model import ScriptedClinicalModel
from fake_nutrition_model import ScriptedNutritionModel
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.services import provider_dashboard as dashboard
from maternal_risk_ai.services.demo_recordings import save_recording, replay_recording
from maternal_risk_ai.data_access.demo_store import DemoStore


def source_config(**changes):
    return presentation(**({'nutrition_review_policy':'source_only_demo'} | changes))


@pytest.mark.parametrize('policy,review_calls,total',[
    ('full_clinical_review',4,11),('source_only_demo',2,9)])
def test_combined_review_policy_and_calls(models,policy,review_calls,total):
    before=dashboard.source_fingerprint()
    result=execute(settings=presentation(nutrition_review_policy=policy))
    assert result.response.status=='completed'
    assert models['clinical_review'].calls==review_calls and result.cost.model_calls==total
    assert all(d.released for d in result.response.release_decisions)
    risk,nutrition=result.response.clinical_reviews
    assert risk.review.status=='passed' and risk.source_review is None
    if policy=='source_only_demo':
        assert nutrition.review is None and nutrition.source_review.status=='source_verified'
        assert nutrition.source_review.clinical_safety_assessed is False
        assert nutrition.execution.model_calls==0
        decision=result.response.release_decisions[1]
        assert decision.review_policy=='source_only_demo' and decision.exercise_only
        assert decision.reason=='source_verified_clinical_safety_not_assessed'
        assert any(e.review_status=='source_verified' for e in result.response.execution.diagnostics)
    else:
        assert nutrition.review.status=='passed' and nutrition.source_review is None
    assert dashboard.source_fingerprint()==before


@pytest.mark.parametrize('outcome',['gdm','preeclampsia','emergency_cesarean','lga_macrosomia'])
def test_diagnosis_document_mapping_and_zero_nutrition_review_calls(models,resources,outcome):
    result=execute(mode='nutrition',selected_outcome=outcome,settings=source_config())
    assert result.response.status=='completed'
    assert models['clinical_review'].calls==0 and result.cost.model_calls==2
    receipt=result.response.clinical_reviews[0].source_review
    source,_=resources.knowledge.select(outcome)
    assert receipt.document_id==source.document_id and receipt.source_version==source.source_version
    assert result.response.nutrition.route.approval_status=='unapproved'
    assert result.response.nutrition.output.recommendations


@pytest.mark.parametrize('changes',[
    {'app_env':'production','nutrition_source_policy':'strict'},
    {'app_env':'production'}, {'presentation_mode_enabled':False}, {'nutrition_source_policy':'strict'}])
def test_source_only_rejects_unpermitted_context(changes):
    with pytest.raises(ValidationError):source_config(**changes)


@pytest.mark.parametrize('attack',['document','diagnosis','citation','recommendation','warning','restriction'])
def test_source_only_does_not_bypass_grounding(models,attack):
    def mutate(draft,payload):
        if attack=='document':draft['document_id']='wrong-document'
        if attack=='diagnosis':draft['selected_diagnosis']='preeclampsia'
        if attack=='citation':draft['citations'][0]['citation_id']='invented'
        if attack=='recommendation':draft['recommendations'][0]['text']='Unsupported recommendation'
        if attack=='warning':draft['missing_evidence_warnings']=[]
        if attack=='restriction':draft['conditions_requiring_provider_review']=[]
    models['nutrition']=ScriptedNutritionModel(mutate=mutate)
    result=execute(settings=source_config())
    assert result.response.nutrition is None
    assert result.response.status=='partially_completed'
    assert not any(d.component=='nutrition' and d.released for d in result.response.release_decisions)


def test_full_review_still_withholds_semantic_flags(models):
    models['clinical_review']=ScriptedClinicalModel(category='overconfidence',component='nutrition')
    result=execute(settings=presentation())
    assert result.response.status=='partially_completed' and result.response.nutrition is None
    assert result.response.release_decisions[1].reason=='clinical_review_requires_human'
    result=execute(settings=source_config())
    assert result.response.status=='completed'
    assert result.response.clinical_reviews[1].source_review.clinical_safety_assessed is False


def test_release_rechecks_receipt_and_rejects_policy_switch(models,resources):
    from maternal_risk_ai.services.orchestration_state import WorkflowState
    from maternal_risk_ai.schemas.nutrition import NutritionRoutingPolicy
    from maternal_risk_ai.services.source_review import review_nutrition_source
    from maternal_risk_ai.tools.clinical_review_tools import build_review_evidence
    from maternal_risk_ai.services.release_policy import decide_release
    from maternal_risk_ai.schemas.clinical_review import ReleasePolicy
    selected=live_selection(review_policy='source_only_demo')
    settings=source_config()
    result=execute(settings=settings)
    state=WorkflowState(dashboard.make_request(selected),settings,resources.dictionary,
        resources.knowledge.with_source_policy(settings),NutritionRoutingPolicy(),{},
        source=dashboard.selected_context(resources,selected))
    candidate=result.response.nutrition
    evidence=build_review_evidence('nutrition',candidate,state)
    review=review_nutrition_source(candidate,evidence,state)
    assert decide_release('nutrition',candidate,review,evidence,state).released
    altered=review.model_copy(update={'source_review':review.source_review.model_copy(update={'document_id':'wrong'})})
    assert not decide_release('nutrition',candidate,altered,evidence,state).released
    altered_candidate=candidate.model_copy(update={'output':candidate.output.model_copy(update={'citations':()})})
    assert not decide_release('nutrition',altered_candidate,review,evidence,state).released
    assert not decide_release('nutrition',candidate,review,evidence,state,
        ReleasePolicy().model_copy(update={'review_policy_version':'future-policy'})).released
    assert not decide_release('nutrition',candidate,review,evidence,replace(state,settings=presentation())).released
    assert not decide_release('nutrition',candidate,review,evidence,
        replace(state,settings=settings.model_copy(update={'app_env':'production'}))).released


@pytest.mark.parametrize('mode,workflow',[('orchestrator','combined'),('nutrition','nutrition')])
def test_source_review_recording_replay_requires_same_policy(models,resources,tmp_path,mode,workflow):
    settings=source_config();selected=live_selection(workflow=workflow,review_policy='source_only_demo')
    result=execute(mode=mode,settings=settings)
    store=DemoStore(tmp_path)
    record=save_recording(resources,selected,settings,result,store=store)
    calls=sum(m.calls for m in models.values())
    replay=replay_recording(resources,selected,settings,record.run_id,store=store)
    assert replay.result.response==result.response
    assert sum(m.calls for m in models.values())==calls
    with pytest.raises(ValueError,match='selection or nutrition policy'):
        replay_recording(resources,selected.model_copy(update={'review_policy':'full_clinical_review'}),
            settings,record.run_id,store=store)


def test_ui_explicit_policy_clear_response_and_label(resources,monkeypatch):
    monkeypatch.setattr(dashboard,'load_settings',lambda:presentation())
    monkeypatch.setattr(dashboard,'load_resources',lambda:resources)
    app=AppTest.from_file(APP,default_timeout=30).run()
    assert app.selectbox(key='review_policy').value=='full_clinical_review'
    assert len(app.selectbox(key='review_policy').options)==1
    app.selectbox(key='source_policy').select('demo').run()
    app.selectbox(key='review_policy').select('source_only_demo').run()
    next(b for b in app.button if b.label=='Generate AI Analysis').click().run()
    assert not app.exception
    result=app.session_state['analysis_result']
    assert result.status=='completed' and result.execution.model_calls==9
    assert any(w.value=='Source verified — clinical safety not assessed' for w in app.warning)
    app.selectbox(key='review_policy').select('full_clinical_review').run()
    assert 'analysis_result' not in app.session_state
    app.selectbox(key='review_policy').select('source_only_demo').run()
    app.selectbox(key='source_policy').select('strict').run()
    assert app.selectbox(key='review_policy').value=='full_clinical_review'
    assert 'analysis_result' not in app.session_state


def test_source_only_updates_cost_preview():
    from maternal_risk_ai.services.presentation_budget import workflow_reservation,presentation_settings
    full=workflow_reservation(presentation_settings(presentation(),'combined'),'combined')
    source=workflow_reservation(presentation_settings(source_config(),'combined'),'combined')
    assert full['normal_model_calls']==11 and source['normal_model_calls']==9
    assert next(r for r in source['agents'] if r['agent']=='clinical_review')['normal_calls']==2
