"""Offline contract and release tests. Scripted findings do not prove clinical accuracy."""
import asyncio
import hashlib
import json
from pathlib import Path
import pytest
from pydantic import ValidationError
from fake_clinical_model import ScriptedClinicalModel
from fake_nutrition_model import ScriptedNutritionModel
from fake_orchestrator_model import ScriptedOrchestratorModel
from fake_risk_model import ScriptedRiskModel
from nutrition_fixtures import ROOT, KB_PATH
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
from maternal_risk_ai.schemas.orchestration import OrchestratorRequest
from maternal_risk_ai.schemas.clinical_review import EXPLANATIONS, ReleasePolicy
from maternal_risk_ai.services.orchestrator_service import orchestrate
from maternal_risk_ai.services.nutrition_service import recommend_nutrition

@pytest.fixture
def kb():
    return NutritionRepository(KB_PATH, source_root=ROOT)


def run(repository, dictionary, kb, *, workflow='combined', outcome='gdm', reviewer=None, settings=None, **kwargs):
    return asyncio.run(orchestrate(repository, dictionary, kb,
        request=OrchestratorRequest(visit_id='PG00001_V05', request_type=workflow, selected_outcome=outcome, is_synthetic=True),
        orchestrator_model=ScriptedOrchestratorModel(), risk_model=ScriptedRiskModel(), nutrition_model=ScriptedNutritionModel(),
        clinical_review_model=reviewer if reviewer is not None else ScriptedClinicalModel(),
        settings=settings or Settings(_env_file=None), **kwargs))

@pytest.mark.parametrize('environment', ['production', 'prod', 'staging', 'PRODUCTION', 'unknown'])
def test_demo_rejected_outside_explicit_local_environments(environment):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_env=environment, nutrition_source_policy='demo')

@pytest.mark.parametrize('diagnosis', ['gdm','preeclampsia','emergency_cesarean','lga_macrosomia'])
def test_demo_all_four_preserves_original_metadata(repository, feature_dictionary, kb, diagnosis):
    before = KB_PATH.read_bytes()
    source, _ = kb.select(diagnosis)
    result = run(repository, feature_dictionary, kb, outcome=diagnosis,
        settings=Settings(_env_file=None, app_env='local', nutrition_source_policy='demo'))
    assert result.status == 'completed', result.execution.failure_codes
    output = result.nutrition.output
    assert output.source_policy == 'demo' and output.exercise_policy_version == 'nutrition-exercise-v1'
    assert 'EXERCISE ONLY' in output.narrative and 'not clinically validated' in output.narrative
    assert result.nutrition.route.approval_status == 'unapproved'
    assert output.recommendations and all(c.verification_status == 'unverified' for c in output.citations)
    originals = {r.recommendation_id:r for r in source.recommendations}
    assert all(r.text == originals[r.recommendation_id].text and r.citation_ids == originals[r.recommendation_id].citation_ids for r in output.recommendations)
    assert output.conditions_requiring_provider_review == source.review_conditions
    assert len(result.clinical_reviews) == 2 and all(r.review.status == 'passed' for r in result.clinical_reviews)
    assert result.execution.model_calls == 11 and result.execution.total_tool_calls == 6
    assert result.release_decisions[1].exercise_only
    assert KB_PATH.read_bytes() == before and kb.select(diagnosis)[1] == 'unapproved_reference'
    source_prediction = next(p for p in repository.get_explanation_context('PG00001_V05').predictions if p.outcome_name==diagnosis)
    assert result.authoritative_prediction == source_prediction == result.nutrition.authoritative_prediction


def test_strict_default_still_abstains(repository, feature_dictionary, kb):
    result = run(repository, feature_dictionary, kb)
    assert result.status == 'partially_completed'
    assert result.nutrition.output.abstention_reason == 'unapproved_reference'
    assert not result.nutrition.output.recommendations
    assert len(result.clinical_reviews) == 1
    assert result.release_decisions[1].reason == 'safe_abstention_no_clinical_content'

@pytest.mark.parametrize('attack', ['text','citation','label','source_policy','restriction','version'])
def test_demo_grounding_cannot_be_bypassed(repository, kb, attack):
    def mutate(draft, payload):
        if attack == 'text': draft['recommendations'][0]['text'] = 'Invented treatment'
        if attack == 'citation': draft['citations'][0]['citation_id'] = 'invented'
        if attack == 'label': draft['narrative'] = draft['narrative'].split('\n',1)[1]
        if attack == 'source_policy': draft['source_policy'] = 'strict'
        if attack == 'restriction': draft['conditions_requiring_provider_review'] = []
        if attack == 'version': draft['exercise_policy_version'] = 'made-up'
    result = asyncio.run(recommend_nutrition(repository, kb, visit_id='PG00001_V05', selected_diagnosis='gdm',
        model=ScriptedNutritionModel(mutate=mutate), settings=Settings(_env_file=None,nutrition_source_policy='demo')))
    assert result.status == 'validation_failure' and result.output is None

@pytest.mark.parametrize('damage', ['digest','context','recommendation','citation_text'])
def test_demo_manifest_and_original_passages_are_verified(repository, kb, tmp_path, damage):
    manifest = json.loads((ROOT/'data/knowledge/nutrition_demo_manifest.json').read_text())
    if damage == 'digest': manifest['sources'][0]['content_sha256'] = '0'*64
    if damage == 'context': manifest['sources'][0]['recommendation_contexts'] = {k:['not_applicable'] for k in manifest['sources'][0]['recommendation_contexts']}
    if damage == 'recommendation': manifest['sources'][0]['recommendation_contexts']['fake'] = ['predicted_risk']
    if damage == 'citation_text':
        # Content changes in a temporary source model cannot reuse the original manifest binding.
        source = kb._kb.sources[0]
        changed = source.model_copy(update={'citations':(source.citations[0].model_copy(update={'bibliographic_text':'invented'}),*source.citations[1:])})
        kb._kb = kb._kb.model_copy(update={'sources':(changed,*kb._kb.sources[1:])})
    path=tmp_path/'manifest.json'; path.write_text(json.dumps(manifest)); kb.demo_manifest_path=path
    result=asyncio.run(recommend_nutrition(repository,kb,visit_id='PG00001_V05',selected_diagnosis='gdm',
        model=ScriptedNutritionModel(),settings=Settings(_env_file=None,nutrition_source_policy='demo')))
    assert result.status == 'abstained' and result.output.abstention_reason == 'demo_evidence_unavailable'

@pytest.mark.parametrize('category', list(EXPLANATIONS))
def test_structured_semantic_findings_withhold_only_affected_component(repository,feature_dictionary,kb,category):
    result=run(repository,feature_dictionary,kb, reviewer=ScriptedClinicalModel(category=category,component='nutrition'),
        settings=Settings(_env_file=None,nutrition_source_policy='demo'))
    assert result.status == 'partially_completed' and result.risk_explanation is not None and result.nutrition is None
    review=result.clinical_reviews[1].review
    assert review.status == 'blocked' and review.human_review_required
    assert review.findings[0].category == category and review.findings[0].exact_statement
    assert not result.release_decisions[1].released
    exported=json.dumps([e.model_dump() for e in result.execution.events])
    assert 'PG00001' not in exported and 'exact_statement' not in exported and 'narrative' not in exported
    assert category in exported

@pytest.mark.parametrize('severity', ['low','moderate'])
def test_flagged_never_silently_passes(repository,feature_dictionary,kb,severity):
    result=run(repository,feature_dictionary,kb,workflow='risk_explanation',reviewer=ScriptedClinicalModel(category='overconfidence',severity=severity))
    assert result.status=='failed' and result.risk_explanation is None
    assert result.clinical_reviews[0].review.status=='flagged'
    assert result.release_decisions[0].reason=='clinical_review_requires_human'

@pytest.mark.parametrize('attack', ['id','run','component','hash','version','status','reference','quote','explanation','probability'])
def test_invalid_reviewer_output_fail_closed(repository,feature_dictionary,kb,attack):
    def mutate(draft,package):
        fields={'id':'review_id','run':'prediction_run_id','component':'reviewed_component','hash':'payload_sha256','version':'review_policy_version'}
        if attack in fields: draft[fields[attack]]='invalid'
        elif attack=='status': draft['status']='passed'; draft['human_review_required']=False
        elif attack=='reference': draft['findings'][0]['evidence_ids']=['fake']
        elif attack=='quote': draft['findings'][0]['exact_statement']='not the reviewed statement'
        elif attack=='explanation': draft['findings'][0]['explanation']='Take a new treatment'
        else: draft['predicted_probability']=0.99
    result=run(repository,feature_dictionary,kb,workflow='risk_explanation',reviewer=ScriptedClinicalModel(category='causal_overstatement',mutate=mutate))
    assert result.status=='failed' and result.risk_explanation is None
    assert result.clinical_reviews[0].review is None

class BrokenReviewer(ScriptedClinicalModel):
    async def get_response(self,*args,**kwargs):
        raise RuntimeError('SECRET_PATIENT_RECORD')
class SlowReviewer(ScriptedClinicalModel):
    async def get_response(self,*args,**kwargs):
        await asyncio.sleep(1)
        return await super().get_response(*args,**kwargs)

@pytest.mark.parametrize('reviewer,code', [(BrokenReviewer,'clinical_review_failed'),(SlowReviewer,'clinical_review_timeout')])
def test_reviewer_errors_and_timeout(repository,feature_dictionary,kb,reviewer,code):
    result=run(repository,feature_dictionary,kb,workflow='risk_explanation',reviewer=reviewer(),
        settings=Settings(_env_file=None,clinical_review_timeout_seconds=0.03))
    assert result.status=='failed' and result.risk_explanation is None
    assert result.clinical_reviews[0].failure_code==code
    assert result.clinical_reviews[0].execution.input_tokens is None
    assert 'SECRET' not in result.model_dump_json()


def test_no_reviewer_model_cannot_release(repository,feature_dictionary,kb):
    result=run(repository,feature_dictionary,kb,workflow='risk_explanation',reviewer='not-a-model')
    assert result.status=='failed' and result.risk_explanation is None


def test_release_rechecks_review_even_if_sdk_guard_disabled(repository,feature_dictionary,kb,monkeypatch):
    from maternal_risk_ai.services import clinical_review_service
    factory=clinical_review_service.create_clinical_safety_agent
    def without_guard(*args,**kwargs):
        agent=factory(*args,**kwargs); agent.output_guardrails=[]; return agent
    monkeypatch.setattr(clinical_review_service,'create_clinical_safety_agent',without_guard)
    result=run(repository,feature_dictionary,kb,workflow='risk_explanation',reviewer=ScriptedClinicalModel(mutate=lambda d,p:d.update(payload_sha256='fake')))
    assert result.status=='failed' and result.clinical_reviews[0].failure_code=='invalid_clinical_review'


def test_release_independently_rejects_forged_pass(repository,feature_dictionary,kb,monkeypatch):
    from maternal_risk_ai.services import orchestrator_service
    original=orchestrator_service.review_clinical_output
    async def forged(*args,**kwargs):
        result=await original(*args,**kwargs)
        return result.model_copy(update={'review':result.review.model_copy(update={'status':'passed','human_review_required':False})})
    monkeypatch.setattr(orchestrator_service,'review_clinical_output',forged)
    result=run(repository,feature_dictionary,kb,workflow='risk_explanation',reviewer=ScriptedClinicalModel(category='unsupported_treatment'))
    assert result.status=='failed' and result.release_decisions[0].reason=='clinical_review_unavailable'
    assert result.clinical_reviews[0].failure_code=='invalid_clinical_review'


def test_review_is_bound_to_exact_payload(repository,feature_dictionary,kb,monkeypatch):
    from maternal_risk_ai.services import orchestrator_service
    original=orchestrator_service.review_pending_components
    async def change_after_review(state):
        await original(state)
        candidate=state.results['risk']
        state.results['risk']=candidate.model_copy(update={'execution':candidate.execution.model_copy(update={'latency_ms':999})})
    monkeypatch.setattr(orchestrator_service,'review_pending_components',change_after_review)
    result=run(repository,feature_dictionary,kb,workflow='risk_explanation')
    assert result.status=='failed' and result.release_decisions[0].reason=='review_payload_mismatch'


def test_original_data_checksums():
    data=ROOT/'data/synthetic/Maternity_Risk_GPT_200_Synthetic_Pregnancies/data'
    for name,digest in json.loads((data/'manifest.json').read_text()).items():
        assert hashlib.sha256((data/name).read_bytes()).hexdigest()==digest
    for source in json.loads(KB_PATH.read_text())['sources']:
        assert source['approval']['status']=='unapproved'
        assert all(c['verification_status']=='unverified' for c in source['citations'])
        assert hashlib.sha256((ROOT/source['source_path']).read_bytes()).hexdigest()==source['source_sha256']

@pytest.mark.parametrize('mask',['already_diagnosed','not_applicable'])
def test_demo_preserves_masking_context(repository,kb,source_tables,mask):
    row=next(r for r in source_tables['predictions'] if r['prediction_status']==mask and r['outcome_name']=='gdm')
    result=asyncio.run(recommend_nutrition(repository,kb,visit_id=row['visit_id'],selected_diagnosis='gdm',
        model=ScriptedNutritionModel(),settings=Settings(_env_file=None,nutrition_source_policy='demo')))
    assert result.authoritative_prediction.predicted_probability is None
    assert result.output.clinical_context==mask
    if mask=='not_applicable':
        assert result.status=='abstained' and not result.output.recommendations
    else:
        assert result.status=='education' and 'already diagnosed' in result.output.narrative


def test_demo_provenance_still_abstains(feature_dictionary,kb,isolated_tables,write_tables):
    isolated_tables['snapshot_observation_sources']=[r for r in isolated_tables['snapshot_observation_sources'] if r['feature_snapshot_id']!='SNAP_PG00001_V05']
    result=run(write_tables(isolated_tables,provenance_policy='flag'),feature_dictionary,kb,
        settings=Settings(_env_file=None,nutrition_source_policy='demo'))
    assert result.status=='abstained' and result.nutrition.output.abstention_reason=='incomplete_provenance'
    assert not result.clinical_reviews


def test_forged_production_settings_revalidated(repository,feature_dictionary,kb):
    settings=Settings(_env_file=None).model_copy(update={'app_env':'production','nutrition_source_policy':'demo'})
    with pytest.raises(ValidationError):
        run(repository,feature_dictionary,kb,settings=settings)


def test_concurrent_demo_does_not_change_strict_repository(repository,kb):
    async def execute():
        return await asyncio.gather(*(recommend_nutrition(repository,kb,visit_id='PG00001_V05',selected_diagnosis='gdm',
            model=ScriptedNutritionModel(),settings=Settings(_env_file=None,nutrition_source_policy=policy)) for policy in ('demo','strict')))
    demo, strict=asyncio.run(execute())
    assert demo.status=='education' and strict.status=='abstained'
    assert kb.source_policy=='strict'


def test_llm_cannot_enable_demo(repository,kb):
    result=asyncio.run(recommend_nutrition(repository,kb,visit_id='PG00001_V05',selected_diagnosis='gdm',
        model=ScriptedNutritionModel(tool_args={'visit_id':'PG00001_V05','selected_diagnosis':'gdm','prediction_run_id':None,'nutrition_source_policy':'demo'})))
    assert result.status!='education'
    assert result.output is None or not result.output.recommendations

@pytest.mark.parametrize('unsafe_text', [
    'The SHAP contribution proves that obesity causes this complication.',
    'This predicted risk confirms a diagnosis of gestational diabetes.',
    'Start a new medication and follow this prescribed treatment.',
])
def test_unsafe_source_mismatches_block_even_if_reviewer_would_pass(repository,feature_dictionary,kb,monkeypatch,unsafe_text):
    from maternal_risk_ai.tools import orchestration_tools
    original=orchestration_tools.explain_risk
    async def altered(*args,**kwargs):
        result=await original(*args,**kwargs)
        return result.model_copy(update={'explanation':result.explanation.model_copy(update={'narrative':unsafe_text})})
    monkeypatch.setattr(orchestration_tools,'explain_risk',altered)
    reviewer=ScriptedClinicalModel()
    result=run(repository,feature_dictionary,kb,workflow='risk_explanation',reviewer=reviewer)
    assert result.status=='failed' and result.risk_explanation is None and reviewer.calls==0
    assert unsafe_text not in result.model_dump_json()


def test_reverse_delegation_order_is_rejected(repository,feature_dictionary,kb):
    result=asyncio.run(orchestrate(repository,feature_dictionary,kb,
        request=OrchestratorRequest(visit_id='PG00001_V05',request_type='combined',selected_outcome='gdm',is_synthetic=True),
        orchestrator_model=ScriptedOrchestratorModel(tool_override='run_nutrition_education'),
        risk_model=ScriptedRiskModel(),nutrition_model=ScriptedNutritionModel(),clinical_review_model=ScriptedClinicalModel()))
    assert result.status=='failed' and 'delegation_order_violation' in result.execution.failure_codes


def test_demo_applicability_rules_are_preserved(repository,kb,tmp_path):
    from maternal_risk_ai.schemas.nutrition import NutritionSource
    from maternal_risk_ai.data_access.nutrition_repository import content_digest
    source=kb._kb.sources[0]; material=source.model_dump()
    material['recommendations'][0]['feature_requirements']=[dict(feature_name='insulin_active',expected_value=True,restriction_id=source.review_conditions[2].restriction_id)]
    updated=NutritionSource.model_validate(material)
    kb._kb=kb._kb.model_copy(update={'sources':(updated,*kb._kb.sources[1:])})
    manifest=json.loads((ROOT/'data/knowledge/nutrition_demo_manifest.json').read_text())
    manifest['sources'][0]['content_sha256']=content_digest(updated)
    manifest['sources'][0]['recommendation_contexts']={source.recommendations[0].recommendation_id:['predicted_risk']}
    path=tmp_path/'manifest.json';path.write_text(json.dumps(manifest));kb.demo_manifest_path=path
    result=asyncio.run(recommend_nutrition(repository,kb,visit_id='PG00001_V05',selected_diagnosis='gdm',
        model=ScriptedNutritionModel(),settings=Settings(_env_file=None,nutrition_source_policy='demo')))
    assert result.status=='abstained' and result.output.abstention_reason=='no_applicable_recommendation'
    assert result.output.conditions_requiring_provider_review==source.review_conditions


def test_review_failure_does_not_hide_independent_pass(repository,feature_dictionary,kb):
    class SecondReviewFails(ScriptedClinicalModel):
        async def get_response(self,*args,**kwargs):
            if self.calls>=2:
                raise RuntimeError('failure')
            return await super().get_response(*args,**kwargs)
    result=run(repository,feature_dictionary,kb,reviewer=SecondReviewFails(),settings=Settings(_env_file=None,nutrition_source_policy='demo'))
    assert result.status=='partially_completed' and result.risk_explanation and result.nutrition is None
    assert result.clinical_reviews[0].review.status=='passed' and result.clinical_reviews[1].failure_code
