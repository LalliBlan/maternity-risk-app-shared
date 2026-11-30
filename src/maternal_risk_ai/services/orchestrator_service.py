"""Bounded SDK workflow execution and deterministic provider response assembly."""
import asyncio
import json
from time import perf_counter

from agents import MaxTurnsExceeded, Model, ModelBehaviorError, OutputGuardrailTripwireTriggered, RunConfig, Runner

from maternal_risk_ai.guardrails.clinical_safety_validation import validate_clinical_review
from maternal_risk_ai.schemas.clinical_review import ClinicalReviewResult, ReleaseDecision, ReleasePolicy
from maternal_risk_ai.schemas.agent_output import ExecutionMetadata
from maternal_risk_ai.services.clinical_review_service import review_clinical_output
from maternal_risk_ai.services.release_policy import decide_release
from maternal_risk_ai.tools.clinical_review_tools import build_review_evidence
from maternal_risk_ai.agents.orchestrator import create_orchestrator_agent
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.data_access.feature_dictionary import FeatureDictionary
from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
from maternal_risk_ai.data_access.repository import ExplanationRepository
from maternal_risk_ai.guardrails.orchestration_validation import validate_receipt, validate_specialist
from maternal_risk_ai.guardrails.prediction_integrity import assert_prediction_unchanged
from maternal_risk_ai.schemas.explanation_context import ExplanationContext
from maternal_risk_ai.schemas.nutrition import NutritionRoutingPolicy
from maternal_risk_ai.schemas.orchestration import (
    ComponentExecution, NutritionEvidenceReference, OrchestratorRequest, OrchestratorResponse,
    WorkflowExecution, requested_components,
)
from maternal_risk_ai.services.orchestration_budget import BudgetedModel, DELEGATION_TOOLS
from maternal_risk_ai.services.orchestration_state import WorkflowBoundaryError, WorkflowState
from maternal_risk_ai.services.diagnostics import observed_workflow, observed_agent, record_error, record, review_component


def assemble_response(state: WorkflowState) -> OrchestratorResponse:
    """Last application boundary: repeat grounding/approval checks before release."""
    for component, candidate in tuple(state.results.items()):
        try:
            state.results[component] = validate_specialist(component, candidate, state)
            if candidate.status == 'abstained':
                state.release_decisions[component] = ReleaseDecision(component=component, released=True,
                    reason='safe_abstention_no_clinical_content', policy_version='release-v1')
            else:
                evidence = state.review_evidence.get(component)
                decision = (decide_release(component, candidate, state.reviews.get(component), evidence, state, state.release_policy)
                    if evidence is not None else ReleaseDecision(component=component, released=False,
                        reason='clinical_review_unavailable', policy_version='release-v1'))
                if decision.reason == 'invalid_clinical_review':
                    state.reviews[component] = ClinicalReviewResult(review=None, failure_code='invalid_clinical_review',
                        execution=ExecutionMetadata(failure_codes=('invalid_clinical_review',)))
                state.release_decisions[component] = decision
                state.event(agent='clinical_review', phase='release', reviewed_component=component, guardrail_passed=decision.released, status='completed' if decision.released else 'failed',
                    failure_codes=() if decision.released else (decision.reason,))
                if not decision.released:
                    state.results.pop(component)
                    state.statuses[component] = ComponentExecution(agent=component, status='failed', failure_codes=(decision.reason,))
        except WorkflowBoundaryError:
            state.results.pop(component)
            state.statuses[component] = ComponentExecution(agent=component, status="failed",
                failure_codes=("final_validation_failed",))
            state.event(agent=component, phase="validation", status="failed", failure_codes=("final_validation_failed",))
    for component in requested_components(state.request):
        if state.statuses[component].status in ("pending", "running"):
            state.statuses[component] = ComponentExecution(agent=component, status="not_run",
                failure_codes=("delegation_not_completed",))
    statuses = [state.statuses[c].status for c in requested_components(state.request)]
    if all(s == "completed" for s in statuses) and not state.failure_codes:
        status = "completed"
    elif "completed" in statuses:
        status = "partially_completed"
    elif all(s == "abstained" for s in statuses) and not state.failure_codes:
        status = "abstained"
    else:
        status = "failed"
    risk, nutrition = state.results.get("risk"), state.results.get("nutrition")
    warnings = ["synthetic_not_clinically_validated"]
    if risk:
        warnings.extend(w.code for w in risk.warnings)
    if nutrition:
        warnings.extend(nutrition.output.missing_evidence_warnings)
    warnings.extend(f"{c}:{state.statuses[c].status}" for c in requested_components(state.request)
        if state.statuses[c].status != "completed")
    warnings.extend(state.failure_codes)
    abstentions = tuple(f"{c}:{state.statuses[c].abstention_reason}" for c in requested_components(state.request)
        if state.statuses[c].abstention_reason)
    references = ()
    if nutrition and nutrition.output.document_id is not None and nutrition.output.source_version is not None:
        references = (NutritionEvidenceReference(document_id=nutrition.output.document_id,
            source_version=nutrition.output.source_version,
            recommendation_ids=tuple(r.recommendation_id for r in nutrition.output.recommendations),
            citation_ids=tuple(c.citation_id for c in nutrition.output.citations)),)
    prediction = next((p for p in state.source.predictions if p.outcome_name == state.request.selected_outcome), None) if state.source else None
    codes = tuple(dict.fromkeys(state.failure_codes + [code for item in state.statuses.values() for code in item.failure_codes]))
    state.event(agent="orchestrator", phase="workflow", status=status, abstention_reasons=abstentions,
        latency_ms=(perf_counter() - state.started_at) * 1000, failure_codes=codes)
    response = OrchestratorResponse(
        visit_id=state.request.visit_id, prediction_run_id=state.request.prediction_run_id,
        selected_outcome=state.request.selected_outcome, request_type=state.request.request_type,
        authoritative_prediction=prediction, risk_explanation=risk, nutrition=nutrition,
        agent_statuses=tuple(state.statuses.values()), abstention_reasons=abstentions,
        validation_warnings=tuple(dict.fromkeys(warnings)),
        shap_evidence=tuple(c.evidence for c in risk.explanation.contributing_features) if risk else (),
        nutrition_evidence=references, status=status,
        clinical_reviews=tuple(state.reviews.values()), release_decisions=tuple(state.release_decisions.values()),
        execution=WorkflowExecution(workflow_id=state.workflow_id, model_calls=state.model_calls,
            delegation_calls=state.delegation_calls, total_tool_calls=state.tool_calls,
            input_tokens=state.input_tokens if state.usage_observed else None,
            output_tokens=state.output_tokens if state.usage_observed else None,
            latency_ms=(perf_counter() - state.started_at) * 1000, failure_codes=codes,
            sdk_guardrail_checked=state.sdk_guardrail_checked, application_validation_checked=True,
            events=tuple(state.events)),
    )
    if prediction:
        assert_prediction_unchanged(prediction, response.authoritative_prediction)
    return response


@observed_workflow
@observed_agent('orchestrator')
async def orchestrate(
    repository: ExplanationRepository, dictionary: FeatureDictionary, knowledge: NutritionRepository, *,
    request: OrchestratorRequest, orchestrator_model: Model, risk_model: Model | None = None,
    nutrition_model: Model | None = None, clinical_review_model: Model | None = None, settings: Settings | None = None,
    nutrition_policy: NutritionRoutingPolicy | None = None, release_policy: ReleasePolicy | None = None,
) -> OrchestratorResponse:
    """No implicit client, credentials, memory, raw CSV access, or live execution.

    Malformed input raises Pydantic ValidationError before any model call. Valid
    identifiers with unavailable/ambiguous evidence yield a structured failure.
    """
    request = OrchestratorRequest.model_validate(request.model_dump() if isinstance(request, OrchestratorRequest) else request)
    config = Settings.model_validate(settings.model_dump()) if settings else Settings(_env_file=None)
    knowledge = knowledge.with_source_policy(config)
    models = {"orchestrator": orchestrator_model, "risk": risk_model, "nutrition": nutrition_model, "clinical_review": clinical_review_model}
    state = WorkflowState(request, config, dictionary, knowledge, nutrition_policy or NutritionRoutingPolicy(), models)
    state.release_policy = ReleasePolicy.model_validate(release_policy.model_dump()) if release_policy else ReleasePolicy()
    if any(not isinstance(models[name], Model) for name in ("orchestrator", *requested_components(request))):
        state.fail("invalid_model_configuration")
        return assemble_response(state)
    try:
        record('orchestrator', 'preflight', 'started')
        context = repository.get_explanation_context(request.visit_id, request.prediction_run_id)
        source = ExplanationContext.model_validate(context.model_dump())
        if source.visit_id != request.visit_id or (request.prediction_run_id is not None and source.prediction_run_id != request.prediction_run_id):
            raise ValueError
        state.source = source
        state.request = request.model_copy(update={"prediction_run_id": source.prediction_run_id})
        record('orchestrator', 'preflight', 'completed', validation_passed=True)
    except Exception as error:
        record_error('orchestrator', 'preflight', error, failure_codes=('source_context_unavailable',))
        state.fail("source_context_unavailable")
        return assemble_response(state)
    try:
        allowed = tuple(DELEGATION_TOOLS[c] for c in requested_components(state.request))
        model = BudgetedModel(orchestrator_model, state, "orchestrator", allowed)
        run = await asyncio.wait_for(Runner.run(
            create_orchestrator_agent(state.request, config, model),
            input=json.dumps({"request_type": request.request_type, "components": requested_components(request)}),
            context=state, max_turns=config.orchestrator_max_turns,
            run_config=RunConfig(tracing_disabled=True, trace_include_sensitive_data=False, tool_not_found_behavior="raise_error"),
        ), timeout=config.orchestrator_timeout_seconds)
        if not validate_receipt(run.final_output, state):
            state.fail("invalid_delegation_receipt")
    except OutputGuardrailTripwireTriggered:
        state.fail("invalid_delegation_receipt")
    except MaxTurnsExceeded:
        state.fail("orchestrator_turn_limit_exceeded")
    except TimeoutError:
        state.fail("workflow_timeout")
    except ModelBehaviorError:
        state.fail("invalid_orchestrator_output")
    except WorkflowBoundaryError as error:
        state.fail(str(error))
    except Exception as error:
        record_error('orchestrator', 'agent', error, failure_codes=('orchestrator_execution_failed',))
        state.fail("orchestrator_execution_failed")
    await review_pending_components(state)
    return assemble_response(state)


async def review_pending_components(state):
    """Python mandates review after specialist collection; the manager cannot skip it."""
    for component, candidate in tuple(state.results.items()):
        if candidate.status == 'abstained':
            continue
        try:
            evidence = build_review_evidence(component, candidate, state)
            state.review_evidence[component] = evidence
            remaining = state.settings.orchestrator_timeout_seconds - (perf_counter() - state.started_at)
            if remaining <= 0:
                raise TimeoutError
            if component == 'nutrition' and state.settings.nutrition_review_policy == 'source_only_demo':
                from maternal_risk_ai.services.source_review import review_nutrition_source
                result = review_nutrition_source(candidate,evidence,state)
            else:
                result = await run_full_review(state,evidence,component,remaining)
        except TimeoutError:
            result = ClinicalReviewResult(review=None, failure_code='clinical_review_timeout', execution=ExecutionMetadata(failure_codes=('clinical_review_timeout',)))
        except Exception:
            result = ClinicalReviewResult(review=None, failure_code='clinical_review_failed', execution=ExecutionMetadata(failure_codes=('clinical_review_failed',)))
        try:
            result = ClinicalReviewResult.model_validate(result.model_dump())
            if component == 'nutrition' and state.settings.nutrition_review_policy == 'source_only_demo':
                from maternal_risk_ai.services.source_review import validate_source_review
                if not validate_source_review(result,candidate,evidence,state):
                    raise ValueError('invalid_source_review')
            elif result.source_review is not None or result.review_policy != 'full_clinical_review':
                raise ValueError('review_policy_mismatch')
            if result.review and (result.failure_code or result.execution.failure_codes or result.execution.model_calls < 1 or not result.execution.application_validation_checked or
                    not validate_clinical_review(result.review, evidence, tool_calls=result.execution.tool_calls)):
                raise ValueError('invalid_clinical_review')
        except Exception:
            source_only = component == 'nutrition' and state.settings.nutrition_review_policy == 'source_only_demo'
            code = 'source_review_validation_failed' if source_only else 'invalid_clinical_review'
            result = ClinicalReviewResult(review=None, failure_code=code,
                review_policy='source_only_demo' if source_only else 'full_clinical_review',
                execution=ExecutionMetadata(failure_codes=(code,)))
        state.reviews[component] = result
        if result.source_review is not None:
            state.event(agent='clinical_review', phase='review', reviewed_component=component,
                review_status='source_verified', guardrail_passed=True, status='completed',
                latency_ms=result.execution.latency_ms)
            continue
        state.event(agent='clinical_review', phase='review', reviewed_component=component,
            review_status=result.review.status if result.review else None, guardrail_passed=result.review is not None, status='completed' if result.review and result.review.status == 'passed' else 'failed',
            finding_categories=tuple(f.category for f in result.review.findings) if result.review else (),
            finding_severities=tuple(f.severity for f in result.review.findings) if result.review else (),
            latency_ms=result.execution.latency_ms, failure_codes=(result.failure_code,) if result.failure_code else ())


async def run_full_review(state, evidence, component, remaining):
    inner = state.models.get('clinical_review')
    if not isinstance(inner, Model):
        raise ValueError('review_model_required')
    model = BudgetedModel(inner, state, 'clinical_review', ('get_clinical_review_evidence',))
    with review_component(component):
        return await asyncio.wait_for(review_clinical_output(evidence, model=model, settings=state.settings), timeout=remaining)
