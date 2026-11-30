"""Revalidate specialist records against the pinned source, independently of SDK guards."""
from maternal_risk_ai.guardrails.explanation_validation import required_warnings, validate_explanation
from maternal_risk_ai.guardrails.nutrition_validation import validate_nutrition_output
from maternal_risk_ai.guardrails.prediction_integrity import assert_prediction_unchanged
from maternal_risk_ai.schemas.agent_output import ExplanationRequest, ProviderExplanation
from maternal_risk_ai.schemas.nutrition import NutritionRequest, NutritionResponse
from maternal_risk_ai.schemas.orchestration import OrchestratorReceipt, requested_components
from maternal_risk_ai.services.orchestration_state import WorkflowBoundaryError, WorkflowState
from maternal_risk_ai.services.diagnostics import observed_validation


@observed_validation('orchestrator')
def validate_receipt(output: OrchestratorReceipt, state: WorkflowState) -> bool:
    try:
        receipt = OrchestratorReceipt.model_validate(output.model_dump())
        expected = requested_components(state.request)
        return (receipt.delegated_components == expected and all(
            state.statuses[name].status in ("completed", "abstained", "failed") for name in expected
        ) and all(state.statuses[name].status == "not_requested" for name in ("risk", "nutrition") if name not in expected))
    except (AttributeError, TypeError, ValueError):
        return False


def validate_specialist(component: str, candidate, state: WorkflowState):
    """Withhold invalid records; existing pure validators own all clinical rules."""
    try:
        if component not in requested_components(state.request) or state.source is None:
            raise ValueError
        schema = ProviderExplanation if component == "risk" else NutritionResponse
        if not isinstance(candidate, schema):
            raise ValueError
        result = schema.model_validate(candidate.model_dump())
        if result.status in ("execution_failure", "validation_failure"):
            # Preserve the original sanitized service failure before withholding
            # its candidate. Diagnostics never participate in release decisions.
            from maternal_risk_ai.services.diagnostics import record, category_for_codes
            record(component, 'validation', 'failed', failure_codes=result.execution.failure_codes,
                error_category=category_for_codes(result.execution.failure_codes),
                validation_passed=False if result.status == 'validation_failure' else None)
            raise WorkflowBoundaryError("specialist_execution_failed" if result.status == "execution_failure" else "specialist_validation_failed")
        source = next(p for p in state.source.predictions if p.outcome_name == state.request.selected_outcome)
        context = state.source
        if result.authoritative_prediction is not None:
            assert_prediction_unchanged(source, result.authoritative_prediction)
        else:
            context = None
        execution = result.execution
        if not execution.application_validation_checked or execution.tool_calls < 1 or execution.model_calls < 1:
            raise ValueError
        allowed_failures = {"tool_scope_violation", "tool_call_limit", "evidence_retrieval_failed", "nutrition_retrieval_failed"}
        if execution.failure_codes and (context is not None or not set(execution.failure_codes) <= allowed_failures):
            raise ValueError
        if any(value is not None and value < 0 for value in (execution.input_tokens, execution.output_tokens, execution.latency_ms)):
            raise ValueError
        if component == "risk":
            request = ExplanationRequest(visit_id=state.request.visit_id, selected_outcome=state.request.selected_outcome,
                prediction_run_id=state.request.prediction_run_id)
            validation = validate_explanation(result.explanation, request, context, state.dictionary,
                evidence_was_retrieved=True, tool_failed=context is None)
            expected_message = "Validated explanation." if result.status == "explained" else "Explanation safely abstained."
            if (not validation.accepted or result.explanation is None or result.status != result.explanation.status
                    or result.warnings != required_warnings(context, request) or result.message != expected_message):
                raise ValueError
        else:
            request = NutritionRequest(visit_id=state.request.visit_id, selected_diagnosis=state.request.selected_outcome,
                prediction_run_id=state.request.prediction_run_id)
            validation = validate_nutrition_output(result.output, request, context, state.knowledge, state.policy,
                tool_called=True, tool_failed=context is None)
            expected_message = "Validated general education." if result.status == "education" else "Nutrition recommendations safely withheld."
            if (not validation.accepted or result.output is None or result.status != result.output.status
                    or result.route != validation.validated_route or result.message != expected_message):
                raise ValueError
        return result
    except WorkflowBoundaryError:
        raise
    except Exception:
        raise WorkflowBoundaryError("specialist_validation_failed") from None
