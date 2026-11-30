"""Single-specialist execution and independent validation; no Orchestrator Agent."""
import asyncio
from time import perf_counter

from agents import (
    MaxTurnsExceeded, Model, ModelBehaviorError, ModelResponse, OutputGuardrailTripwireTriggered,
    RunConfig, RunContextWrapper, RunHooks, Runner,
)
from pydantic import ValidationError

from maternal_risk_ai.agents.risk_explainability import create_risk_explainability_agent
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.data_access.feature_dictionary import FeatureDictionary
from maternal_risk_ai.data_access.repository import ExplanationRepository
from maternal_risk_ai.guardrails.explanation_validation import (
    required_warnings, selected_prediction, validate_explanation,
)
from maternal_risk_ai.guardrails.prediction_integrity import assert_prediction_unchanged
from maternal_risk_ai.schemas.agent_output import (
    ExecutionMetadata, ExplanationRequest, ProviderExplanation, RiskExplanationDraft,
)
from maternal_risk_ai.tools.risk_tools import RiskToolContext
from maternal_risk_ai.services.diagnostics import observed_agent, record, record_error


class ExecutionHooks(RunHooks[RiskToolContext]):
    async def on_llm_start(self, context, agent, system_prompt, input_items) -> None:
        context.context.model_calls += 1

    async def on_llm_end(self, context: RunContextWrapper[RiskToolContext], agent, response: ModelResponse) -> None:
        state = context.context
        state.usage_observed = True
        state.input_tokens += response.usage.input_tokens
        state.output_tokens += response.usage.output_tokens


@observed_agent('risk')
async def explain_risk(
    repository: ExplanationRepository, dictionary: FeatureDictionary, *,
    visit_id: str, selected_outcome: str, model: Model,
    prediction_run_id: str | None = None, settings: Settings | None = None,
) -> ProviderExplanation:
    """Run one agent and attach model-owned values only after final validation.

    A model object is mandatory: this function never creates an implicit API client.
    The optional live entry point supplies an explicitly configured Responses model.
    """
    start = perf_counter()
    config = settings or Settings(_env_file=None)
    if not isinstance(model, Model):
        return ProviderExplanation(
            status="validation_failure", explanation=None, authoritative_prediction=None,
            warnings=(), message="An explicit SDK model object is required.",
            execution=ExecutionMetadata(failure_codes=("invalid_model_configuration",)),
        )
    try:
        request = ExplanationRequest(visit_id=visit_id, selected_outcome=selected_outcome, prediction_run_id=prediction_run_id)
    except ValidationError:
        return ProviderExplanation(
            status="validation_failure", explanation=None, authoritative_prediction=None,
            warnings=(), message="Invalid explanation request.",
            execution=ExecutionMetadata(failure_codes=("invalid_request",), latency_ms=(perf_counter() - start) * 1000),
        )
    state = RiskToolContext(repository=repository, dictionary=dictionary, request=request,
        compact_evidence=config.risk_agent_compact_evidence)
    application_checked = False

    def response(status: str, draft: RiskExplanationDraft | None, codes: tuple[str, ...], message: str) -> ProviderExplanation:
        source = selected_prediction(state.evidence, request) if state.evidence else None
        result = ProviderExplanation(
            status=status, explanation=draft, authoritative_prediction=source,
            warnings=required_warnings(state.evidence, request), message=message,
            execution=ExecutionMetadata(
                tool_calls=state.tool_calls, model_calls=state.model_calls,
                input_tokens=state.input_tokens if state.usage_observed else None,
                output_tokens=state.output_tokens if state.usage_observed else None,
                latency_ms=(perf_counter() - start) * 1000,
                failure_codes=tuple(dict.fromkeys(codes + ((state.failure_code,) if state.failure_code else ()))),
                sdk_guardrail_checked=state.sdk_guardrail_checked,
                application_validation_checked=application_checked,
            ),
        )
        if source is not None:
            assert_prediction_unchanged(source, result.authoritative_prediction)
        return result

    try:
        agent = create_risk_explainability_agent(model, config)
        run = await asyncio.wait_for(
            Runner.run(
                agent, input=request.model_dump_json(), context=state,
                max_turns=config.risk_agent_max_turns, hooks=ExecutionHooks(),
                run_config=RunConfig(tracing_disabled=True, trace_include_sensitive_data=False),
            ),
            timeout=config.risk_agent_timeout_seconds,
        )
        # Deliberately independent of the SDK output guardrail. Never trust its
        # presence/configuration as the sole authorization to release model text.
        application_checked = True
        record('risk', 'structured_output', 'completed', validation_passed=True)
        validation = validate_explanation(
            run.final_output, request, state.evidence, dictionary,
            evidence_was_retrieved=state.tool_calls > 0, tool_failed=state.failure_code is not None,
        )
        if not validation.accepted:
            return response("validation_failure", None, validation.failure_codes, "Explanation rejected by evidence validation.")
        draft = RiskExplanationDraft.model_validate(run.final_output.model_dump())
        return response(draft.status, draft, (), "Validated explanation." if draft.status == "explained" else "Explanation safely abstained.")
    except OutputGuardrailTripwireTriggered:
        return response("validation_failure", None, state.validation_codes or ("sdk_output_guardrail",), "Explanation rejected by evidence validation.")
    except MaxTurnsExceeded:
        return response("execution_failure", None, ("max_turns_exceeded",), "Explanation stopped at the configured turn limit.")
    except ModelBehaviorError as error:
        record_error('risk', 'structured_output', error, validation_passed=False, failure_codes=('invalid_agent_output',))
        return response("validation_failure", None, ("invalid_agent_output",), "Agent output did not satisfy the required contract.")
    except TimeoutError:
        return response("execution_failure", None, ("execution_timeout",), "Explanation timed out.")
    except Exception as error:
        record_error('risk', 'agent', error)
        # Never return exception text: SDK/tool errors can contain model output,
        # prompts, credentials, or patient values. No rejected content is logged.
        return response("execution_failure", None, ("agent_execution_failed",), "Explanation execution failed safely.")
