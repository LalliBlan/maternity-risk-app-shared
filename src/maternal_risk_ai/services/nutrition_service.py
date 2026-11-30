"""Execute one nutrition specialist; source validation remains outside the LLM."""
import asyncio
from time import perf_counter

from agents import (
    MaxTurnsExceeded, Model, ModelBehaviorError, ModelResponse,
    OutputGuardrailTripwireTriggered, RunConfig, RunContextWrapper, RunHooks, Runner,
)
from pydantic import ValidationError

from maternal_risk_ai.agents.nutrition import create_nutrition_agent
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
from maternal_risk_ai.data_access.repository import ExplanationRepository
from maternal_risk_ai.guardrails.nutrition_validation import validate_nutrition_output
from maternal_risk_ai.guardrails.prediction_integrity import assert_prediction_unchanged
from maternal_risk_ai.schemas.agent_output import ExecutionMetadata
from maternal_risk_ai.schemas.nutrition import NutritionDraft, NutritionRequest, NutritionResponse, NutritionRoutingPolicy
from maternal_risk_ai.tools.nutrition_tools import NutritionToolContext
from maternal_risk_ai.services.diagnostics import observed_agent, record, record_error


class NutritionExecutionHooks(RunHooks[NutritionToolContext]):
    async def on_llm_start(self, context, agent, system_prompt, input_items) -> None:
        context.context.model_calls += 1

    async def on_llm_end(self, context: RunContextWrapper[NutritionToolContext], agent, response: ModelResponse) -> None:
        state = context.context
        state.usage_observed = True
        state.input_tokens += response.usage.input_tokens
        state.output_tokens += response.usage.output_tokens


@observed_agent('nutrition')
async def recommend_nutrition(
    repository: ExplanationRepository, knowledge: NutritionRepository, *, visit_id: str,
    selected_diagnosis: str, model: Model, prediction_run_id: str | None = None,
    policy: NutritionRoutingPolicy | None = None, settings: Settings | None = None,
) -> NutritionResponse:
    """Model objects are mandatory; never implicitly create a paid API client."""
    start = perf_counter()
    config = Settings.model_validate(settings.model_dump()) if settings else Settings(_env_file=None)
    knowledge = knowledge.with_source_policy(config)
    if not isinstance(model, Model):
        return NutritionResponse(
            status="validation_failure", output=None, route=None, authoritative_prediction=None,
            message="An explicit SDK model object is required.",
            execution=ExecutionMetadata(failure_codes=("invalid_model_configuration",)),
        )
    try:
        request = NutritionRequest(visit_id=visit_id, selected_diagnosis=selected_diagnosis, prediction_run_id=prediction_run_id)
    except ValidationError:
        return NutritionResponse(
            status="validation_failure", output=None, route=None, authoritative_prediction=None,
            message="Invalid nutrition request.", execution=ExecutionMetadata(failure_codes=("invalid_request",)),
        )
    state = NutritionToolContext(repository, knowledge, request, policy or NutritionRoutingPolicy())
    application_checked = False

    def response(status: str, output: NutritionDraft | None, codes: tuple[str, ...], message: str) -> NutritionResponse:
        prediction = next((p for p in state.evidence.predictions if p.outcome_name == request.selected_diagnosis), None) if state.evidence else None
        # Do not return a stale route containing previously approved text after
        # approval expiry or a validation failure. Only release a valid final route.
        released_route = state.route if output is not None else None
        result = NutritionResponse(
            status=status, output=output, route=released_route, authoritative_prediction=prediction,
            message=message,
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
        if prediction is not None:
            assert_prediction_unchanged(prediction, result.authoritative_prediction)
        return result

    try:
        agent = create_nutrition_agent(config, model)
        run = await asyncio.wait_for(Runner.run(
            agent, input=request.model_dump_json(), context=state,
            max_turns=config.nutrition_agent_max_turns, hooks=NutritionExecutionHooks(),
            run_config=RunConfig(tracing_disabled=True, trace_include_sensitive_data=False),
        ), timeout=config.nutrition_agent_timeout_seconds)
        application_checked = True
        record('nutrition', 'structured_output', 'completed', validation_passed=True)
        validation = validate_nutrition_output(
            run.final_output, request, state.evidence, knowledge, state.policy,
            tool_called=state.tool_calls > 0, tool_failed=state.failure_code is not None,
        )
        if not validation.accepted:
            return response("validation_failure", None, validation.failure_codes, "Nutrition output rejected by evidence validation.")
        state.route = validation.validated_route
        output = NutritionDraft.model_validate(run.final_output.model_dump())
        return response(output.status, output, (), "Validated general education." if output.status == "education" else "Nutrition recommendations safely withheld.")
    except OutputGuardrailTripwireTriggered:
        return response("validation_failure", None, state.validation_codes or ("sdk_output_guardrail",), "Nutrition output rejected by evidence validation.")
    except ModelBehaviorError as error:
        record_error('nutrition', 'structured_output', error, validation_passed=False, failure_codes=('invalid_agent_output',))
        return response("validation_failure", None, ("invalid_agent_output",), "Nutrition output did not satisfy its contract.")
    except MaxTurnsExceeded:
        return response("execution_failure", None, ("max_turns_exceeded",), "Nutrition execution reached its turn limit.")
    except TimeoutError:
        return response("execution_failure", None, ("execution_timeout",), "Nutrition execution timed out.")
    except Exception as error:
        record_error('nutrition', 'agent', error)
        return response("execution_failure", None, ("nutrition_execution_failed",), "Nutrition execution failed safely.")
