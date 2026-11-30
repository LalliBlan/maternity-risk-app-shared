"""Shared observed-usage budget and tool allowlist at the SDK model boundary."""
import json
from dataclasses import replace
from time import perf_counter

from agents import Model

from maternal_risk_ai.services.orchestration_state import WorkflowBoundaryError, WorkflowState
from maternal_risk_ai.services.diagnostics import record, record_error, category_for_codes

TOOLS = {"risk": "get_explanation_context", "nutrition": "get_nutrition_reference"}
DELEGATION_TOOLS = {"risk": "run_risk_explanation", "nutrition": "run_nutrition_education"}


class BudgetedModel(Model):
    def __init__(self, inner: Model, state: WorkflowState, agent: str, allowed_tools: tuple[str, ...]):
        self.inner, self.state, self.agent, self.allowed_tools = inner, state, agent, allowed_tools

    def get_default_model_settings(self):
        return self.inner.get_default_model_settings()

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kwargs):
        state = self.state
        started = perf_counter()
        remaining = state.settings.orchestrator_max_total_tokens - state.input_tokens - state.output_tokens
        code = None
        calls = []
        usage = None
        invoked = False
        record(self.agent, 'model', 'started')
        try:
            if state.tool_calls > state.settings.orchestrator_max_total_tool_calls:
                raise WorkflowBoundaryError("total_tool_limit_exceeded")
            if remaining <= 0:
                raise WorkflowBoundaryError("token_budget_exceeded")
            invoked = True
            state.model_calls += 1
            response = await self.inner.get_response(
                system_instructions, input,
                replace(model_settings, max_tokens=min(model_settings.max_tokens or remaining, remaining)),
                tools, output_schema, handoffs, tracing, **kwargs,
            )
            usage = response.usage
            record(self.agent, 'model', 'completed', model_response_received=True,
                model_calls=1, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                usage_known=True, duration_ms=(perf_counter()-started)*1000)
            state.usage_observed = True
            state.input_tokens += usage.input_tokens
            state.output_tokens += usage.output_tokens
            calls = [item for item in response.output if item.type == "function_call"]
            state.tool_calls += len(calls)
            if state.input_tokens + state.output_tokens > state.settings.orchestrator_max_total_tokens:
                raise WorkflowBoundaryError("token_budget_exceeded")
            if state.tool_calls > state.settings.orchestrator_max_total_tool_calls:
                raise WorkflowBoundaryError("total_tool_limit_exceeded")
            if len(calls) > 1:
                raise WorkflowBoundaryError("parallel_tool_calls_rejected")
            if any(call.name not in self.allowed_tools for call in calls):
                raise WorkflowBoundaryError("unauthorized_tool_call")
            if self.agent in ("orchestrator", "clinical_review"):
                for call in calls:
                    try:
                        args = json.loads(call.arguments)
                    except (ValueError, TypeError):
                        raise WorkflowBoundaryError("invalid_delegation_arguments") from None
                    if args != {}:
                        raise WorkflowBoundaryError("invalid_delegation_arguments")
            return response
        except WorkflowBoundaryError as error:
            code = str(error)
            record_error(self.agent, 'model', error, failure_codes=(code,), error_category=category_for_codes((code,)))
            state.fail(code)
            raise
        except BaseException as error:
            record_error(self.agent, 'model', error, duration_ms=(perf_counter()-started)*1000)
            code = "model_execution_failed"
            raise
        finally:
            # Unknown model-supplied tool names and exceptions are never exported.
            tool = calls[0].name if len(calls) == 1 and calls[0].name in self.allowed_tools else None
            state.event(agent=self.agent, phase="model", tool=tool,
                status="failed" if code else "completed", model_calls=int(invoked), tool_calls=len(calls),
                input_tokens=usage.input_tokens if usage else None, output_tokens=usage.output_tokens if usage else None,
                latency_ms=(perf_counter() - started) * 1000, failure_codes=(code,) if code else ())

    async def stream_response(self, *args, **kwargs):
        raise NotImplementedError("Orchestration uses bounded, non-streaming execution")
        yield
