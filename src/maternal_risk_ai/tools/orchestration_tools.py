"""Zero-argument delegation: the application, never the LLM, supplies context."""
import asyncio
import json
from time import perf_counter

from agents import RunContextWrapper, function_tool

from maternal_risk_ai.guardrails.orchestration_validation import validate_specialist
from maternal_risk_ai.schemas.orchestration import ComponentExecution, requested_components
from maternal_risk_ai.services.agent_service import explain_risk
from maternal_risk_ai.services.nutrition_service import recommend_nutrition
from maternal_risk_ai.services.orchestration_budget import BudgetedModel, DELEGATION_TOOLS, TOOLS
from maternal_risk_ai.services.orchestration_state import PinnedRepository, WorkflowBoundaryError, WorkflowState


async def delegate(state: WorkflowState, component: str) -> dict:
    from maternal_risk_ai.services.diagnostics import record
    record(component, 'delegation', 'started', tool=DELEGATION_TOOLS.get(component))
    started = perf_counter()
    state.delegation_calls += 1
    if component not in requested_components(state.request):
        state.fail("unauthorized_delegation")
        raise WorkflowBoundaryError("unauthorized_delegation")
    if state.delegation_calls > state.settings.orchestrator_max_tool_calls:
        state.fail("delegation_limit_exceeded")
        raise WorkflowBoundaryError("delegation_limit_exceeded")
    if component == 'nutrition' and state.statuses['risk'].status in ('pending', 'running'):
        state.fail('delegation_order_violation')
        raise WorkflowBoundaryError('delegation_order_violation')
    if state.statuses[component].status != "pending":
        return {"component": component, "status": state.statuses[component].status}
    state.statuses[component] = ComponentExecution(agent=component, status="running")
    codes = ()
    try:
        if state.source is None:
            raise WorkflowBoundaryError("source_unavailable")
        repository = PinnedRepository(state.source)
        model = BudgetedModel(state.models[component], state, component, (TOOLS[component],))
        args = dict(visit_id=state.request.visit_id, prediction_run_id=state.request.prediction_run_id,
            model=model, settings=state.settings)
        task = (explain_risk(repository, state.dictionary, selected_outcome=state.request.selected_outcome, **args)
            if component == "risk" else recommend_nutrition(repository, state.knowledge,
                selected_diagnosis=state.request.selected_outcome, policy=state.policy, **args))
        candidate = await asyncio.wait_for(task, timeout=state.settings.orchestrator_specialist_timeout_seconds)
        result = validate_specialist(component, candidate, state)
        state.results[component] = result
        draft = result.explanation if component == "risk" else result.output
        state.statuses[component] = ComponentExecution(agent=component,
            status="abstained" if result.status == "abstained" else "completed",
            validation_passed=True, abstention_reason=draft.abstention_reason)
    except asyncio.CancelledError:
        codes = ("specialist_cancelled",)
        raise
    except TimeoutError:
        codes = ("specialist_timeout",)
    except WorkflowBoundaryError as error:
        codes = (str(error),)
    except Exception:
        codes = ("specialist_execution_failed",)
    finally:
        if codes:
            state.results.pop(component, None)
            state.statuses[component] = ComponentExecution(agent=component, status="failed", failure_codes=codes)
        state.event(agent=component, phase="delegation", tool=DELEGATION_TOOLS[component], tool_calls=1,
            status="failed" if codes else state.statuses[component].status,
            latency_ms=(perf_counter() - started) * 1000, failure_codes=codes)
    return {"component": component, "status": state.statuses[component].status}


@function_tool(failure_error_function=None)
async def run_risk_explanation(context: RunContextWrapper[WorkflowState]) -> str:
    """Invoke and validate the risk specialist for the pinned application request."""
    return json.dumps(await delegate(context.context, "risk"))


@function_tool(failure_error_function=None)
async def run_nutrition_education(context: RunContextWrapper[WorkflowState]) -> str:
    """Invoke and validate the nutrition specialist for the pinned application request."""
    return json.dumps(await delegate(context.context, "nutrition"))
