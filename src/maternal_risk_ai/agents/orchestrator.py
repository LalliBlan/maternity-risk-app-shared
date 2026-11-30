"""SDK coordinator restricted to explicit, application-authorized delegation."""
from agents import Agent, GuardrailFunctionOutput, Model, ModelSettings, RunContextWrapper, output_guardrail
from agents.model_settings import ModelRetrySettings

from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.config.agent_models import agent_model_name
from maternal_risk_ai.guardrails.orchestration_validation import validate_receipt
from maternal_risk_ai.schemas.orchestration import OrchestratorReceipt, OrchestratorRequest, requested_components
from maternal_risk_ai.services.orchestration_state import WorkflowState
from maternal_risk_ai.tools.orchestration_tools import run_nutrition_education, run_risk_explanation


@output_guardrail
def valid_delegation(context: RunContextWrapper[WorkflowState], agent: Agent, output: OrchestratorReceipt) -> GuardrailFunctionOutput:
    from maternal_risk_ai.services.diagnostics import record
    record('orchestrator', 'structured_output', 'completed', validation_passed=True)
    context.context.sdk_guardrail_checked = True
    accepted = validate_receipt(output, context.context)
    return GuardrailFunctionOutput(output_info={"accepted": accepted}, tripwire_triggered=not accepted)


def create_orchestrator_agent(request: OrchestratorRequest, settings: Settings, model: Model | None = None) -> Agent[WorkflowState]:
    selected = model if model is not None else agent_model_name(settings, 'orchestrator')
    if not selected:
        raise ValueError("An injected model or OPENAI_MODEL is required")
    permitted = requested_components(request)
    available = {"risk": run_risk_explanation, "nutrition": run_nutrition_education}
    return Agent(
        name="Maternity Risk Orchestrator", model=selected,
        instructions=("Coordinate only the explicit application workflow. Invoke each available delegation tool once, "
            "in the supplied component order, even if another component abstains or fails. Tools have no arguments. "
            "Do not choose diagnoses, calculate risks, interpret clinical data, or author advice. "
            "Return only OrchestratorReceipt after all requested delegations finish. Copy the ordered component "
            "names into delegated_components; status is delegation_finished. Application code assembles results."),
        tools=[available[name] for name in permitted], output_type=OrchestratorReceipt,
        output_guardrails=[valid_delegation],
        model_settings=ModelSettings(parallel_tool_calls=False, store=False,
            max_tokens=settings.orchestrator_max_output_tokens, retry=ModelRetrySettings(max_retries=0)),
    )
