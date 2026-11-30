"""Run the fourth SDK agent with independent output validation and safe failures."""
import asyncio
from time import perf_counter
from agents import Model, Runner, RunConfig, RunHooks
from maternal_risk_ai.agents.clinical_safety import create_clinical_safety_agent
from maternal_risk_ai.guardrails.clinical_safety_validation import validate_clinical_review
from maternal_risk_ai.schemas.agent_output import ExecutionMetadata
from maternal_risk_ai.schemas.clinical_review import ClinicalReviewResult
from maternal_risk_ai.tools.clinical_review_tools import ClinicalReviewContext
from maternal_risk_ai.services.diagnostics import observed_agent, record, record_error

class ReviewHooks(RunHooks):
    def __init__(self):
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_observed = False
    async def on_llm_start(self, context, agent, system_prompt, input_items):
        self.calls += 1
    async def on_llm_end(self, context, agent, response):
        self.usage_observed = True
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens

@observed_agent('clinical_review')
async def review_clinical_output(evidence, *, model, settings) -> ClinicalReviewResult:
    start = perf_counter()
    context = ClinicalReviewContext(evidence, compact_evidence=settings.clinical_review_compact_evidence)
    hooks = ReviewHooks()
    code, review, checked = None, None, False
    try:
        if not isinstance(model, Model):
            raise ValueError('explicit_model_required')
        result = await asyncio.wait_for(Runner.run(create_clinical_safety_agent(settings, model),
            input='Review the pinned component using the approved evidence tool.', context=context,
            max_turns=settings.clinical_review_max_turns, hooks=hooks,
            run_config=RunConfig(tracing_disabled=True, trace_include_sensitive_data=False)),
            timeout=settings.clinical_review_timeout_seconds)
        checked = True
        record('clinical_review', 'structured_output', 'completed', validation_passed=True)
        if validate_clinical_review(result.final_output, evidence, tool_calls=context.tool_calls):
            review = result.final_output
        else:
            code = 'invalid_clinical_review'
    except TimeoutError:
        code = 'clinical_review_timeout'
    except Exception as error:
        record_error('clinical_review', 'agent', error)
        code = 'clinical_review_failed'
    return ClinicalReviewResult(review=review, failure_code=code,
        execution=ExecutionMetadata(tool_calls=context.tool_calls, model_calls=hooks.calls,
            input_tokens=hooks.input_tokens if hooks.usage_observed else None, output_tokens=hooks.output_tokens if hooks.usage_observed else None,
            latency_ms=(perf_counter()-start)*1000, failure_codes=(code,) if code else (),
            sdk_guardrail_checked=context.sdk_guardrail_checked, application_validation_checked=checked))
