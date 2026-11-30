"""Conservative request reservations and observed-cost accounting, without token-count API calls."""
import asyncio
from dataclasses import dataclass, field, replace
from decimal import Decimal
import json
from time import perf_counter

from agents import Model, FunctionTool
from agents.model_settings import ModelRetrySettings
from openai.types.shared import Reasoning
from maternal_risk_ai.schemas.live_execution import LiveCostSummary, AgentCostConfiguration
from maternal_risk_ai.config.agent_models import AGENT_NAMES, resolve_agent_model, resolve_agent_price
from maternal_risk_ai.schemas.orchestration import EvaluationEvent
from maternal_risk_ai.services.diagnostics import record, classify_error, category_for_codes


class LiveLimitError(RuntimeError):
    pass


def prompt_token_reservation(instructions, input_items, tools, output_schema, handoffs, kwargs) -> int:
    """UTF-8 byte count plus 4096 framing allowance. Estimate, not billing truth.

    Only text/function-tool workflows are admitted. Include full history, tool
    schemas/descriptions, output schema, and instructions; no hidden stored context.
    """
    if handoffs or any(not isinstance(tool, FunctionTool) for tool in tools):
        raise LiveLimitError('live_unsupported_tool_surface')
    if any(kwargs.get(k) is not None for k in ('previous_response_id','conversation_id','prompt')):
        raise LiveLimitError('live_stored_context_rejected')
    payload = {'instructions': instructions, 'input': input_items,
        'tools': [dict(name=t.name, description=t.description, parameters=t.params_json_schema) for t in tools],
        'output_schema': output_schema.json_schema() if output_schema else None}
    encoded = json.dumps(payload, ensure_ascii=False, default=lambda obj: obj.model_dump(mode='json')).encode('utf-8')
    return len(encoded) + 4096


@dataclass
class LiveBudget:
    settings: object
    workflow_id: str
    request_type: str
    started: float = field(default_factory=perf_counter)
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    observed_cost: Decimal = Decimal(0)
    unknown_reserved: Decimal = Decimal(0)
    failure_codes: list[str] = field(default_factory=list)
    events: list[EvaluationEvent] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def stop(self, code):
        if code not in self.failure_codes:
            self.failure_codes.append(code)
        return LiveLimitError(code)

    def price(self, input_tokens, output_tokens, agent):
        return resolve_agent_price(self.settings, agent).estimate(input_tokens, output_tokens)

    def summary(self):
        names = tuple(dict.fromkeys(e.agent for e in self.events)) or AGENT_NAMES
        prices = tuple(AgentCostConfiguration(agent=name,
            model=resolve_agent_model(self.settings,name).model,
            **resolve_agent_price(self.settings,name).model_dump()) for name in names)
        mixed = len({p.model for p in prices}) > 1
        return LiveCostSummary(configured_model='mixed' if mixed else prices[0].model,
            pricing_as_of='per_agent' if mixed else str(prices[0].pricing_as_of),
            input_usd_per_million=None if mixed else prices[0].input_usd_per_million,
            output_usd_per_million=None if mixed else prices[0].output_usd_per_million,
            agent_pricing=prices,
            max_cost_usd=self.settings.live_max_cost_usd,
            observed_estimated_cost_usd=self.observed_cost,
            accounted_cost_usd=self.observed_cost+self.unknown_reserved,
            unknown_usage_reserved_usd=self.unknown_reserved, model_calls=self.calls,
            input_tokens=self.input_tokens, output_tokens=self.output_tokens, failure_codes=tuple(self.failure_codes))


class LiveBudgetModel(Model):
    def __init__(self, inner: Model, budget: LiveBudget, agent: str):
        self.inner, self.budget, self.agent = inner, budget, agent

    def get_default_model_settings(self):
        return self.inner.get_default_model_settings()

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kwargs):
        async with self.budget.lock:
            return await self._response(system_instructions,input,model_settings,tools,output_schema,handoffs,tracing,**kwargs)

    async def _response(self, instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kwargs):
        b, start = self.budget, perf_counter()
        config = b.settings
        profile = resolve_agent_model(config, self.agent)
        usage, code, charged, calls, invoked = None, None, Decimal(0), [], False
        reservation = Decimal(0)
        reserved_input, max_output = None, None
        settled = False
        error_metadata = {}
        response_received = None
        try:
            if b.failure_codes:
                raise LiveLimitError('live_run_already_stopped')
            if b.calls >= config.live_max_model_calls:
                raise b.stop('live_model_call_limit')
            remaining_time = config.live_timeout_seconds - (perf_counter()-b.started)
            if remaining_time <= 0:
                raise b.stop('live_timeout')
            remaining_tokens = config.orchestrator_max_total_tokens - b.input_tokens - b.output_tokens
            if remaining_tokens <= 0:
                raise b.stop('live_token_limit')
            reserved_input = prompt_token_reservation(instructions,input,tools,output_schema,handoffs,kwargs)
            if reserved_input > config.live_max_input_tokens_per_call:
                raise b.stop('live_input_reservation_limit')
            max_output = min(model_settings.max_tokens or 4096, remaining_tokens)
            reservation = b.price(reserved_input, max_output, self.agent)
            if b.observed_cost+b.unknown_reserved+reservation > config.live_max_cost_usd:
                raise b.stop('live_cost_limit')
            # Pre-request conservative reservation, retained if usage is unknown.
            b.unknown_reserved += reservation
            invoked = True
            b.calls += 1
            record(self.agent, 'api', 'started', api_attempted=True, reserved_cost_usd=float(reservation),
                input_token_reservation=reserved_input, requested_max_output_tokens=max_output,
                model_version=profile.model, reasoning_effort=profile.reasoning_effort, verbosity=profile.verbosity)
            extra_body = dict(model_settings.extra_body or {})
            extra_body['service_tier'] = 'default'
            settings = replace(model_settings, max_tokens=max_output, parallel_tool_calls=False,
                store=False, retry=ModelRetrySettings(max_retries=0), extra_body=extra_body,
                verbosity=profile.verbosity if profile.verbosity is not None else model_settings.verbosity,
                reasoning=Reasoning(effort=profile.reasoning_effort) if profile.reasoning_effort else model_settings.reasoning)
            response = await asyncio.wait_for(self.inner.get_response(instructions,input,settings,tools,output_schema,handoffs,tracing,**kwargs),
                timeout=min(config.live_request_timeout_seconds,remaining_time))
            response_received = True
            usage = response.usage
            if (usage.requests != 1 or usage.input_tokens < 0 or usage.output_tokens < 0 or usage.total_tokens <= 0
                    or usage.total_tokens != usage.input_tokens + usage.output_tokens):
                raise b.stop('live_usage_unavailable')
            charged = b.price(usage.input_tokens,usage.output_tokens,self.agent)
            b.unknown_reserved -= reservation
            b.observed_cost += charged
            settled = True
            b.input_tokens += usage.input_tokens
            b.output_tokens += usage.output_tokens
            calls = [item for item in response.output if item.type=='function_call']
            b.tool_calls += len(calls)
            if usage.input_tokens > reserved_input or usage.output_tokens > max_output:
                raise b.stop('live_reservation_exceeded')
            if b.observed_cost+b.unknown_reserved > config.live_max_cost_usd:
                raise b.stop('live_cost_limit')
            if b.input_tokens+b.output_tokens > config.orchestrator_max_total_tokens:
                raise b.stop('live_token_limit')
            if b.tool_calls > config.orchestrator_max_total_tool_calls:
                raise b.stop('live_tool_limit')
            allowed = {t.name for t in tools}
            if len(calls)>1 or any(c.name not in allowed for c in calls):
                raise b.stop('live_tool_surface_violation')
            return response
        except LiveLimitError as error:
            code = str(error)
            error_metadata = {'error_category': category_for_codes((code,))}
            b.stop(code)
            raise
        except asyncio.CancelledError:
            code = 'live_request_cancelled_usage_unknown'
            error_metadata = {'error_category':'execution_cancelled'}
            b.stop(code)
            raise
        except TimeoutError:
            code = 'live_request_timeout_usage_unknown'
            error_metadata = {'error_category':'execution_timeout'}
            raise b.stop(code) from None
        except Exception as error:
            error_metadata = classify_error(error)
            response_received = error_metadata.pop('api_response_received', response_received)
            code = 'live_request_failed_usage_unknown' if invoked else 'live_preflight_failed'
            raise b.stop(code) from None
        finally:
            record(self.agent, 'api', 'failed' if code else 'completed', **error_metadata,
                failure_codes=(code,) if code else (), api_attempted=invoked,
                api_response_received=response_received, usage_known=settled if invoked else None,
                input_token_reservation=reserved_input, requested_max_output_tokens=max_output,
                model_version=profile.model, reasoning_effort=profile.reasoning_effort, verbosity=profile.verbosity,
                accumulated_cost_usd=float(b.observed_cost), outstanding_reserved_usd=float(b.unknown_reserved),
                released_reservation_usd=float(reservation) if settled else 0,
                next_request_reservation_usd=float(reservation),
                remaining_cost_budget_usd=float(config.live_max_cost_usd-b.observed_cost-b.unknown_reserved),
                remaining_token_budget=config.orchestrator_max_total_tokens-b.input_tokens-b.output_tokens,
                model_calls=int(invoked), duration_ms=(perf_counter()-start)*1000,
                input_tokens=usage.input_tokens if settled else None, output_tokens=usage.output_tokens if settled else None,
                estimated_cost_usd=float(charged) if settled or not invoked else None,
                reserved_cost_usd=float(reservation) if invoked and not settled else None)
            tool = calls[0].name if len(calls)==1 and calls[0].name in {
                'run_risk_explanation','run_nutrition_education','get_explanation_context',
                'get_nutrition_reference','get_clinical_review_evidence'} else None
            b.events.append(EvaluationEvent(workflow_id=b.workflow_id,agent=self.agent,agent_version='milestone-6-v1',
                model_version=profile.model, request_type=b.request_type, phase='api', tool=tool,
                status='failed' if code else 'completed', tool_calls=len(calls), model_calls=int(invoked),
                input_tokens=usage.input_tokens if settled else None,output_tokens=usage.output_tokens if settled else None,
                estimated_cost_usd=float(charged) if settled or not invoked else None, reserved_cost_usd=float(reservation) if invoked and not settled else None,
                cost_basis='configured_rates', latency_ms=(perf_counter()-start)*1000,
                failure_codes=(code,) if code else ()))

    async def stream_response(self,*args,**kwargs):
        raise NotImplementedError('Controlled live runs are non-streaming')
        yield
