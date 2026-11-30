"""Request-scoped, local-only execution metadata; never changes release decisions."""
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
import re
from time import perf_counter
from uuid import uuid4
from typing import get_args

from maternal_risk_ai.schemas.diagnostics import DiagnosticEvent, APIErrorCode, APIErrorParam, safe_codes

_current = ContextVar('maternity_diagnostics', default=None)
_reviewed = ContextVar('maternity_reviewed_component', default=None)
LOCAL_ENVIRONMENTS = ('local', 'development', 'test')


class DiagnosticsConfigurationError(RuntimeError):
    """An incompatible settings instance must be corrected, not defaulted away."""


def validate_diagnostics_settings(settings):
    required = ('developer_diagnostics_enabled', 'diagnostics_retention_days',
        'diagnostics_max_runs', 'app_env')
    if any(not hasattr(settings, name) for name in required):
        raise DiagnosticsConfigurationError(
            'The running Settings object is missing required diagnostics fields. '
            'Stop Streamlit completely and restart Maternity: Provider Dashboard '
            '(Developer Diagnostics) using the project .venv. A browser refresh '
            'does not replace stale Python imports. If this persists, check that '
            'VS Code opened the correct maternal-risk-ai-2 project.')


def diagnostics_enabled(settings):
    validate_diagnostics_settings(settings)
    return settings.developer_diagnostics_enabled and settings.app_env in LOCAL_ENVIRONMENTS


def classify_error(error):
    """Inspect bounded exception chains by type, never by message/body/headers.

    SDK redaction may remove the chain; in that case unknown_error is intentional.
    HTTP status proves a response existed, not that generation succeeded or was billed.
    """
    from openai import (APIStatusError, APIResponseValidationError, AuthenticationError,
        PermissionDeniedError, RateLimitError, APITimeoutError, APIConnectionError,
        BadRequestError, UnprocessableEntityError, NotFoundError, InternalServerError)
    from agents import MaxTurnsExceeded, ModelBehaviorError, OutputGuardrailTripwireTriggered
    from agents.exceptions import ModelTimeoutError, ToolTimeoutError
    from pydantic import ValidationError
    pending, chain, seen = [error], [], set()
    while pending and len(chain) < 12:
        item = pending.pop(0)
        if not isinstance(item, BaseException) or id(item) in seen:
            continue
        seen.add(id(item)); chain.append(item)
        pending.extend([item.__cause__, item.__context__])
        if isinstance(item, BaseExceptionGroup):
            pending.extend(item.exceptions[:12])
    mapping = ((AuthenticationError, 'authentication_failure'),
        (PermissionDeniedError, 'permission_or_model_access'), (RateLimitError, 'rate_limit'),
        (APITimeoutError, 'api_timeout'), (APIConnectionError, 'connection_failure'),
        (InternalServerError, 'api_server_error'),
        ((BadRequestError, UnprocessableEntityError, NotFoundError), 'invalid_api_request'),
        (APIResponseValidationError, 'structured_output_validation'), (APIStatusError, 'api_error'))
    for item in chain:
        for types, category in mapping:
            if isinstance(item, types):
                status = getattr(item, 'status_code', None)
                status = status if type(status) is int and 100 <= status <= 599 else None
                request_id = getattr(item, 'request_id', None)
                request_id = request_id if isinstance(request_id, str) and re.fullmatch(r'req_[a-fA-F0-9]{16,64}', request_id) else None
                code, param = getattr(item, 'code', None), getattr(item, 'param', None)
                return dict(error_category=category, http_status=status, request_id=request_id,
                    api_error_code=code if type(code) is str and code in get_args(APIErrorCode) else None,
                    api_error_param=param if type(param) is str and param in get_args(APIErrorParam) else None,
                    api_response_received=True if status is not None else None)
    if any(isinstance(item, ValidationError) for item in chain):
        return {'error_category':'structured_output_validation'}
    for item in chain:
        for types, category in ((ValidationError, 'structured_output_validation'),
            (MaxTurnsExceeded, 'agent_execution_limit'),
            (OutputGuardrailTripwireTriggered, 'guardrail_rejection'),
            ((ModelTimeoutError, TimeoutError), 'execution_timeout'),
            (ToolTimeoutError, 'tool_execution_failure'),
            (asyncio.CancelledError, 'execution_cancelled'),
            (ModelBehaviorError, 'model_behavior_error')):
            if isinstance(item, types):
                return {'error_category':category}
    return {'error_category':'unknown_error'}


def category_for_codes(codes):
    values = set(safe_codes(codes))
    if values & {'invalid_output_schema', 'invalid_nutrition_schema', 'invalid_agent_output'}:
        return 'structured_output_validation'
    if values & {'max_turns_exceeded', 'orchestrator_turn_limit_exceeded'}:
        return 'agent_execution_limit'
    if values & {'live_request_timeout_usage_unknown', 'execution_timeout', 'specialist_timeout',
            'workflow_timeout', 'clinical_review_timeout', 'live_timeout'}:
        return 'execution_timeout'
    if values & {'live_cost_limit', 'live_model_call_limit', 'live_token_limit', 'live_input_reservation_limit',
            'live_reservation_exceeded', 'live_tool_limit', 'token_budget_exceeded',
            'total_tool_limit_exceeded', 'delegation_limit_exceeded', 'tool_call_limit'}:
        return 'application_budget_limit'
    if values & {'tool_scope_violation', 'evidence_retrieval_failed', 'nutrition_retrieval_failed'}:
        return 'tool_execution_failure'
    if values & {'clinical_review_requires_human', 'demo_release_rejected'}:
        return 'clinical_review_rejection'
    if values and not values & {'unknown_error', 'model_execution_failed', 'agent_execution_failed',
            'nutrition_execution_failed', 'clinical_review_failed', 'orchestrator_execution_failed',
            'specialist_execution_failed', 'live_request_failed_usage_unknown', 'live_run_already_stopped'}:
        return 'guardrail_rejection'
    return 'unknown_error'


@dataclass
class DiagnosticCollector:
    settings: object
    workflow_id: str = field(default_factory=lambda: str(uuid4()))
    started: float = field(default_factory=perf_counter)
    events: list = field(default_factory=list)
    storage_status: str = 'disabled'
    store: object = None
    closed: bool = False
    recording_failed: bool = False

    def __post_init__(self):
        if diagnostics_enabled(self.settings):
            try:
                from maternal_risk_ai.data_access.diagnostic_store import DiagnosticStore
                self.store = DiagnosticStore(retention_days=self.settings.diagnostics_retention_days,
                    max_runs=self.settings.diagnostics_max_runs)
                self.store.prune()
                self.storage_status = 'saved'
            except Exception:
                self.storage_status = 'failed'

    def emit(self, component, stage, status, **values):
        if self.closed:
            return
        if len(self.events) >= 2000 and stage != 'workflow':
            if len(self.events) > 2000:
                return
            component, stage, status = 'application', 'storage', 'failed'
            values = {'failure_codes':('diagnostics_truncated',), 'error_category':'unknown_error'}
        values['failure_codes'] = safe_codes(values.get('failure_codes', ()))
        event = DiagnosticEvent(workflow_id=self.workflow_id, sequence=len(self.events)+1,
            timestamp=datetime.now(timezone.utc), elapsed_ms=(perf_counter()-self.started)*1000,
            component=component, stage=stage, status=status,
            reviewed_component=values.pop('reviewed_component', _reviewed.get()), **values)
        self.events.append(event)
        if self.store is not None and self.storage_status != 'failed':
            try:
                self.store.append(event)
            except Exception:
                self.storage_status = 'failed'


def record(component, stage, status, **values):
    collector = _current.get()
    if collector is not None:
        try:
            collector.emit(component, stage, status, **values)
        except Exception:
            # Metadata failures must not turn a clinical rejection into a pass,
            # or turn an otherwise released result into an execution failure.
            collector.recording_failed = True


def record_error(component, stage, error, **values):
    # Fixed metadata only. Never use str(error), repr(error), or error.args.
    record(component, stage, 'failed', **(classify_error(error) | values))


def workflow_id():
    collector = _current.get()
    return collector.workflow_id if collector else str(uuid4())


@contextmanager
def review_component(component):
    token = _reviewed.set(component)
    try:
        yield
    finally:
        _reviewed.reset(token)


@contextmanager
def diagnostic_run(settings):
    parent = _current.get()
    if parent is not None:
        yield parent
        return
    collector = DiagnosticCollector(settings)
    token = _current.set(collector)
    record('application', 'workflow', 'started')
    try:
        yield collector
    except BaseException as error:
        record_error('application', 'workflow', error)
        raise
    finally:
        if collector.storage_status == 'failed' and not any(e.stage == 'storage' for e in collector.events):
            record('application', 'storage', 'failed', failure_codes=('diagnostics_storage_failed',), error_category='unknown_error')
        collector.closed = True
        _current.reset(token)


def finish_workflow(result, collector):
    """Attach metadata after clinical assembly. Never modify the clinical decision."""
    response = getattr(result, 'response', result)
    record('application', 'workflow', response.status,
        failure_codes=response.execution.failure_codes,
        duration_ms=(perf_counter()-collector.started)*1000)
    if collector.store is not None and collector.storage_status != 'failed':
        try:
            collector.store.prune()
        except Exception:
            collector.storage_status = 'failed'
    if collector.storage_status == 'failed':
        record('application', 'storage', 'failed', failure_codes=('diagnostics_storage_failed',), error_category='unknown_error')
    if collector.recording_failed:
        record('application', 'storage', 'failed', failure_codes=('diagnostics_recording_failed',), error_category='unknown_error')
    execution = response.execution.model_copy(update={'diagnostics':tuple(collector.events),
        'diagnostic_storage_status':collector.storage_status})
    response = response.model_copy(update={'execution':execution})
    return result.model_copy(update={'response':response}) if hasattr(result, 'response') else response


def observed_workflow(function):
    @wraps(function)
    async def wrapper(*args, **kwargs):
        if _current.get() is not None:
            return await function(*args, **kwargs)
        from maternal_risk_ai.config.settings import Settings
        settings = kwargs.get('settings') or Settings(_env_file=None)
        with diagnostic_run(settings) as collector:
            result = await function(*args, **kwargs)
            return finish_workflow(result, collector)
    return wrapper


def observed_agent(component):
    """Retain service failures even when the coordinator withholds the candidate."""
    def decorate(function):
        @wraps(function)
        async def wrapper(*args, **kwargs):
            start = perf_counter()
            collector = _current.get()
            first_event = len(collector.events) if collector else 0

            def agent_usage(execution=None):
                # Sum only this agent's model boundary, never nested agents or
                # duplicate API-stage events. Available totals may be partial.
                events = [e for e in collector.events[first_event:]
                    if e.component == component and e.stage == 'model'] if collector else []
                completed = [e for e in events if e.model_response_received is True]
                if completed:
                    return dict(input_tokens=sum(e.input_tokens or 0 for e in completed),
                        output_tokens=sum(e.output_tokens or 0 for e in completed),
                        usage_known=not any(e.status == 'failed' for e in events))
                if execution is not None and component != 'orchestrator':
                    return dict(input_tokens=execution.input_tokens, output_tokens=execution.output_tokens)
                return {}

            record(component, 'agent', 'started')
            try:
                result = await function(*args, **kwargs)
            except BaseException as error:
                record_error(component, 'agent', error, duration_ms=(perf_counter()-start)*1000,
                    **agent_usage())
                raise
            execution = result.execution
            codes = execution.failure_codes
            if hasattr(result, 'failure_code') and result.failure_code:
                codes = (*codes, result.failure_code)
            status = getattr(result, 'status', None)
            if status in ('validation_failure', 'execution_failure'):
                status = 'failed'
            elif status in ('explained', 'education'):
                status = 'completed'
            elif status is None:
                status = 'completed' if result.review is not None and not codes else 'failed'
            record(component, 'agent', status, failure_codes=codes,
                error_category=category_for_codes(codes) if codes else None,
                duration_ms=(perf_counter()-start)*1000, **agent_usage(execution))
            return result
        return wrapper
    return decorate


def observed_tool(component, tool):
    """Observe the actual tool body, including safe error outputs and exceptions."""
    def decorate(function):
        @wraps(function)
        def wrapper(ctx, *args, **kwargs):
            start = perf_counter()
            record(component, 'tool', 'started', tool=tool)
            try:
                result = function(ctx, *args, **kwargs)
            except BaseException as error:
                record_error(component, 'tool', error, tool=tool,
                    error_category='tool_execution_failure', duration_ms=(perf_counter()-start)*1000)
                raise
            code = getattr(ctx.context, 'failure_code', None)
            record(component, 'tool', 'failed' if code else 'completed', tool=tool, tool_calls=1,
                payload_utf8_bytes=len(result.encode('utf-8')) if isinstance(result, str) else None,
                failure_codes=(code,) if code else (), validation_passed=not bool(code),
                error_category='tool_execution_failure' if code else None, duration_ms=(perf_counter()-start)*1000)
            return result
        return wrapper
    return decorate


def observed_validation(component, stage='validation'):
    def decorate(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            start = perf_counter()
            record(component, stage, 'started')
            try:
                result = function(*args, **kwargs)
            except BaseException as error:
                record_error(component, stage, error, validation_passed=False)
                raise
            accepted = result if isinstance(result, bool) else result.accepted
            codes = getattr(result, 'failure_codes', ())
            record(component, stage, 'completed' if accepted else 'failed', validation_passed=accepted,
                failure_codes=codes, error_category=(category_for_codes(codes) if codes else 'guardrail_rejection') if not accepted else None,
                duration_ms=(perf_counter()-start)*1000)
            return result
        return wrapper
    return decorate
