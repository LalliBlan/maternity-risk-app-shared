"""Versioned, allowlisted diagnostics. Never accepts arbitrary messages or payloads."""
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, Field, field_validator

from maternal_risk_ai.schemas.prediction import FrozenRecord

Component = Literal['orchestrator', 'risk', 'nutrition', 'clinical_review', 'application']
Stage = Literal['workflow', 'preflight', 'agent', 'model', 'api', 'tool', 'structured_output',
    'validation', 'delegation', 'review', 'release', 'storage']
Category = Literal['authentication_failure', 'permission_or_model_access', 'invalid_api_request',
    'rate_limit', 'connection_failure', 'api_timeout', 'api_server_error', 'api_error',
    'structured_output_validation', 'model_behavior_error', 'agent_execution_limit',
    'application_budget_limit', 'tool_execution_failure', 'guardrail_rejection',
    'clinical_review_rejection', 'execution_timeout', 'execution_cancelled',
    'configuration_error', 'unknown_error']
Status = Literal['started', 'completed', 'failed', 'abstained', 'partially_completed', 'not_run']
Tool = Literal['run_risk_explanation', 'run_nutrition_education', 'get_explanation_context',
    'get_nutrition_reference', 'get_clinical_review_evidence']
APIErrorCode = Literal['invalid_api_key', 'model_not_found', 'insufficient_quota',
    'rate_limit_exceeded', 'unsupported_parameter', 'invalid_json_schema',
    'invalid_value', 'context_length_exceeded', 'server_error']
APIErrorParam = Literal['model', 'temperature', 'max_output_tokens', 'max_tokens',
    'response_format', 'text.format', 'tools', 'reasoning.effort', 'service_tier']

# Only application-owned constants may cross the diagnostic boundary. In particular,
# no raw exception strings or arbitrary model-supplied tool names are persisted.
SAFE_CODES = frozenset('''unknown_error invalid_model_configuration invalid_request
    invalid_output_schema invalid_nutrition_schema request_mismatch required_tool_not_called
    prediction_reference_mismatch warnings_missing_or_modified incorrect_abstention_reason
    abstention_contains_claims unsupported_narrative explanation_requires_abstention
    unexpected_abstention_reason no_evidence_claims duplicate_feature_claim unsupported_feature
    claim_or_evidence_mismatch sdk_output_guardrail invalid_agent_output max_turns_exceeded
    execution_timeout agent_execution_failed nutrition_execution_failed
    tool_scope_violation tool_call_limit evidence_retrieval_failed nutrition_retrieval_failed
    clinical_review_failed clinical_review_timeout invalid_clinical_review
    live_run_already_stopped live_model_call_limit live_timeout live_token_limit
    live_input_reservation_limit live_cost_limit live_usage_unavailable live_reservation_exceeded
    live_tool_limit live_tool_surface_violation live_request_cancelled_usage_unknown
    live_request_timeout_usage_unknown live_request_failed_usage_unknown live_preflight_failed
    total_tool_limit_exceeded token_budget_exceeded parallel_tool_calls_rejected
    unauthorized_tool_call invalid_delegation_arguments model_execution_failed
    request_context_mismatch specialist_execution_failed specialist_validation_failed
    unauthorized_delegation delegation_limit_exceeded source_unavailable delegation_order_violation
    workflow_boundary_failed specialist_cancelled specialist_timeout source_context_unavailable
    invalid_delegation_receipt orchestrator_turn_limit_exceeded workflow_timeout
    invalid_orchestrator_output orchestrator_execution_failed final_validation_failed
    delegation_not_completed deterministic_validation_failed review_payload_mismatch
    clinical_review_unavailable review_policy_mismatch clinical_review_requires_human source_review_validation_failed
    demo_release_rejected released safe_abstention_no_clinical_content
    diagnostics_storage_failed diagnostics_recording_failed diagnostics_truncated'''.split()) | frozenset(
        'nutrition_mismatch:' + field for field in '''source_policy exercise_policy_version visit_id
        selected_diagnosis clinical_context prediction_id prediction_run_id document_id source_version
        approval_scope status abstention_reason narrative recommendations citations missing_evidence_warnings
        conditions_requiring_provider_review guidance_type is_synthetic'''.split())


def safe_codes(codes):
    return tuple(dict.fromkeys(code if isinstance(code, str) and code in SAFE_CODES else 'unknown_error'
        for code in codes))


class DiagnosticEvent(FrozenRecord):
    schema_version: Literal[1] = 1
    workflow_id: UUID
    sequence: int = Field(ge=1)
    timestamp: AwareDatetime
    component: Component
    stage: Stage
    status: Status
    elapsed_ms: float = Field(ge=0)
    duration_ms: float | None = Field(default=None, ge=0)
    tool: Tool | None = None
    reviewed_component: Literal['risk', 'nutrition'] | None = None
    validation_passed: bool | None = None
    error_category: Category | None = None
    http_status: int | None = Field(default=None, ge=100, le=599)
    request_id: str | None = Field(default=None, pattern=r'^req_[a-fA-F0-9]{16,64}$')
    api_error_code: APIErrorCode | None = None
    api_error_param: APIErrorParam | None = None
    failure_codes: tuple[str, ...] = ()
    api_attempted: bool | None = None
    api_response_received: bool | None = None
    model_response_received: bool | None = None
    model_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    reserved_cost_usd: float | None = Field(default=None, ge=0)
    usage_known: bool | None = None
    payload_utf8_bytes: int | None = Field(default=None, ge=0)
    input_token_reservation: int | None = Field(default=None, ge=0)
    requested_max_output_tokens: int | None = Field(default=None, ge=1)
    reasoning_effort: Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh'] | None = None
    verbosity: Literal['low', 'medium', 'high'] | None = None
    model_version: str | None = Field(default=None, pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$')
    accumulated_cost_usd: float | None = Field(default=None, ge=0)
    outstanding_reserved_usd: float | None = Field(default=None, ge=0)
    released_reservation_usd: float | None = Field(default=None, ge=0)
    next_request_reservation_usd: float | None = Field(default=None, ge=0)
    remaining_cost_budget_usd: float | None = None
    remaining_token_budget: int | None = None
    released: bool | None = None
    exercise_only: bool | None = None
    review_status: Literal['passed', 'flagged', 'blocked', 'source_verified'] | None = None

    @field_validator('failure_codes')
    @classmethod
    def reject_unknown_codes(cls, value):
        if any(code not in SAFE_CODES for code in value):
            raise ValueError('Only application diagnostic codes are permitted')
        return value


class DiagnosticRun(FrozenRecord):
    schema_version: Literal[1] = 1
    workflow_id: UUID
    status: Status
    events: tuple[DiagnosticEvent, ...]
