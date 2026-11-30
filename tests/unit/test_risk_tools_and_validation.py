"""Pure retrieval/validation contracts and opt-in boundaries, without an LLM."""
import asyncio
import json
import os
import subprocess
import sys

import pytest
from agents.tool_context import ToolContext
from pydantic import ValidationError

from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.data_access.repository import RepositoryError
from maternal_risk_ai.guardrails.explanation_validation import (
    allowed_claims, narrative_for, required_warnings, validate_explanation,
)
from maternal_risk_ai.live_explain import run_live
from maternal_risk_ai.schemas.agent_output import ExplanationRequest, RiskExplanationDraft
from maternal_risk_ai.tools.risk_tools import RiskToolContext, get_explanation_context, retrieve_explanation_context


def test_underlying_retrieval_matches_repository(repository):
    assert retrieve_explanation_context(repository, "PG00001_V05") == repository.get_explanation_context("PG00001_V05")


def test_underlying_retrieval_rejects_wrong_visit(repository):
    class WrongRepository:
        def get_explanation_context(self, *args):
            return repository.get_explanation_context("PG00001_V05")
    with pytest.raises(RepositoryError):
        retrieve_explanation_context(WrongRepository(), "PG00002_V05")


def test_pure_validation_rejects_extra_probability_field(repository, feature_dictionary):
    context = repository.get_explanation_context("PG00001_V05")
    request = ExplanationRequest(visit_id=context.visit_id, selected_outcome="gdm")
    claims = allowed_claims(context, request, feature_dictionary)
    draft = RiskExplanationDraft(
        visit_id=context.visit_id, selected_outcome="gdm", prediction_id=context.predictions[0].prediction_id,
        prediction_run_id=context.prediction_run_id, status="explained", abstention_reason=None,
        narrative=narrative_for(claims), contributing_features=claims,
        warnings=required_warnings(context, request), is_synthetic=True, clinically_validated=False,
    )
    assert validate_explanation(draft, request, context, feature_dictionary, evidence_was_retrieved=True).accepted
    invalid = draft.model_dump() | {"predicted_probability": "0.999"}
    assert not validate_explanation(invalid, request, context, feature_dictionary, evidence_was_retrieved=True).accepted
    with pytest.raises(ValidationError):
        draft.contributing_features[0].shap_value = "123"


def test_tool_caches_and_limits_retrieval(repository, feature_dictionary):
    class CountingRepository:
        calls = 0
        def get_explanation_context(self, *args):
            self.calls += 1
            return repository.get_explanation_context(*args)
    counting = CountingRepository()
    state = RiskToolContext(counting, feature_dictionary, ExplanationRequest(visit_id="PG00001_V05", selected_outcome="gdm"))
    args = json.dumps({"visit_id": "PG00001_V05", "prediction_run_id": None})
    wrapper = ToolContext(state, tool_name="get_explanation_context", tool_call_id="unit_call", tool_arguments=args)
    first = asyncio.run(get_explanation_context.on_invoke_tool(wrapper, args))
    second = asyncio.run(get_explanation_context.on_invoke_tool(wrapper, args))
    third = asyncio.run(get_explanation_context.on_invoke_tool(wrapper, args))
    assert first == second and counting.calls == 1
    assert json.loads(third)["error_code"] == "tool_call_limit"
    assert state.evidence is None


def test_tool_cannot_select_unrequested_run(repository, feature_dictionary):
    state = RiskToolContext(repository, feature_dictionary, ExplanationRequest(visit_id="PG00001_V05", selected_outcome="gdm"))
    args = json.dumps({"visit_id": "PG00001_V05", "prediction_run_id": "RUN_PG00001_V05"})
    wrapper = ToolContext(state, tool_name="get_explanation_context", tool_call_id="unit_scope", tool_arguments=args)
    result = asyncio.run(get_explanation_context.on_invoke_tool(wrapper, args))
    assert json.loads(result)["error_code"] == "tool_scope_violation"


@pytest.mark.parametrize("enabled,settings,message", [
    (False, Settings(_env_file=None), "explicit enablement"),
    (True, Settings(_env_file=None, openai_api_key=None), "OPENAI_API_KEY"),
    (True, Settings(_env_file=None, openai_api_key="dummy-test-key", openai_model=None), "OPENAI_MODEL"),
])
def test_live_requires_explicit_opt_in_and_configuration(data_dir, enabled, settings, message):
    with pytest.raises(ValueError, match=message):
        asyncio.run(run_live(enabled=enabled, data_dir=data_dir, visit_id="PG00001_V05", selected_outcome="gdm", settings=settings))


def test_model_name_and_limits_are_environment_configurable(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "configured-test-model")
    monkeypatch.setenv("RISK_AGENT_MAX_TURNS", "4")
    settings = Settings(_env_file=None)
    assert settings.openai_model == "configured-test-model"
    assert settings.risk_agent_max_turns == 4
    with pytest.raises(ValidationError):
        Settings(_env_file=None, risk_agent_max_turns=0)


def test_imports_without_credentials_or_network():
    env = dict(os.environ)
    env.pop("OPENAI_API_KEY", None)
    script = '''
import socket
def deny(*args, **kwargs): raise AssertionError("Unexpected import-time network access")
socket.socket.connect = deny
socket.getaddrinfo = deny
import maternal_risk_ai.agents.risk_explainability
import maternal_risk_ai.tools.risk_tools
import maternal_risk_ai.services.agent_service
import maternal_risk_ai.live_explain
'''
    result = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0, "Credential-free imports failed"
