"""Deterministic SDK Model substitute: only the LLM boundary is replaced."""
import copy
import json

from agents import Model, ModelResponse
from agents.usage import Usage
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText


def draft_from_tool(payload: dict, request: dict) -> dict:
    if payload.get("required_abstention"):
        return copy.deepcopy(payload["required_abstention"])
    context = payload["context"]
    prediction = next(p for p in context["predictions"] if p["outcome_name"] == request["selected_outcome"])
    claims = copy.deepcopy(payload["allowed_claims"])
    return {
        "visit_id": request["visit_id"], "selected_outcome": request["selected_outcome"],
        "prediction_id": prediction["prediction_id"], "prediction_run_id": context["prediction_run_id"],
        "status": "explained", "abstention_reason": None,
        "narrative": payload["narrative_introduction"] + "\n" + "\n".join(c["text"] for c in claims),
        "contributing_features": claims, "warnings": copy.deepcopy(payload["required_warnings"]),
        "is_synthetic": True, "clinically_validated": False,
    }


class ScriptedRiskModel(Model):
    """Emit a real SDK tool call, then JSON output constructed from its real result.

    Optional mutations deliberately violate the evidence contract. Nothing here
    replaces Runner, the tool, the repository, Pydantic, or either guardrail pass.
    """
    def __init__(self, mutate=None, *, tool_args=None, repeat_tool=False, direct_output=None, malformed=False):
        self.mutate = mutate
        self.tool_args = tool_args
        self.repeat_tool = repeat_tool
        self.direct_output = direct_output
        self.malformed = malformed
        self.calls = 0
        self.last_payload = None
        self.received_output_schema = False

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kwargs):
        self.calls += 1
        self.received_output_schema = output_schema is not None
        assert [tool.name for tool in tools] == ["get_explanation_context"]
        assert not handoffs and kwargs.get("conversation_id") is None
        assert model_settings.store is False
        assert model_settings.parallel_tool_calls is False
        assert output_schema is not None and output_schema.is_strict_json_schema()
        if isinstance(input, str):
            request = json.loads(input)
            outputs = []
        else:
            user = next(i for i in input if isinstance(i, dict) and i.get("role") == "user")
            request = json.loads(user["content"])
            outputs = [i for i in input if isinstance(i, dict) and i.get("type") == "function_call_output"]
        if self.direct_output is not None:
            return self._message(json.dumps(self.direct_output))
        if not outputs or self.repeat_tool:
            args = self.tool_args or {"visit_id": request["visit_id"], "prediction_run_id": request["prediction_run_id"]}
            return ModelResponse(
                output=[ResponseFunctionToolCall(
                    type="function_call", name="get_explanation_context", call_id=f"mock_call_{self.calls}",
                    arguments=json.dumps(args),
                )], usage=Usage(requests=1, input_tokens=10, output_tokens=5, total_tokens=15),
                response_id=f"mock_response_{self.calls}",
            )
        self.last_payload = json.loads(outputs[-1]["output"])
        draft = draft_from_tool(self.last_payload, request)
        if self.mutate:
            self.mutate(draft, self.last_payload)
        return self._message("invalid json" if self.malformed else json.dumps(draft))

    def _message(self, text):
        return ModelResponse(
            output=[ResponseOutputMessage(
                id=f"mock_message_{self.calls}", type="message", role="assistant", status="completed",
                content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
            )], usage=Usage(requests=1, input_tokens=10, output_tokens=5, total_tokens=15),
            response_id=f"mock_response_{self.calls}",
        )

    async def stream_response(self, *args, **kwargs):
        raise NotImplementedError("Streaming is not used by this milestone")
        yield  # Make this the SDK's required async iterator interface.
