"""Replace only LLM inference; parent and child SDK runners remain real."""
import json

from agents import ModelResponse
from agents.usage import Usage
from openai.types.responses import ResponseFunctionToolCall

from maternal_risk_ai.demo_models.risk import ScriptedRiskModel


class ScriptedOrchestratorModel(ScriptedRiskModel):
    def __init__(self, *, tool_override=None, arguments=None, repeat=False, skip=False, receipt_mutation=None, parallel=False):
        super().__init__()
        self.tool_override, self.arguments = tool_override, arguments
        self.repeat, self.skip, self.receipt_mutation, self.parallel = repeat, skip, receipt_mutation, parallel
        self.inputs = []

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kwargs):
        self.calls += 1
        self.inputs.append(input)
        assert not handoffs and not model_settings.parallel_tool_calls and model_settings.store is False
        assert output_schema.is_strict_json_schema()
        items = [] if isinstance(input, str) else input
        request = json.loads(input if isinstance(input, str) else next(i["content"] for i in items if isinstance(i, dict) and i.get("role") == "user"))
        assert set(request) == {"request_type", "components"}
        outputs = [i for i in items if isinstance(i, dict) and i.get("type") == "function_call_output"]
        for output in outputs:
            assert set(json.loads(output["output"])) == {"component", "status"}
        if (len(outputs) < len(tools) or self.repeat) and not self.skip:
            index = 0 if self.repeat else len(outputs)
            name = self.tool_override or tools[index].name
            call = ResponseFunctionToolCall(type="function_call", name=name,
                arguments=json.dumps(self.arguments if self.arguments is not None else {}), call_id=f"delegate_{self.calls}")
            return ModelResponse(output=[call, call.model_copy(update={"call_id": "parallel"})] if self.parallel else [call],
                usage=Usage(requests=1, input_tokens=10, output_tokens=5, total_tokens=15), response_id=f"manager_{self.calls}")
        receipt = {"delegated_components": request["components"], "status": "delegation_finished"}
        if self.receipt_mutation:
            self.receipt_mutation(receipt)
        return self._message(json.dumps(receipt))
