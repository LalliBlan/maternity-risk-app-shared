"""Real SDK tool/structured-output path, with only model responses substituted."""
import copy
import json

from agents import ModelResponse
from agents.usage import Usage
from openai.types.responses import ResponseFunctionToolCall

from maternal_risk_ai.demo_models.risk import ScriptedRiskModel


class ScriptedNutritionModel(ScriptedRiskModel):
    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kwargs):
        self.calls += 1
        self.received_output_schema = output_schema is not None
        assert [t.name for t in tools] == ["get_nutrition_reference"]
        assert not handoffs and kwargs.get("conversation_id") is None
        assert model_settings.store is False and model_settings.parallel_tool_calls is False
        assert output_schema is not None and output_schema.is_strict_json_schema()
        if isinstance(input, str):
            request = json.loads(input)
            outputs = []
        else:
            request = json.loads(next(i for i in input if isinstance(i, dict) and i.get("role") == "user")["content"])
            outputs = [i for i in input if isinstance(i, dict) and i.get("type") == "function_call_output"]
        if self.direct_output is not None:
            return self._message(json.dumps(self.direct_output))
        if not outputs or self.repeat_tool:
            args = self.tool_args or {
                "visit_id": request["visit_id"], "selected_diagnosis": request["selected_diagnosis"],
                "prediction_run_id": request["prediction_run_id"],
            }
            return ModelResponse(
                output=[ResponseFunctionToolCall(type="function_call", name="get_nutrition_reference",
                    call_id=f"nutrition_mock_{self.calls}", arguments=json.dumps(args))],
                usage=Usage(requests=1, input_tokens=10, output_tokens=5, total_tokens=15),
                response_id=f"nutrition_response_{self.calls}",
            )
        self.last_payload = json.loads(outputs[-1]["output"])
        draft = copy.deepcopy(self.last_payload["permitted_output"])
        if self.mutate:
            self.mutate(draft, self.last_payload)
        return self._message("not json" if self.malformed else json.dumps(draft))
