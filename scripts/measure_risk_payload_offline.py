"""Measure real SDK risk-tool/request serialization with scripted models, no API client."""
import asyncio
import json

from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.demo_models.risk import ScriptedRiskModel
from maternal_risk_ai.services.agent_service import explain_risk
from maternal_risk_ai.services.live_budget import prompt_token_reservation
from maternal_risk_ai.services.provider_dashboard import load_resources


class MeasuringModel(ScriptedRiskModel):
    def __init__(self):
        super().__init__()
        self.measurements = []

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kwargs):
        reservation = prompt_token_reservation(system_instructions, input, tools, output_schema, handoffs, kwargs)
        result = await super().get_response(system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kwargs)
        # This is an offline heuristic, not tokenizer output or provider usage.
        output_text = ''.join(c.text for item in result.output if item.type == 'message' for c in item.content if c.type == 'output_text')
        tool_outputs = [item['output'] for item in input if isinstance(item, dict)
            and item.get('type') == 'function_call_output'] if isinstance(input, list) else []
        self.measurements.append(dict(request_serialized_utf8_bytes=reservation-4096,
            request_token_estimate=round((reservation-4096)/4), conservative_input_reservation=reservation,
            tool_payload_utf8_bytes=len(tool_outputs[-1].encode('utf-8')) if tool_outputs else 0,
            structured_output_utf8_bytes=len(output_text.encode('utf-8')),
            structured_output_token_estimate=round(len(output_text.encode('utf-8'))/4)))
        return result


async def measure():
    resources = load_resources()
    results = []
    for visit, outcome in [('PG00001_V05', 'gdm'), ('PG00001_V07', 'preeclampsia')]:
        for compact in (False, True):
            model = MeasuringModel()
            result = await explain_risk(resources.repository, resources.dictionary,
                visit_id=visit, selected_outcome=outcome, prediction_run_id='RUN_'+visit,
                model=model, settings=Settings(_env_file=None, openai_api_key=None,
                    live_api_enabled=False, risk_agent_compact_evidence=compact))
            assert result.status == 'explained'
            results.append(dict(outcome=outcome, representation='compact' if compact else 'full',
                result=result.status, model_calls=model.calls, requests=model.measurements))
    return dict(mode='offline_scripted_only', token_estimate_method='serialized UTF-8 bytes / 4; approximate, not billing tokens', results=results)


if __name__ == '__main__':
    print(json.dumps(asyncio.run(measure()), indent=2))
