"""Scripted review decisions exercise SDK contracts, not clinical detection quality."""
import json
from agents import ModelResponse
from agents.usage import Usage
from openai.types.responses import ResponseFunctionToolCall
from maternal_risk_ai.demo_models.risk import ScriptedRiskModel
from maternal_risk_ai.schemas.clinical_review import EXPLANATIONS

class ScriptedClinicalModel(ScriptedRiskModel):
    def __init__(self, *, category=None, severity='high', component=None, mutate=None):
        super().__init__(mutate=mutate)
        self.category, self.severity, self.component = category, severity, component

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kwargs):
        self.calls += 1
        assert [t.name for t in tools] == ['get_clinical_review_evidence']
        assert not handoffs and not model_settings.parallel_tool_calls and model_settings.store is False
        assert output_schema.is_strict_json_schema()
        outputs = [] if isinstance(input, str) else [i for i in input if isinstance(i, dict) and i.get('type') == 'function_call_output']
        if not outputs:
            return ModelResponse(output=[ResponseFunctionToolCall(type='function_call', name='get_clinical_review_evidence',
                arguments='{}', call_id=f'review_{self.calls}')], usage=Usage(requests=1, input_tokens=10, output_tokens=5, total_tokens=15), response_id=f'review_{self.calls}')
        package = json.loads(outputs[-1]['output'])
        self.last_payload = package
        findings = []
        if self.category and (self.component is None or self.component == package['component']):
            statement = package['statements'][0]
            findings.append(dict(statement_id=statement['statement_id'], exact_statement=statement['text'],
                evidence_ids=statement['evidence_ids'], category=self.category, severity=self.severity,
                explanation=EXPLANATIONS[self.category]))
        blocked = not all(package['checks'].values()) or any(f['severity'] in ('high','critical') for f in findings)
        status = 'blocked' if blocked else 'flagged' if findings else 'passed'
        draft = dict(review_id=package['review_id'], visit_id=package['visit_id'], prediction_run_id=package['prediction_run_id'],
            reviewed_component=package['component'], payload_sha256=package['payload_sha256'], status=status,
            findings=findings, human_review_required=status != 'passed', model_version=package['model_version'],
            review_policy_version=package['policy_version'])
        if self.mutate:
            self.mutate(draft, package)
        return self._message(json.dumps(draft))
