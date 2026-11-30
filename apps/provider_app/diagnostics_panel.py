"""Explicit local developer view; exports only the constrained diagnostic schema."""
import streamlit as st

from maternal_risk_ai.data_access.diagnostic_store import DiagnosticStore
from maternal_risk_ai.schemas.diagnostics import DiagnosticRun
from maternal_risk_ai.services.diagnostics import diagnostics_enabled


def diagnostic_rows(run):
    first = next((e.sequence for e in run.events if e.status == 'failed'), None)
    return [{'Sequence': e.sequence, 'Earliest recorded failure': e.sequence == first,
        'Timestamp (UTC)': e.timestamp.isoformat(), 'Component': e.component, 'Stage': e.stage,
        'Status': e.status, 'Tool': e.tool, 'Reviewed component': e.reviewed_component,
        'Failure codes': ', '.join(e.failure_codes), 'Error category': e.error_category,
        'HTTP status': e.http_status, 'OpenAI request ID': e.request_id,
        'API error code': e.api_error_code, 'API parameter': e.api_error_param,
        'Provider adapter attempted': e.api_attempted, 'API response received': e.api_response_received,
        'Model response returned': e.model_response_received, 'Validation passed': e.validation_passed,
        'Released': e.released, 'Exercise only': e.exercise_only, 'Review status': e.review_status,
        'Elapsed ms': round(e.elapsed_ms, 2), 'Duration ms': e.duration_ms,
        'Input tokens': e.input_tokens, 'Output tokens': e.output_tokens,
        'Usage known': e.usage_known, 'Estimated cost USD': e.estimated_cost_usd,
        'Tool payload bytes': e.payload_utf8_bytes, 'Input token reservation': e.input_token_reservation,
        'Output token cap': e.requested_max_output_tokens,
        'Reasoning effort override': e.reasoning_effort, 'Verbosity override': e.verbosity,
        'Configured model': e.model_version,
        'Accumulated cost USD': e.accumulated_cost_usd, 'Outstanding reserved USD': e.outstanding_reserved_usd,
        'Released reservation USD': e.released_reservation_usd, 'Request reservation USD': e.next_request_reservation_usd,
        'Remaining cost budget USD': e.remaining_cost_budget_usd, 'Remaining token budget': e.remaining_token_budget,
        'Reserved cost USD': e.reserved_cost_usd} for e in run.events]


def render_diagnostics(settings, result=None):
    if not diagnostics_enabled(settings):
        return
    with st.expander('Developer Diagnostics — Local Testing Only'):
        st.caption('Application-owned sanitized events. No prompts, clinical records, API keys, or raw exception messages. '
            'A provider-adapter attempt is not proof of HTTP delivery; unknown usage is not zero cost.')
        response = getattr(result, 'response', result)
        current = None
        if response is not None and response.execution.diagnostics:
            current = DiagnosticRun(workflow_id=response.execution.workflow_id, status=response.status,
                events=response.execution.diagnostics)
            if response.execution.diagnostic_storage_status == 'failed':
                st.warning('Diagnostic storage failed. Current events are available in memory; download them before restarting.')
        store = None
        try:
            store = DiagnosticStore(retention_days=settings.diagnostics_retention_days,
                max_runs=settings.diagnostics_max_runs)
            store.prune()
            saved = list(store.recent())
        except Exception:
            saved = []
            st.warning('Local diagnostic storage is unavailable. Sensitive error details are withheld.')
        current_id = str(current.workflow_id) if current else None
        choices = list(dict.fromkeys(([current_id] if current_id else []) + saved))
        if not choices:
            st.info('No diagnostic runs recorded yet. Diagnostics cannot reconstruct earlier runs.')
            return
        if current_id and st.session_state.get('diagnostic_current_result') != current_id:
            st.session_state['diagnostic_workflow'] = current_id
            st.session_state['diagnostic_current_result'] = current_id
        if st.session_state.get('diagnostic_workflow') not in choices:
            st.session_state['diagnostic_workflow'] = choices[0]
        selected = st.selectbox('Diagnostic workflow ID', choices, key='diagnostic_workflow')
        run = current if selected == current_id else None
        if run is None and store is not None:
            try:
                run = store.get(selected)
            except Exception:
                st.error('The stored diagnostic record could not be read.')
        if run is None:
            return
        st.write(f'Workflow ID: {run.workflow_id} · Overall execution status: {run.status}')
        if run.status == 'started':
            st.warning('No terminal event was saved. The run may still be active or may have been interrupted.')
        first = next((e for e in run.events if e.status == 'failed'), None)
        if first:
            st.error(f'Earliest recorded failure: event {first.sequence} · {first.component} · {first.stage} · '
                f'{first.error_category or "unknown_error"}')
        if any(e.usage_known is False for e in run.events if e.stage == 'api'):
            st.warning('API usage is unknown for at least one attempted request. Charges may have occurred.')
        api = [e for e in run.events if e.stage == 'api' and e.status != 'started']
        st.write(f'Known estimated API cost: ${sum(e.estimated_cost_usd or 0 for e in api):.6f} · '
            f'Unknown-usage reservations: ${sum(e.reserved_cost_usd or 0 for e in api):.6f}')
        st.dataframe(diagnostic_rows(run), hide_index=True, width='stretch')
        st.download_button('Download sanitized diagnostic JSON', run.model_dump_json(indent=2),
            file_name=f'diagnostics-{run.workflow_id}.json', mime='application/json', on_click='ignore')
        st.caption(f'Retention: {settings.diagnostics_retention_days} days; at most {settings.diagnostics_max_runs} runs. '
            'Deleting diagnostics does not change clinical evidence or provider responses.')
        with st.form('delete_diagnostic_run', clear_on_submit=True):
            confirmed = st.checkbox('Delete the saved diagnostic record for this workflow only.')
            delete = st.form_submit_button('Delete saved diagnostics', disabled=store is None or selected not in saved)
        if delete and confirmed and store is not None:
            try:
                store.delete(selected)
                st.success('Saved diagnostic record deleted. Current in-memory results remain until the selection or session changes.')
            except Exception:
                st.error('The diagnostic record could not be deleted.')
