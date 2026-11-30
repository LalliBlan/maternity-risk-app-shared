"""Explicit local save/replay controls, separate from paid execution."""
import streamlit as st
from maternal_risk_ai.data_access.demo_store import DemoStore
from maternal_risk_ai.services.demo_recordings import save_recording, replay_recording, selection_identity


def replay_controls(resources, selection, settings):
    st.info('Recorded live OpenAI demonstration — replay makes no API calls and is not a new live execution.')
    try:
        store = DemoStore()
        records = []
        invalid = 0
        for identifier in store.identifiers():
            try:
                record = store.get(identifier)
                if selection_identity(record.selection)==selection_identity(selection):
                    records.append(record)
            except Exception:
                invalid += 1
        if invalid:
            st.warning('Some local recordings failed integrity or schema checks and were excluded.')
    except Exception:
        st.error('Local recordings are unavailable; sensitive error details are withheld.')
        return
    if not records:
        st.info('No saved live recording matches this visit, outcome, workflow, and nutrition policy.')
        return
    choices = {str(r.run_id):r for r in sorted(records,key=lambda r:r.recorded_at,reverse=True)}
    if st.session_state.get('recorded_workflow') not in choices:
        st.session_state.pop('recorded_workflow',None)
    def clear_recorded_response():
        st.session_state.pop('analysis_result',None)
        st.session_state.pop('replay_metadata',None)
    identifier = st.selectbox('Recorded workflow',list(choices),key='recorded_workflow',on_change=clear_recorded_response,
        format_func=lambda value:f'{choices[value].recorded_at.isoformat()} · {value}')
    if st.button('Replay validated recording'):
        st.session_state.pop('analysis_result',None)
        try:
            record = replay_recording(resources,selection,settings,identifier,store=store)
            st.session_state['analysis_result'] = record.result
            st.session_state['replay_metadata'] = dict(run_id=str(record.run_id),recorded_at=record.recorded_at.isoformat(),
                prediction_model_version=record.prediction_model_version,source_policy_version=record.source_policy_version,
                models={p.agent:p.model for p in record.result.cost.agent_pricing})
        except Exception:
            st.error('Recording withheld: selection, source integrity, grounding, or current release checks failed.')


def save_controls(resources, selection, settings, result):
    if (not settings.presentation_mode_enabled or settings.app_env not in ('local','development','test')
            or selection.execution_mode!='live' or result.response.status!='completed'):
        return
    if st.button('Save validated live demonstration'):
        try:
            record = save_recording(resources,selection,settings,result)
            st.success(f'Saved released live demonstration: {record.run_id}')
        except FileExistsError:
            st.info('This live workflow is already saved.')
        except Exception:
            st.error('Recording not saved: completed live provenance and current release validation are required.')
