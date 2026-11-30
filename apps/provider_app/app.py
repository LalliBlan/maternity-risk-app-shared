"""Local provider research dashboard. Network execution requires a paid form submit."""
import asyncio
from pathlib import Path
import sys

# Streamlit runs this file as a script; make the app components importable.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from apps.provider_app.charts import LABELS, longitudinal_chart
from apps.provider_app.components import EXERCISE_NUTRITION_LABEL, prediction_cards, raw_shap, response_tabs
from apps.provider_app.diagnostics_panel import render_diagnostics
from apps.provider_app.recordings import replay_controls, save_controls
from maternal_risk_ai.config.dashboard import DashboardConfigurationError, validate_dashboard_settings
from maternal_risk_ai.schemas.provider import DashboardSelection
from maternal_risk_ai.services import provider_dashboard as service
from maternal_risk_ai.services.diagnostics import DiagnosticsConfigurationError, validate_diagnostics_settings
from maternal_risk_ai.services.showcase import showcase_visits


@st.cache_resource
def resources_for_version(fingerprint):
    return service.load_resources()


def main():
    st.set_page_config(page_title='Maternity Risk GPT', page_icon='🌿', layout='wide',
        initial_sidebar_state='expanded')
    st.title('Maternity Risk GPT')
    st.caption('Provider research dashboard · Synthetic pregnancy cohort')
    st.warning('RESEARCH PROTOTYPE — synthetic data and mock predictions; not clinically validated. Not for patient care.')
    try:
        base = service.load_settings()
        validate_diagnostics_settings(base)
        validate_dashboard_settings(base)
        fingerprint = service.source_fingerprint()
        resources = resources_for_version(fingerprint)
    except (DiagnosticsConfigurationError, DashboardConfigurationError) as error:
        # This exception contains only an application-owned restart instruction.
        st.error(str(error))
        st.stop()
    except Exception:
        st.error('Local configuration or evidence could not be loaded. Check the project settings and source files. Sensitive details are withheld.')
        st.stop()

    with st.sidebar:
        st.header('Nutrition source policy')
        demo_allowed = base.app_env in ('local', 'development', 'test')
        policies = ['strict', 'demo'] if demo_allowed else ['strict']
        # A new session requires explicit consent even if .env enables CLI demo.
        if st.session_state.get('source_policy') not in policies:
            st.session_state['source_policy'] = 'strict'
        policy = st.selectbox('Nutrition source policy', policies, index=0, key='source_policy',
            format_func=lambda value: {'strict': 'Strict — Approved Sources Only',
                'demo': 'Demo — Exercise Only'}[value])
        st.caption('Offline Demo controls mocked models, not nutrition permissions. Select Demo — Exercise Only here to use the existing exercise references.')
        if policy == 'demo':
            st.warning(EXERCISE_NUTRITION_LABEL)
        if not demo_allowed:
            st.info('Nutrition demo is unavailable outside local, development, or test environments.')
        st.header('Synthetic case')
        showcase = {v.visit_id: v for v in showcase_visits(resources.repository)}
        previous = st.session_state.get('showcase_visit')
        if previous and (previous not in showcase or
                st.session_state.get('pregnancy') != showcase[previous].pregnancy_id or
                st.session_state.get('visit') != previous):
            st.session_state['showcase_visit'] = None

        def select_showcase_visit():
            identifier = st.session_state['showcase_visit']
            if identifier is not None:
                st.session_state['pregnancy'] = showcase[identifier].pregnancy_id
                st.session_state['visit'] = identifier

        st.selectbox('Showcase visit', [None, *showcase], key='showcase_visit', on_change=select_showcase_visit,
            format_func=lambda identifier: 'Manual selection' if identifier is None else
                f'{showcase[identifier].pregnancy_id} · {showcase[identifier].gestational_age_weeks} weeks · {identifier}')
        st.caption('Five pregnancies at approximately 28, 32, and 38 weeks. Actual recorded ages are shown. '
            'Selecting a case never executes an agent.')
        pregnancy = st.selectbox('Pregnancy', resources.repository.list_pregnancy_ids(), key='pregnancy')
        visits = resources.repository.list_visits(pregnancy)
        available = [v for v in visits if v.runs]
        if not available:
            st.info('No prediction-bearing visits are available for this pregnancy.')
            st.stop()
        options = [v.visit_id for v in available]
        if st.session_state.get('visit') not in options:
            preferred = f'{pregnancy}_V05'
            st.session_state['visit'] = preferred if preferred in options else options[0]
        by_id = {v.visit_id: v for v in available}
        visit = st.selectbox('Prenatal visit', options, key='visit',
            format_func=lambda identifier: f'{identifier} · {by_id[identifier].gestational_age_weeks} weeks')
        run_options = [r.prediction_run_id for r in by_id[visit].runs]
        if st.session_state.get('prediction_run') not in run_options:
            st.session_state['prediction_run'] = run_options[-1]
        run_id = st.selectbox('Prediction run', run_options, key='prediction_run')
        outcome = st.selectbox('Complication', list(LABELS), format_func=LABELS.get, key='outcome')
        presentation = base.presentation_mode_enabled and demo_allowed
        workflows = {'risk_explanation': 'Risk explanation only', 'nutrition': 'Nutrition only',
            'combined': 'Combined analysis'}
        workflow = st.selectbox('Local presentation workflow' if presentation else 'Workflow',
            list(workflows), index=2, format_func=workflows.get, key='workflow')
        modes = ['offline','live','replay'] if presentation else ['offline','live']
        if st.session_state.get('mode') not in modes:
            st.session_state['mode'] = 'offline'
        mode = st.radio('Execution mode', modes,
            format_func=lambda value: {'offline': 'Offline Demo', 'live': 'Live OpenAI',
                'replay':'Recorded live demonstration'}[value], key='mode')
        review_options = ['full_clinical_review','source_only_demo'] if presentation and policy=='demo' else ['full_clinical_review']
        if st.session_state.get('review_policy') not in review_options:
            st.session_state['review_policy'] = 'full_clinical_review'
        review_policy = st.selectbox('Nutrition review policy', review_options, key='review_policy',
            format_func=lambda value: {'full_clinical_review':'Full clinical review',
                'source_only_demo':'Source only — local demo'}[value])
        if review_policy=='source_only_demo':
            st.warning('Nutrition source verification only — clinical safety will not be assessed. Risk explanations still receive full clinical review.')
        elif len(review_options)==1:
            st.caption('Source-only review requires local presentation mode and Demo — Exercise Only nutrition policy.')
        if not presentation:
            st.caption('Recorded Live Demonstration requires PRESENTATION_MODE_ENABLED=true '
                'and a local, development, or test environment. Offline Demo and Live OpenAI '
                'remain available here; live execution still requires its existing preflight checks.')
    selection = DashboardSelection(pregnancy_id=pregnancy, visit_id=visit, prediction_run_id=run_id,
        selected_outcome=outcome, workflow=workflow, execution_mode=mode, nutrition_policy=policy,
        review_policy=review_policy)
    try:
        config = service.effective_settings(base, selection)
        identity = service.selection_key(selection, config, fingerprint)
        service.invalidate_stale(st.session_state, identity)
        context = service.selected_context(resources, selection)
        history = service.longitudinal_contexts(resources, selection)
    except Exception:
        st.session_state.pop('analysis_result', None)
        st.error('The selected evidence could not be validated. No analysis is available.')
        st.stop()

    st.subheader(f'{pregnancy} · {visit}')
    st.write(f'Gestational age: {context.gestational_age_weeks} weeks · Visit date: {context.visit.visit_started_at.date()}')
    st.caption(f'Prediction run: {context.prediction_run_id} · Evidence cutoff: {context.feature_cutoff_at.isoformat()} · '
        f'Provenance: {context.completeness.status}')
    with st.expander('Pregnancy and visit information'):
        st.caption(f'Pregnancy start: {context.pregnancy.pregnancy_start_date} · Baseline recorded: {context.pregnancy.baseline_recorded_at.isoformat()}')
        st.dataframe([{'Field': f.name, 'Value': 'Missing' if f.value is None else str(f.value)}
            for f in context.pregnancy.values + context.visit.values], hide_index=True, width='stretch')
    prediction_cards(context)
    st.subheader('Longitudinal risk')
    st.caption('One run per visit: latest prediction timestamp; ties use the greatest run ID alphabetically. '
        'The selected visit uses the explicitly selected run. Non-scored visits are gaps; no missing values are interpolated. '
        'Lines connect observed scores only and do not imply intermediate predictions.')
    st.plotly_chart(longitudinal_chart(history, visit), width='stretch', key='longitudinal_chart')
    with st.expander('Timeline run selection and statuses'):
        rows = []
        for visit_option, visit_context in history:
            if visit_context is None:
                rows.append({'Visit': visit_option.visit_id, 'Run': None,
                    'Weeks': str(visit_option.gestational_age_weeks), 'Outcome': 'All outcomes',
                    'Status': 'no_prediction', 'Probability': None})
                continue
            rows.extend({'Visit': visit_option.visit_id, 'Run': visit_context.prediction_run_id,
                'Weeks': str(visit_option.gestational_age_weeks), 'Outcome': p.outcome_name,
                'Status': p.prediction_status, 'Probability': str(p.predicted_probability) if p.predicted_probability is not None else None}
                for p in visit_context.predictions)
        st.dataframe(rows, hide_index=True, width='stretch')
    prediction = next(p for p in context.predictions if p.outcome_name == outcome)
    raw_shap(prediction, resources.dictionary)

    st.subheader('Generate AI Analysis')
    st.caption(f'Effective nutrition source policy: {config.nutrition_source_policy}')
    if policy == 'demo':
        st.warning(EXERCISE_NUTRITION_LABEL)
        st.caption('Citations remain independently unverified. Applicability, grounding, clinical review, and release checks still apply.')
    blocked = False
    if mode == 'offline':
        st.info('Executes the actual SDK tools, orchestration, validation, and release policy with scripted model responses. No OpenAI API calls.')
    elif mode == 'live':
        try:
            preview = service.live_preview(resources, selection, config)
            st.write(f'Model: {preview["model"]} · Initial coordinator reservation: ${preview["first_request_reservation_usd"]} · '
                f'Run estimated-cost cap: ${preview["run_estimated_cost_cap_usd"]}')
            with st.expander('Advanced execution settings', expanded=False):
                st.json(preview)
            reservation = preview['workflow_reservation']
            st.write(f'Full conservative workflow reservation: ${reservation["full_workflow_reservation_usd"]} · '
                f'Normal workflow envelope: ${reservation["normal_workflow_reservation_usd"]}')
            st.caption(reservation['token_note'])
            st.caption('Reservations are recalculated before every request. This first-request amount is not a full-run estimate. '
                'Estimated limits do not guarantee provider billing; a timeout may still incur charges. No automatic retries.')
        except service.LiveConfigurationError as error:
            st.error(str(error))
            blocked = True
        except Exception:
            st.error('Local live preflight failed. No API call was made; sensitive details are withheld.')
            blocked = True
    if mode=='replay':
        replay_controls(resources,selection,config)
        if st.session_state.get('analysis_result') is not None:
            st.json(st.session_state.get('replay_metadata',{}))
            response_tabs(st.session_state['analysis_result'],offline=False,recorded=True)
        render_diagnostics(config,st.session_state.get('analysis_result'))
        return
    # Consume paid consent server-side as well as clearing the browser form.
    # This is reset before widget creation on the post-submission rerun.
    if st.session_state.pop('paid_confirmation_consumed', False):
        st.session_state['paid_confirmation'] = False
    with st.form('generate_analysis', clear_on_submit=True):
        confirmed = st.checkbox('I authorize this single paid OpenAI run within the displayed estimated limits.',
            key='paid_confirmation') if mode == 'live' else False
        submitted = st.form_submit_button('Generate AI Analysis', disabled=blocked, type='primary')
    if submitted:
        st.session_state.pop('analysis_result', None)
        st.session_state.pop('analysis_error', None)
        if mode == 'live' and not confirmed:
            st.session_state['analysis_error'] = 'Confirm this single paid run before execution.'
        else:
            try:
                with st.spinner('Running the selected workflow and mandatory release checks…'):
                    st.session_state['analysis_result'] = asyncio.run(service.execute_analysis(
                        resources, selection, config, paid_confirmed=confirmed))
            except Exception:
                st.session_state['analysis_error'] = 'Analysis could not complete. No content was released. Check local configuration and execution limits; no automatic retry.'
        if mode == 'live':
            st.session_state['paid_confirmation_consumed'] = True
            st.rerun()
    if st.session_state.get('analysis_error'):
        st.error(st.session_state['analysis_error'])
    if st.session_state.get('analysis_result') is not None:
        response_tabs(st.session_state['analysis_result'], offline=mode == 'offline')
        if mode=='live':
            save_controls(resources,selection,config,st.session_state['analysis_result'])
    render_diagnostics(config, st.session_state.get('analysis_result'))


if __name__ == '__main__':
    main()
