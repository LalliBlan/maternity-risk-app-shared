"""Provider display components. Never display rejected drafts or raw review quotes."""
import streamlit as st

from apps.provider_app.charts import LABELS, shap_chart, shap_rows
from maternal_risk_ai.schemas.live_execution import LiveExecutionResult

EXERCISE_NUTRITION_LABEL = 'Exercise-only nutrition education. Sources have not been clinically approved.'


def prediction_cards(context):
    for column, prediction in zip(st.columns(4), context.predictions):
        with column, st.container(border=True):
            st.markdown(f'**{LABELS[prediction.outcome_name]}**')
            st.metric('Probability (0–1)', str(prediction.predicted_probability)
                if prediction.prediction_status == 'scored' else 'Not scored')
            st.write(f'Category: {prediction.risk_category or "Not assigned"}')
            st.write(f'Status: {prediction.prediction_status}')
            st.caption(f'Model: {prediction.model_version}')
            st.caption(f'Prediction timestamp: {prediction.prediction_timestamp.isoformat()}')
            st.caption(f'Masking: {prediction.status_reason or "None"}')


def raw_shap(prediction, dictionary):
    st.subheader('Supplied SHAP evidence')
    if prediction.prediction_status != 'scored':
        st.info(f'{prediction.prediction_status}: {prediction.status_reason}. No scored-risk SHAP explanation is available.')
        return
    st.caption('Synthetic mock contributions in log odds. Associations are not causal effects or percentage-point changes.')
    st.plotly_chart(shap_chart(prediction), width='stretch', key='shap_chart')
    rows = shap_rows(prediction)
    for row in rows:
        definition = dictionary.get(row['Feature'])
        row['Definition'] = definition.definition
        row['Unit'] = definition.unit
    st.dataframe(rows, hide_index=True, width='stretch')
    st.caption(f'Supplied baseline (logit): {prediction.base_value_logit} · '
        f'Other-feature residual (logit): {prediction.other_features_contribution_logit}. '
        'Top-five contributors omit other model inputs. Missing raw values are not observed measurements.')


def response_tabs(result, *, offline, recorded=False):
    response = result.response if isinstance(result, LiveExecutionResult) else result
    st.subheader('Multi-agent analysis')
    if recorded:
        st.warning('Recorded live OpenAI demonstration — historical output, revalidated locally; no new API calls or fresh clinical review.')
    st.caption(f'Visit: {response.visit_id} · Prediction run: {response.prediction_run_id} · '
        f'Outcome: {response.selected_outcome} · Workflow: {response.request_type}')
    if offline:
        st.warning('Newly executed mocked SDK workflow — not a replay or a live model response. '
            'Clinical review decisions are scripted and do not establish clinical safety.')
    st.write(f'Final response status: {response.status}')
    decisions = {d.component: d for d in response.release_decisions}
    for decision in response.release_decisions:
        st.write(f'{decision.component}: {"Released" if decision.released else "Withheld"} — {decision.reason}')
        if decision.exercise_only:
            st.warning(EXERCISE_NUTRITION_LABEL)
        if decision.released and decision.review_policy=='source_only_demo':
            st.warning('Source verified — clinical safety not assessed')
    risk_tab, nutrition_tab, review_tab, coordinator_tab = st.tabs([
        'Risk Explainability Agent', 'Nutrition Recommendations Agent', 'Clinical Safety/Review Agent', 'Orchestrator'])
    with risk_tab:
        value = response.risk_explanation
        if value and decisions.get('risk') and decisions['risk'].released:
            st.write(f'Status: {value.status}')
            if value.explanation:
                st.text(value.explanation.narrative)
                if value.explanation.abstention_reason:
                    st.info(f'Abstention: {value.explanation.abstention_reason}')
                if value.explanation.contributing_features:
                    st.dataframe([{'Feature': c.feature_name, 'Recorded value': str(c.feature_value),
                        'Contribution': str(c.shap_value), 'Direction': c.direction,
                        'Evidence': c.evidence.model_dump_json()} for c in value.explanation.contributing_features],
                        hide_index=True, width='stretch')
            for warning in value.warnings:
                st.warning(f'{warning.code}: {", ".join(warning.feature_names)}')
            if value.authoritative_prediction and value.authoritative_prediction.prediction_status=='scored':
                st.plotly_chart(shap_chart(value.authoritative_prediction),width='stretch',key='released_risk_shap')
        else:
            st.info('No released risk narrative. See workflow and release status for the reason.')
    with nutrition_tab:
        value = response.nutrition
        if value and decisions.get('nutrition') and decisions['nutrition'].released and value.output:
            output = value.output
            st.write(f'Diagnosis: {output.selected_diagnosis} · Context: {output.clinical_context} · Status: {output.status}')
            st.caption(f'Document: {output.document_id or "Unavailable"} · Source version: {output.source_version or "Unavailable"} · '
                f'Effective source policy: {output.source_policy} · Exercise version: {output.exercise_policy_version or "None"}')
            if output.source_policy == 'demo':
                st.warning(EXERCISE_NUTRITION_LABEL)
            st.info('General nutrition education; not personalized clinical treatment.')
            st.text(output.narrative)
            if output.abstention_reason:
                st.info(f'Abstention: {output.abstention_reason}')
                if output.source_policy == 'strict' and output.abstention_reason == 'unapproved_reference':
                    st.info('Strict mode requires approved references. For a local exercise, explicitly choose '
                        'Demo — Exercise Only under Nutrition source policy at the top of the sidebar and generate a new analysis. '
                        'Offline Demo alone does not enable nutrition exercise references.')
            for warning in output.missing_evidence_warnings:
                st.warning(warning)
            for item in output.recommendations:
                st.text(item.text)
                st.caption(f'{item.recommendation_id} · {item.document_id} · {item.source_version} · '
                    f'{item.source_locator} · Citations: {", ".join(item.citation_ids)}')
                st.text(item.evidence_characterization)
            for citation in output.citations:
                st.text(f'{citation.citation_id}: {citation.bibliographic_text}\n{citation.url}\n'
                    f'Locator: {citation.source_locator}; verification: {citation.verification_status}')
            for condition in output.conditions_requiring_provider_review:
                st.warning(f'Provider review — {condition.restriction_id}: {condition.text} ({condition.source_locator})')
        else:
            st.info('No released nutrition content. See workflow and release status for the reason.')
    with review_tab:
        st.dataframe([d.model_dump(mode='json') for d in response.release_decisions],hide_index=True,width='stretch')
        st.caption('Review findings are shown without reproducing potentially unsafe statements.')
        for review_result in response.clinical_reviews:
            if review_result.source_review is not None:
                source_review = review_result.source_review
                st.warning(source_review.label)
                st.caption(f'Nutrition · Document: {source_review.document_id} · Source version: {source_review.source_version} · '
                    f'Knowledge base: {source_review.knowledge_base_version} · Policy: {source_review.policy_version}')
                st.write('Deterministic source and grounding checks only. No LLM clinical-language assessment was performed.')
                continue
            review = review_result.review
            if review:
                st.write(f'{review.reviewed_component}: {review.status} · Human review required: {review.human_review_required}')
                st.caption(f'Review: {review.review_id} · Model: {review.model_version} · Policy: {review.review_policy_version}')
                if not review.findings:
                    st.write('No findings returned.')
                for finding in review.findings:
                    st.warning(f'{finding.severity}: {finding.category} — {finding.explanation}')
                    st.caption(f'Statement ID: {finding.statement_id}; evidence IDs: {", ".join(finding.evidence_ids)}')
            else:
                st.error(f'Review unavailable or failed: {review_result.failure_code or "review_failed"}')
            st.caption(f'Application validation checked: {review_result.execution.application_validation_checked}')
        if not response.clinical_reviews:
            st.info('No clinical review output. Safe abstentions contain no clinical advice; failed workflows may not reach review.')
        for warning in response.validation_warnings:
            st.write(warning)
    with coordinator_tab:
        st.write(f'Requested workflow: {response.request_type} · Final status: {response.status}')
        st.dataframe([s.model_dump(mode='json') for s in response.agent_statuses], hide_index=True, width='stretch')
        for reason in (*response.abstention_reasons, *response.execution.failure_codes):
            st.write(reason)
        st.caption(f'Workflow ID: {response.execution.workflow_id} · Model calls: {response.execution.model_calls} · '
            f'Tool calls: {response.execution.total_tool_calls}')
        st.write(f'Total workflow latency: {response.execution.latency_ms/1000:.2f} seconds')
        usage = result.cost if isinstance(result,LiveExecutionResult) else response.execution
        st.write(f'Input tokens: {usage.input_tokens} · Output tokens: {usage.output_tokens}')
        st.dataframe([{'Sequence':e.sequence,'Agent':e.component,'Stage':e.stage,'Tool':e.tool,'Status':e.status}
            for e in response.execution.diagnostics if e.stage in ('delegation','tool')],hide_index=True,width='stretch')
        if isinstance(result, LiveExecutionResult):
            st.dataframe([p.model_dump(mode='json') for p in result.cost.agent_pricing],hide_index=True,width='stretch')
            st.write(f'Observed estimated API cost: ${result.cost.observed_estimated_cost_usd}; '
                f'unknown-usage reservation: ${result.cost.unknown_usage_reserved_usd}')
