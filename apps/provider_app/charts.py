"""Plotly views of immutable source values. Float conversion is display-only."""
import plotly.graph_objects as go

from maternal_risk_ai.schemas.prediction import OUTCOMES

LABELS = {
    'gdm': 'Gestational Diabetes Mellitus',
    'preeclampsia': 'Preeclampsia',
    'emergency_cesarean': 'Emergency Cesarean Delivery',
    'lga_macrosomia': 'LGA/Macrosomia',
}
COLORS = ('#186b87', '#8561a8', '#c87932', '#398268')


def longitudinal_chart(history, selected_visit_id):
    figure = go.Figure()
    for outcome, color in zip(OUTCOMES, COLORS):
        x, y, metadata = [], [], []
        for visit, context in history:
            prediction = next(p for p in context.predictions if p.outcome_name == outcome) if context else None
            x.append(float(visit.gestational_age_weeks))
            y.append(float(prediction.predicted_probability) if prediction and prediction.prediction_status == 'scored' else None)
            metadata.append([visit.visit_id, context.prediction_run_id if context else 'No prediction run',
                prediction.prediction_status if prediction else 'no_prediction',
                str(prediction.predicted_probability) if prediction and prediction.predicted_probability is not None else 'Not scored',
                prediction.risk_category if prediction else None,
                prediction.model_version if prediction else None,
                prediction.prediction_timestamp.isoformat() if prediction else None])
        figure.add_trace(go.Scatter(x=x, y=y, name=LABELS[outcome], mode='lines+markers',
            connectgaps=False, line={'color': color}, customdata=metadata,
            hovertemplate='%{customdata[0]} · %{x} weeks<br>Run: %{customdata[1]}<br>Status: %{customdata[2]}'
                '<br>Probability: %{customdata[3]}<br>Category: %{customdata[4]}'
                '<br>Model: %{customdata[5]}<br>Predicted at: %{customdata[6]}<extra>%{fullData.name}</extra>'))
    selected = next(v for v, _ in history if v.visit_id == selected_visit_id)
    figure.add_vline(x=float(selected.gestational_age_weeks), line_dash='dot', line_color='#444',
        annotation_text=f'Selected: {selected_visit_id}')
    figure.update_layout(xaxis_title='Gestational age (weeks)', yaxis_title='Predicted probability',
        yaxis={'range': [0, 1], 'tickformat': '.0%'}, legend_title_text='Click an outcome to show/hide',
        template='plotly_white', height=440, margin={'l': 20, 'r': 20, 't': 40, 'b': 20})
    return figure


def shap_rows(prediction):
    return [{'Rank': d.rank, 'Feature': d.feature_name,
        'Recorded value': 'Missing' if d.feature_value is None else str(d.feature_value),
        'Contribution': str(d.shap_value), 'Direction': d.direction,
        'Scale': d.shap_scale, 'Mock imputation': d.used_mock_imputation,
        'Prediction ID': d.prediction_id} for d in prediction.top_5_shap]


def shap_chart(prediction):
    rows = shap_rows(prediction)
    figure = go.Figure(go.Bar(x=[float(d.shap_value) for d in prediction.top_5_shap],
        y=[d.feature_name for d in prediction.top_5_shap], orientation='h',
        marker_color=['#c87932' if d.direction == 'increases' else '#186b87' for d in prediction.top_5_shap],
        customdata=[[r['Recorded value'], r['Contribution'], r['Direction'], r['Mock imputation']] for r in rows],
        hovertemplate='%{y}<br>Recorded: %{customdata[0]}<br>Contribution: %{customdata[1]}'
            '<br>Direction: %{customdata[2]}<br>Mock imputation: %{customdata[3]}<extra></extra>'))
    figure.update_layout(xaxis_title='Supplied contribution (log odds)', yaxis={'autorange': 'reversed'},
        template='plotly_white', height=330, margin={'l': 20, 'r': 20, 't': 20, 'b': 20})
    return figure
