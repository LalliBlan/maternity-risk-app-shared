"""Explicit local combined-run budget and conservative call-envelope preflight."""
from decimal import Decimal
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.config.agent_models import resolve_agent_model, resolve_agent_price


def presentation_settings(settings, workflow):
    if not settings.presentation_mode_enabled or workflow != 'combined':
        return settings
    if settings.app_env not in ('local','development','test'):
        raise ValueError('Presentation execution is restricted to local development')
    # Demo remains an explicit UI/CLI selection, not a consequence of this flag.
    return Settings.model_validate(settings.model_dump() | {'live_max_cost_usd': settings.presentation_max_cost_usd})


def workflow_reservation(settings, workflow):
    components = ('risk','nutrition') if workflow=='combined' else ('risk',) if workflow=='risk_explanation' else ('nutrition',)
    rows = []
    specs = [('orchestrator', len(components)+1, settings.orchestrator_max_turns, settings.orchestrator_max_output_tokens)]
    specs += [(c,2,getattr(settings,c+'_agent_max_turns'),getattr(settings,c+'_agent_max_output_tokens')) for c in components]
    review_count = sum(c != 'nutrition' or settings.nutrition_review_policy != 'source_only_demo' for c in components)
    if review_count:
        specs += [('clinical_review',2*review_count,settings.clinical_review_max_turns*review_count,settings.clinical_review_max_output_tokens)]
    ceilings = []
    normal = Decimal(0)
    for agent, normal_calls, max_calls, output in specs:
        per_call = resolve_agent_price(settings,agent).estimate(settings.live_max_input_tokens_per_call,
            min(output,settings.orchestrator_max_total_tokens))
        ceilings.extend([per_call]*max_calls)
        normal += per_call*normal_calls
        rows.append(dict(agent=agent,model=resolve_agent_model(settings,agent).model,
            normal_calls=normal_calls,max_calls=max_calls,per_call_reservation_usd=str(per_call)))
    # Upper bound across all model calls the run permits, including extra turns.
    upper = sum(sorted(ceilings,reverse=True)[:settings.live_max_model_calls], Decimal(0))
    normal_calls = sum(row['normal_calls'] for row in rows)
    fits = upper <= settings.live_max_cost_usd and normal_calls <= settings.live_max_model_calls
    return dict(agents=rows,normal_workflow_reservation_usd=str(normal),
        full_workflow_reservation_usd=str(upper),fits_configured_budget=fits,
        run_estimated_cost_cap_usd=str(settings.live_max_cost_usd),normal_model_calls=normal_calls,
        token_limit=settings.orchestrator_max_total_tokens,
        token_note='Token limit remains enforced on observed usage; this dollar envelope does not guarantee token fit.')


def require_presentation_fit(settings, workflow):
    preview = workflow_reservation(settings,workflow)
    if settings.presentation_mode_enabled and workflow=='combined' and not preview['fits_configured_budget']:
        raise ValueError('Full conservative presentation workflow exceeds the configured cost or model-call limit; adjust supported models or reviewed token caps before execution')
    return preview
