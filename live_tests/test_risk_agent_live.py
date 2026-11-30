"""One selected synthetic live smoke test, excluded from default tests/ discovery."""
import asyncio
from pathlib import Path
from maternal_risk_ai.live_agents import run_live


def test_controlled_live_workflow(request):
    mode=request.config.getoption('--live-mode')
    output=request.config.getoption('--live-events-out')
    path=Path(output) if output else None
    if path:
        assert not path.exists() and path.parent.is_dir(), 'Use a new events file with an existing parent directory'
    result=asyncio.run(run_live(enabled=True,mode=mode,visit_id='PG00001_V05',selected_outcome='gdm'))
    if path:
        with path.open('x',encoding='utf-8') as handle:
            handle.write('\n'.join(event.model_dump_json() for event in result.events)+'\n')
    assert result.response.authoritative_prediction is not None
    assert result.response.execution.application_validation_checked
    assert result.response.status in ('completed','partially_completed','abstained'), result.response.execution.failure_codes
    assert result.cost.accounted_cost_usd<=result.cost.max_cost_usd, result.cost.failure_codes
    for decision in result.response.release_decisions:
        if decision.released and decision.reason=='released':
            assert any(r.review and r.review.reviewed_component==decision.component and r.review.status=='passed'
                for r in result.response.clinical_reviews)
