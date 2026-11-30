"""Separate, explicitly selected single-case paid integration test gate."""
import pytest


def pytest_addoption(parser):
    parser.addoption('--run-live',action='store_true',default=False,help='Authorize the selected paid OpenAI smoke test')
    parser.addoption('--live-mode',choices=('risk','nutrition','review','orchestrator'),default=None,
        help='Select exactly one live workflow; never parametrically run all modes')
    parser.addoption('--live-events-out',default=None,help='Optional new JSONL file for sanitized events')


@pytest.fixture(autouse=True)
def explicit_live_opt_in(request):
    if not request.config.getoption('--run-live') or not request.config.getoption('--live-mode'):
        pytest.skip('Requires --run-live, one --live-mode, and LIVE_API_ENABLED=true')
    from maternal_risk_ai.config.settings import Settings
    if not Settings().live_api_enabled:
        pytest.skip('LIVE_API_ENABLED is not explicitly enabled')
