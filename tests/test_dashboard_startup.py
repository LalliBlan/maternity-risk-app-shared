"""Fresh settings/process and presentation sidebar regression checks, all offline."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from pydantic import ValidationError, create_model
from pydantic_settings import BaseSettings
from streamlit.testing.v1 import AppTest

from test_provider_dashboard import APP, ROOT, resources, app
from test_presentation import presentation
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.config.dashboard import DashboardConfigurationError, validate_dashboard_settings
from maternal_risk_ai.services import provider_dashboard as service


def test_presentation_boolean_defaults_and_invalid_environment(monkeypatch):
    monkeypatch.delenv('PRESENTATION_MODE_ENABLED',raising=False)
    assert Settings.model_fields['presentation_mode_enabled'].annotation is bool
    assert Settings(_env_file=None).presentation_mode_enabled is False
    monkeypatch.setenv('PRESENTATION_MODE_ENABLED','not-a-boolean')
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize('environment',['local','development','test'])
def test_presentation_environment_and_dotenv_mapping(monkeypatch,tmp_path,environment):
    monkeypatch.delenv('PRESENTATION_MODE_ENABLED',raising=False)
    env=tmp_path/'.env'
    env.write_text('PRESENTATION_MODE_ENABLED=true\n')
    settings=Settings(_env_file=env,app_env=environment)
    assert settings.presentation_mode_enabled is True
    validate_dashboard_settings(settings)
    monkeypatch.setenv('PRESENTATION_MODE_ENABLED','false')
    assert Settings(_env_file=env).presentation_mode_enabled is False


def test_stale_pre_presentation_settings_require_process_restart(app,monkeypatch):
    OldSettings=create_model('Settings',__base__=BaseSettings,
        app_env=(str,'development'),developer_diagnostics_enabled=(bool,False),
        diagnostics_retention_days=(int,7),diagnostics_max_runs=(int,100))
    stale=OldSettings()
    with pytest.raises(DashboardConfigurationError,match='presentation_mode_enabled'):
        validate_dashboard_settings(stale)
    monkeypatch.setattr(service,'load_settings',lambda:stale)
    app.run()
    assert not app.exception
    assert any('Stop the existing project Streamlit process' in e.value for e in app.error)
    assert not app.radio and not app.button
    assert not hasattr(stale,'presentation_mode_enabled')  # No invented defaults or mutation.


@pytest.mark.parametrize('workflow',['risk_explanation','nutrition','combined'])
def test_presentation_keeps_sidebar_and_offline_review_release(resources,monkeypatch,workflow):
    from maternal_risk_ai import live_agents
    def forbidden(*args,**kwargs):
        raise AssertionError('Offline dashboard must not construct OpenAI clients')
    monkeypatch.setattr(live_agents,'openai_models',forbidden)
    monkeypatch.setattr(service,'load_settings',lambda:presentation(openai_api_key=None,live_api_enabled=False))
    monkeypatch.setattr(service,'load_resources',lambda:resources)
    dashboard=AppTest.from_file(APP,default_timeout=30).run()
    assert not dashboard.exception and not dashboard.error
    assert dashboard.radio(key='mode').options==['Offline Demo','Live OpenAI','Recorded live demonstration']
    assert dashboard.selectbox(key='workflow').options==['Risk explanation only','Nutrition only','Combined analysis']
    for key in ('pregnancy','visit','prediction_run','outcome','source_policy'):
        assert dashboard.selectbox(key=key)
    assert dashboard.selectbox(key='source_policy').value=='strict'
    dashboard.selectbox(key='source_policy').select('demo').run()
    dashboard.selectbox(key='workflow').select(workflow).run()
    next(b for b in dashboard.button if b.label=='Generate AI Analysis').click().run()
    result=dashboard.session_state['analysis_result']
    assert not dashboard.exception and result.status=='completed'
    expected=2 if workflow=='combined' else 1
    assert len(result.clinical_reviews)==expected
    assert all(r.review.status=='passed' for r in result.clinical_reviews)
    assert all(d.released for d in result.release_decisions)
    if workflow!='risk_explanation':
        assert result.nutrition.output.source_policy=='demo'
        assert result.nutrition.route.approval_status=='unapproved'
    assert len(dashboard.tabs)==4
    dashboard.radio(key='mode').set_value('live').run()
    assert 'analysis_result' not in dashboard.session_state
    assert dashboard.checkbox(key='paid_confirmation').value is False
    assert next(b for b in dashboard.button if b.label=='Generate AI Analysis').disabled


def test_production_explicitly_restricts_replay_demo_and_diagnostics(resources,monkeypatch):
    monkeypatch.setattr(service,'load_settings',lambda:Settings(_env_file=None,app_env='production',
        presentation_mode_enabled=True,developer_diagnostics_enabled=True))
    monkeypatch.setattr(service,'load_resources',lambda:resources)
    dashboard=AppTest.from_file(APP,default_timeout=30).run()
    assert not dashboard.exception
    assert dashboard.radio(key='mode').options==['Offline Demo','Live OpenAI']
    assert dashboard.selectbox(key='source_policy').options==['Strict — Approved Sources Only']
    assert any('Recorded Live Demonstration requires' in c.value for c in dashboard.caption)
    assert not any('Developer Diagnostics' in e.label for e in dashboard.expander)


def test_presentation_launch_uses_project_interpreter_and_no_automatic_agents():
    launches=json.loads((ROOT/'.vscode/launch.json').read_text())['configurations']
    launch=next(c for c in launches if c['name']=='Maternity: Provider Dashboard (Presentation)')
    assert launch['type']=='debugpy' and launch['request']=='launch'
    assert launch['python']=='${workspaceFolder}/.venv/bin/python'
    assert launch['cwd']=='${workspaceFolder}' and launch['envFile']=='${workspaceFolder}/.env'
    assert launch['module']=='streamlit' and launch['args'][:2]==['run','apps/provider_app/app.py']
    assert '--live' not in launch['args']
    assert launch['env']['PRESENTATION_MODE_ENABLED']=='true'
    assert launch['env']['DEVELOPER_DIAGNOSTICS_ENABLED']=='true'


def test_fresh_python_process_renders_presentation_without_network(tmp_path):
    script=r'''
import json,socket,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
attempts=[]
def deny(*args,**kwargs):
    attempts.append(True)
    raise AssertionError('Fresh startup cannot use networking')
socket.socket.connect=deny
socket.socket.connect_ex=deny
socket.getaddrinfo=deny
from agents import set_tracing_disabled
set_tracing_disabled(True)
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.services import provider_dashboard as service
from maternal_risk_ai import live_agents
from streamlit.testing.v1 import AppTest
settings=Settings(_env_file=None,app_env='local',presentation_mode_enabled=True,
    developer_diagnostics_enabled=False,openai_api_key=None,live_api_enabled=False)
service.load_settings=lambda:settings
live_agents.openai_models=deny
app=AppTest.from_file(str(Path(sys.argv[1])/'apps/provider_app/app.py'),default_timeout=30).run()
assert not app.exception and not app.error
assert app.radio(key='mode').options==['Offline Demo','Live OpenAI','Recorded live demonstration']
assert app.selectbox(key='workflow').value=='combined'
assert not attempts
print(json.dumps({'fresh_startup':'passed','execution_modes':3,'workflow_options':3,'network_attempts':0}))
'''
    env={k:v for k,v in os.environ.items() if not k.startswith('OPENAI_')}
    env['OPENAI_AGENTS_DISABLE_TRACING']='1'
    result=subprocess.run([sys.executable,'-c',script,str(ROOT)],cwd=tmp_path,env=env,
        capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)['fresh_startup']=='passed'
