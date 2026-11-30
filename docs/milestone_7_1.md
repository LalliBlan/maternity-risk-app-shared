# Milestone 7.1 — Local execution diagnostics

This milestone adds observability, not a correction to the unidentified live model
failure. Earlier console messages such as `Error getting response` cannot be
reconstructed into typed errors. Newly recorded runs distinguish the earliest
observed failure from later orchestration and release failures.

## Enable in VS Code

1. Open `maternal-risk-ai-2` as the VS Code workspace.
2. Stop an existing Streamlit debug session so port 8501 is available.
3. In **Run and Debug**, select **Maternity: Provider Dashboard (Developer Diagnostics)**.
4. Press F5 and open http://127.0.0.1:8501.
5. Expand **Developer Diagnostics — Local Testing Only** below the analysis results.

Starting the dashboard does not call OpenAI. Offline Demo remains the default;
live requests still require the existing opt-in, authorized visit, budgets, and
fresh paid-run confirmation. No live request was made to implement this milestone.

The new launch configuration sets `DEVELOPER_DIAGNOSTICS_ENABLED=true` and explicitly
disables SDK tracing and model/tool data logging. It reads the existing local `.env`
without changing it. The effective `APP_ENV` must be `local`, `development`, or `test`.
Production ignores the diagnostic enable flag: no developer panel or local diagnostic
database is initialized. Do not change a production environment to local to expose it.

For another local entry point, these settings can be supplied explicitly:

```dotenv
DEVELOPER_DIAGNOSTICS_ENABLED=true
DIAGNOSTICS_RETENTION_DAYS=7
DIAGNOSTICS_MAX_RUNS=100
```

Diagnostics default to disabled. Existing clinical behavior, model selection,
allowlist, API retry policy, budgets, timeouts, and source approval records are unchanged.

### Settings compatibility and restarting Streamlit

If an older running process reports `Settings has no attribute
developer_diagnostics_enabled`, restart the **Python process**, not just the browser.
The field already exists as a boolean with default `False`; Pydantic's existing
case-insensitive environment mapping reads `DEVELOPER_DIAGNOSTICS_ENABLED` without
a custom alias. A fresh process was verified to import the project settings module
and load the enabled flag correctly. Settings are constructed on each app rerun;
only evidence resources are cached. The observed error is therefore consistent
with an older imported Settings class in the long-running server, rather than a
missing environment variable. The old process's in-memory class was not inspected.

The app now explicitly checks that all diagnostic configuration attributes exist
before rendering or execution. An incompatible object produces an application-owned
restart instruction, rather than an AttributeError or a silent disabled fallback.
Production remains excluded even when the flag is true. There is no dynamic module
reload, broad exception suppression, or change to storage and capture behavior.

Stop the running Streamlit terminal with Control+C (or the VS Code debug Stop
button), open Run and Debug with Shift+Command+D, select **Maternity: Provider
Dashboard (Developer Diagnostics)**, and press F5. Refresh localhost:8501 afterward.
No API request is initiated by launching the dashboard.

Configuration regression tests cover defaults, environment/dotenv boolean parsing
and precedence, invalid-value rejection, local and production gates, stale settings,
the launch definition, and a full Offline Demo request persisted and displayed in
Streamlit. The local verification run `b40ffc99-b336-4aff-aa7d-6e91da40c4a8` completed
with 114 saved events and zero API-stage events/network attempts. This is a mocked
offline run, not a live API execution or evidence about the earlier live failure.

## Architecture and storage

`services/diagnostics.py` owns a request-scoped collector in a Python `ContextVar`.
The root workflow creates one UUID, reused by the orchestrator, nested specialists,
clinical reviews, live budget events, and final response. A separate context variable
identifies whether clinical review concerns risk or nutrition. Concurrent tasks
inherit their own request context; no mutable global workflow ID is used.

Instrumentation observes existing SDK execution and application validation paths:

- Workflow/preflight and each agent's start and terminal status.
- Model invocation and live provider-adapter invocation, response, or typed exception.
- Actual retrieval-tool execution and safe tool failures.
- SDK structured-output acceptance, deterministic validation, delegation receipt validation.
- Clinical review and the existing deterministic release decision.

Specialist failure details are recorded before orchestration converts them into
generic withholding codes. Original response contracts and release decisions remain
authoritative. Diagnostic failures do not change clinical outcomes.

The frozen Pydantic `DiagnosticEvent` and `DiagnosticRun` schemas use version 1.
Events include sequence, UTC timestamp, workflow UUID, component, stage, status,
elapsed/duration milliseconds, tool, validation/release results, safe error metadata,
response indicators, available token counts, estimated cost, and usage-known status.
Clinical content, prompts, patient/visit identifiers, tool arguments/results,
authorization headers, API bodies, and raw exception text are excluded. Unknown
failure strings become `unknown_error`; request IDs and API code/parameter values
must satisfy strict allowlists. No arbitrary error messages are displayed or saved.

Opted-in local runs persist each event transactionally to:

```text
artifacts/diagnostics/diagnostics.sqlite3
```

This directory is gitignored and separate from clinical evidence. A new directory
uses mode 0700 and the database uses 0600. The SQLite store supports
`get(workflow_id)`, `recent()`, `delete(workflow_id)`, and `prune()`.
Retention is configurable from 1–365 days and 1–10,000 runs, defaulting to 7 days/100
runs. Pruning occurs on workflow startup/completion and panel reads, not in a
background scheduler. The panel offers explicit deletion of the selected saved run.
Deleting diagnostics does not delete evidence or an existing in-memory response.

An interrupted run can retain a `started` status; the panel marks it as potentially
active or interrupted. Storage errors leave in-memory diagnostics available with a
warning and download option. Events are capped at 2,000 plus a truncation marker
and terminal workflow event. The record explicitly identifies truncation.

## Error interpretation

The classifier inspects bounded exception chains (`__cause__`, `__context__`, and
exception groups), using types rather than matching unredacted messages.

| Evidence | Diagnostic category |
| --- | --- |
| AuthenticationError / HTTP 401 | `authentication_failure` |
| PermissionDeniedError / HTTP 403 | `permission_or_model_access` |
| BadRequestError, UnprocessableEntityError, NotFoundError | `invalid_api_request` |
| RateLimitError | `rate_limit` |
| APIConnectionError / APITimeoutError | `connection_failure` / `api_timeout` |
| InternalServerError / other APIStatusError | `api_server_error` / `api_error` |
| Pydantic or API response validation error | `structured_output_validation` |
| Other SDK ModelBehaviorError | `model_behavior_error` |
| SDK maximum turns | `agent_execution_limit` |
| Application token, call, or cost limits | `application_budget_limit` |
| Retrieval exceptions/scope failures | `tool_execution_failure` |
| Deterministic output rejection | `guardrail_rejection` |
| Clinical findings preventing release | `clinical_review_rejection` |
| Application timeout/cancellation | `execution_timeout` / `execution_cancelled` |
| No typed underlying cause | `unknown_error` |

Known HTTP status, validated OpenAI request ID, and a small allowlist of API error
codes/parameter names are retained. For example, a safe `model_not_found` code can
add specificity to a 404 without saving the raw message. Unknown code/parameter
values are omitted. Ambiguous SDK behavior errors are not claimed to be proven
Pydantic failures unless the underlying validation exception is available.

`api_attempted=true` means the provider adapter was invoked; it does not prove
network delivery. `api_response_received=true` means a returned model response or
typed HTTP error confirms a response. `model_response_received=true` identifies a
returned SDK model response, independently of subsequent output/grounding validation.
Connection failures and timeouts may leave response/usage unknown. Unknown usage
is **not zero cost**; existing conservative reservations are preserved.

The UI totals terminal API events only to avoid double-counting usage mirrored in
model-stage events. Estimated prices remain the existing configured estimates,
not billing confirmations. The earliest recorded failure is evidence of execution
order, not necessarily proof of an upstream provider's internal root cause.

## Simulated failed request and panel demonstration

See [the complete simulated record](examples/milestone_7_1_simulated_auth_failure.json).
It was generated through the actual Agents SDK `OpenAIResponsesModel` and
`AsyncOpenAI` client with an in-memory `httpx2.MockTransport`. Socket access was
blocked; there was one simulated HTTP request and **zero network/API calls**.

The simulated response is HTTP 401 with an `invalid_api_key` code. The record has
14 events; event 9 is the earliest failure:

| Panel field | Simulated value |
| --- | --- |
| Overall status | `failed` |
| Earliest recorded failure | Event 9 |
| Component / stage | `orchestrator` / `api` |
| Error category | `authentication_failure` |
| HTTP status / API error code | `401` / `invalid_api_key` |
| API response received | `true` |
| Usage known | `false` |

The model request failed before specialist delegation. Risk, nutrition, and clinical
review did not execute. Later generic `live_request_failed_usage_unknown` and
orchestrator failure codes do not erase the original authentication category.
This is an injected example, **not a diagnosis of the user's previous live failure**.

Streamlit `AppTest` drives a simulated failed live workflow through the real app
and checks the expander, earliest-failure banner, timeline HTTP status, one marked
earliest failure, JSON download, saved workflow selection after app restart, and
automatic selection of a newly executed request instead of stale diagnostics.
The table shows tool outcomes, validation, clinical review, release results, latency,
usage, and costs. A saved run can be selected even when no current response exists.
No browser screenshot or real live request is required for this test.

## SDK tracing decision

Inspected installed `openai-agents==0.25.0` and `openai==3.57.0`, including exception
classes, response parsing, debug logging, and `RunConfig` tracing controls.
SDK traces can correlate nested runs under an explicit shared trace scope, but
external trace export is unnecessary for this local diagnostic panel.

All four existing runners retain `tracing_disabled=True` and
`trace_include_sensitive_data=False`. The diagnostic launch also sets
`OPENAI_AGENTS_DISABLE_TRACING=1`, `OPENAI_AGENTS_DONT_LOG_MODEL_DATA=true`, and
`OPENAI_AGENTS_DONT_LOG_TOOL_DATA=true`. No external tracing exporter was enabled.
Application-owned sanitized events provide the correlation instead.

## Tests

Run from the repository root:

```sh
.venv/bin/python -m pytest -q
```

Initial milestone verification: 502 passed. After the settings compatibility
correction: **518 passed, 0 failed, 0 skipped in 44.56 seconds**, including 47
diagnostic tests. A fresh AppTest render using the local configuration also
displayed all 114 persisted offline events with zero rendering exceptions.

The default suite removes API credentials from the test environment, disables SDK
tracing, and blocks network connections. The diagnostic tests use scripted model
responses or in-memory mock transport, while exercising actual SDK tools,
structured parsing, repositories, guardrails, release policy, and Streamlit rendering.
Coverage includes typed/chained API errors, every agent failing, timeouts, budgets,
SHAP/citation mismatches, invalid structured output, tool failures, review rejection,
successful execution, correlation, persistence, retention/deletion, storage failure,
secret exclusion, and production/disabled panel gating.

## File inventory

Created:

- `src/maternal_risk_ai/schemas/diagnostics.py`
- `src/maternal_risk_ai/data_access/diagnostic_store.py`
- `src/maternal_risk_ai/services/diagnostics.py`
- `apps/provider_app/diagnostics_panel.py`
- `tests/test_diagnostics.py`
- `docs/milestone_7_1.md`
- `docs/examples/milestone_7_1_simulated_auth_failure.json`

Modified (paths below `src/maternal_risk_ai/` unless otherwise specified):

- `config/settings.py`; `schemas/orchestration.py`; `live_agents.py`
- `agents/risk_explainability.py`, `nutrition.py`, `orchestrator.py`, `clinical_safety.py`
- `services/agent_service.py`, `nutrition_service.py`, `clinical_review_service.py`,
  `orchestrator_service.py`, `orchestration_state.py`, `orchestration_budget.py`,
  `live_budget.py`, `release_policy.py`
- `tools/risk_tools.py`, `nutrition_tools.py`, `clinical_review_tools.py`, `orchestration_tools.py`
- `guardrails/explanation_validation.py`, `nutrition_validation.py`,
  `clinical_safety_validation.py`, `orchestration_validation.py`
- Repository files: `apps/provider_app/app.py`, `.env.example`, `.gitignore`,
  `.vscode/launch.json`, `README.md`

The local `.env`, source approval metadata, source documents, prediction/SHAP
records, and clinical validation rules were not changed for this milestone.
