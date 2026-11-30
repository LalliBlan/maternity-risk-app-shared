# Milestone 6 — Controlled live OpenAI execution

The live infrastructure is prepared and verified offline. **No real OpenAI API
calls were made.** The default suite passes 368 tests. The separate live smoke
suite was checked without opt-in and skipped its one test. No model quality,
account access, API latency, or actual billing result is claimed.

## Implementation and existing services

The existing `live_explain.py` risk entry point now delegates to the shared
`live_agents.py` runner. Its programmatic risk-response contract is preserved,
but mandatory clinical review and the new live controls also apply to it.
There is no second, less-restricted legacy API path.

One explicitly selected mode processes one existing synthetic visit:

| Mode | Execution path | Normal scripted model calls |
| --- | --- | ---: |
| `risk` | Existing risk service → clinical review → release policy | 4 |
| `nutrition` | Existing nutrition service in explicit demo mode → clinical review → release policy | 4 |
| `review` | Generate both components with existing services → review each → release policy, without coordinator LLM | 8 |
| `orchestrator` | Existing combined SDK Orchestrator → both specialist services → clinical review → release policy | 11 |

These counts describe the successful two-turn scripted specialists, not a promise
about live model behavior. Strict-mode combined requests generally return a
nutrition abstention and review only the risk explanation. Safe abstentions remain
explicit and require no additional semantic-review call.

Individual modes reuse `delegate`, `review_pending_components`, and
`assemble_response`. Full orchestration uses `orchestrate` unchanged. No agent
definitions, clinical logic, source approval records, or release rules were
reimplemented. Invalid, flagged, failed, or timed-out reviews still withhold
content. Previously reviewed independent results can remain partial results.

The runner accepts only the bundled synthetic data directory, verifies its
manifest, retrieves and pins one source run, and restricts visits to an explicit
allowlist (default `PG00001_V05`). It does not accept external patient files,
unvalidated saved drafts, or a dataset/batch iteration option. `review` generates
fresh validated specialist outputs before submitting them for review; it does
not quietly substitute mocked upstream content.

## Model and credential configuration

The existing `Settings` loads environment values and optional `.env` content.
`OPENAI_API_KEY` remains a `SecretStr`, is never printed, and is read only to
construct the authorized client. Imports, preflight, and default tests need no
valid credentials. Do not put a key in source files, launch arguments, screenshots,
or version control. `.env` remains ignored and was not modified.

All four models use the same configurable `OPENAI_MODEL`. The client uses the
SDK's `OpenAIResponsesModel` and `AsyncOpenAI`, with explicit
`https://api.openai.com/v1`, `max_retries=0`, bounded request timeout, and the SDK's
public `DefaultAsyncHttpxClient`. Environment endpoint/proxy overrides and HTTP
redirects are disabled for this controlled runner. SDK model retries are also
zero. Calls use `store=False`, disabled tracing, no parallel tool calls, and
standard (`default`) service tier. There are no hosted tools or token-count API
requests that could incur hidden charges.

The installed versions remain OpenAI Agents SDK **0.25.0** and OpenAI Python
**3.57.0**; the latter is now declared explicitly in `pyproject.toml` to match the
client version exercised by tests. Nothing was installed or upgraded.

An illustrative configurable model is `gpt-5.4-mini-2026-03-17`. The official
[GPT-5.4 mini model page](https://developers.openai.com/api/docs/models/gpt-5.4-mini)
lists Responses, function calling, structured outputs, and standard token prices
of $0.75 input / $4.50 output per million tokens. Check your account's availability
and the [official pricing page](https://developers.openai.com/api/docs/pricing)
before enabling calls. These are configuration examples, not an account-access
verification or a clinical model recommendation.

Example local `.env` values, excluding the credential itself:

```dotenv
APP_ENV=local
OPENAI_MODEL=gpt-5.4-mini-2026-03-17
NUTRITION_SOURCE_POLICY=demo
LIVE_API_ENABLED=true
LIVE_PRICING_MODEL=gpt-5.4-mini-2026-03-17
LIVE_PRICING_AS_OF=2026-11-21
LIVE_INPUT_USD_PER_MILLION=0.75
LIVE_OUTPUT_USD_PER_MILLION=4.50
LIVE_MAX_COST_USD=0.50
LIVE_MAX_MODEL_CALLS=12
LIVE_MAX_INPUT_TOKENS_PER_CALL=80000
LIVE_TIMEOUT_SECONDS=180
LIVE_REQUEST_TIMEOUT_SECONDS=45
LIVE_ALLOWED_VISIT_IDS=["PG00001_V05"]
```

Add your credential privately as `OPENAI_API_KEY` in the environment or `.env`.
The committed `.env.example` leaves the model and pricing unset and live execution
**disabled**. The example pricing date records when the values were checked;
rates are not automatically refreshed or verified online. `LIVE_PRICING_MODEL`
must match `OPENAI_MODEL`, and both positive pricing rates and a pricing date
are required. Do not reuse a rate card after changing models.

`LIVE_REASONING_EFFORT` is optional; leave it blank to retain model defaults or
choose an effort supported by your selected model (for example `low`). Reasoning
can consume the model's output budget even when visible JSON is short. No setting
automatically increases limits or switches models after a failure.

## Cost and execution controls

Existing per-agent turns, output-token caps, timeouts, shared token usage and tool
limits remain active. Additional live controls are:

| Setting | Default | Enforcement |
| --- | --- | --- |
| `LIVE_API_ENABLED` | false | Required in addition to an explicit live action |
| `LIVE_MAX_COST_USD` | 0.50 | Shared estimated-cost budget for the whole selected run |
| `LIVE_MAX_MODEL_CALLS` | 12 | All agents together, checked before inference |
| `LIVE_MAX_INPUT_TOKENS_PER_CALL` | 80000 | Reject oversized input reservations before inference |
| `LIVE_TIMEOUT_SECONDS` | 180 | Shared inference deadline |
| `LIVE_REQUEST_TIMEOUT_SECONDS` | 45 | Maximum wait for each API request |
| `LIVE_ALLOWED_VISIT_IDS` | `["PG00001_V05"]` | Explicit single-run case allowlist |

The existing `ORCHESTRATOR_MAX_TOTAL_TOKENS` (24,000 by default) and
`ORCHESTRATOR_MAX_TOTAL_TOOL_CALLS` (6 by default) also apply to direct modes via
shared guards. Existing orchestration and specialist timeouts can be stricter
than the live timeout. Synchronous local preflight/final validation is not an
interruptible remote API operation.

`LiveBudgetModel` wraps every live model with one shared, serialized budget.
Before a request it estimates input conservatively from the UTF-8 byte size of
instructions, complete history, function schemas/descriptions, and structured
output schema, plus a 4,096-token framing allowance. Stored server-side context,
handoffs, and non-function tool surfaces are rejected. It reserves:

```text
reservation = estimated_input_tokens × input_rate / 1,000,000
            + capped_max_output_tokens × output_rate / 1,000,000
```

The request is refused if observed cost plus unresolved reservations plus the new
reservation would exceed the budget. Returned usage settles the reservation using
all reported input tokens at the full input rate and all output tokens at the
output rate. Cached-input discounts are intentionally not assumed.

For illustration, 8,000 input and 2,000 output tokens at the example rates estimate
$0.015. This is arithmetic for a hypothetical usage quantity, not measured
multi-agent consumption. A 40,000-input / 6,000-output pre-request reservation at
those rates is $0.057. Prompt/tool/schema overhead can make a reservation much
larger than the final observed charge; low budgets can stop before the first call.

If a request fails, times out, is cancelled, or reports unusable usage, its full
reservation stays accounted and **no later live model call is allowed in that
run**. Unknown usage is represented as unknown, not zero-cost success. There is
no automatic retry, fallback model, renewed run, or automatic cap increase.

This is an **estimated application budget, not a guaranteed invoice ceiling**.
Local byte/framing estimates are not authoritative provider tokenization, pricing
can change, and an accepted request may be billed after a timeout. If returned
usage exceeds the reservation, the code records the actual usage-derived estimate,
stops immediately, and withholds that response; a completed charge cannot be
undone. Account-level billing controls remain separate. Output can safely stop
short of a complete workflow when the budget cannot fund required clinical review.

## Run in VS Code or the terminal

Open `maternal-risk-ai-2` and select `.venv/bin/python`. Configure the values above
privately. No setup command should call a live model.

First run the local-only preflight:

```bash
.venv/bin/python -m maternal_risk_ai.live_agents --preflight --mode orchestrator
```

It validates configuration and synthetic sources and prints only safe metadata.
It never constructs an API client. It checks that live enablement/model/pricing
are ready, but does not require a key; `api_key_configured` is only a boolean.
Preflight cannot establish account authorization, quota, model access, or live
clinical/output quality.

When you intentionally want a paid, single-case run, choose exactly one:

```bash
.venv/bin/python -m maternal_risk_ai.live_agents --live --mode risk
.venv/bin/python -m maternal_risk_ai.live_agents --live --mode nutrition
.venv/bin/python -m maternal_risk_ai.live_agents --live --mode review
.venv/bin/python -m maternal_risk_ai.live_agents --live --mode orchestrator
```

These commands are separate alternatives, not a batch script. Each defaults to
visit `PG00001_V05` and outcome `gdm`; `--outcome` and `--prediction-run-id` remain
explicit options. Nutrition mode requires local demo policy; review/orchestrator
can also run strict policy and preserve the nutrition abstention. CLI live calls
require both **`--live` and `LIVE_API_ENABLED=true`**. Set the environment flag back
to false when finished. A completely failed workflow returns exit code 1; explicit
partial results and abstentions remain inspectable.

`.vscode/launch.json` provides a **local preflight (NO API)** launch and four
clearly named **PAID opt-in** launches. They use this repository's interpreter,
working directory and `.env`; none run automatically. Selecting a paid launch is
an explicit action and still requires the environment gate. Default VS Code
Testing remains pointed at `tests/` and stays offline.

To export results, first create an output directory locally, then add distinct new
file paths:

```bash
mkdir -p artifacts/live
.venv/bin/python -m maternal_risk_ai.live_agents --live --mode orchestrator \
  --events-out artifacts/live/events.jsonl \
  --result-out artifacts/live/synthetic-case.json
```

Existing files are rejected before any paid call. Console output defaults to a
sanitized summary. Event JSONL excludes case IDs and narratives; the separate
result envelope holds the synthetic case reference and released response. Neither
is written unless requested. `artifacts/live/` is ignored by Git. Never put keys in
these files. The legacy `python -m maternal_risk_ai.live_explain --live ...` module
uses the same controlled risk/review path and configuration gates.

## Opt-in live pytest smoke test

The existing `live_tests/test_risk_agent_live.py` now hosts one selected-workflow
smoke test. Its historical filename is retained; it can test any one mode.
There is no parametrization that silently spends on all cases.

```bash
# Safe: skips without explicit flags.
.venv/bin/python -m pytest live_tests -q

# Paid ONLY when the environment gate and credentials are configured:
.venv/bin/python -m pytest live_tests -q --run-live --live-mode orchestrator
```

Choose `risk`, `nutrition`, or `review` instead to test those modes. Optionally use
`--live-events-out artifacts/live/smoke-events.jsonl` for a new sanitized event file.
The paid commands above were **not executed** during implementation. The live test
accepts explicit partial results/abstentions but fails when no component can be
released or a cost boundary is violated; it does not loosen clinical validators to
force a successful result.

## Offline verification

```bash
env -u OPENAI_API_KEY .venv/bin/python -m pytest -q
```

**368 passed**, including all 332 earlier tests and 36 new live-infrastructure
cases. Default pytest removes credentials and denies network access. The new cases
cover both opt-in gates, pricing/configuration failures, source/case restrictions,
all four execution modes, source approval preservation, review/partial release,
pre-request cost rejection, shared limits, timeout/failure accounting, unknown or
excess usage, telemetry redaction, output-file protection, and the legacy wrapper.

One complete combined test exercises actual `OpenAIResponsesModel`, `AsyncOpenAI`,
SDK Runner/function tools, structured-output serialization, specialist validation,
clinical review, and release policy using an **in-memory HTTP mock transport**.
It verifies 11 scripted responses without network access. This additionally checks
the installed client's request shape and standard-tier/store/retry controls. It
is not evidence of real OpenAI availability or clinical performance.

The installed OpenAI 3.57.0 client uses `httpx2` internally; the HTTP mock test uses
that installed transport dependency. Production code uses the public OpenAI client
wrapper rather than importing a different HTTP-client version. No dependencies
were installed as part of this milestone.

## Dashboard-ready telemetry

`LiveExecutionResult` separates:

- `response`: released application result with existing validation/review decisions.
- `case_reference`: synthetic visit/run/outcome linked by opaque workflow ID.
- `cost`: configured model/rate card/date, token counts, observed estimated cost,
  unresolved reservations, accounted total, cap, call count, and safe failure codes.
- `events`: reusable `EvaluationEvent` records, including new `api` phase events.

All events share the final workflow ID and configured model version. Existing
agent/build version, request type, tool calls, validation outcomes, clinical finding
categories/severities, status, latency, abstention and failure reasons remain.
API-phase events add estimated and reserved costs with `cost_basis="configured_rates"`.
Non-API events retain `unavailable` cost basis rather than inventing estimates.
The model version is the requested model/snapshot label, not an independently
verified server-resolved alias. The example pins a snapshot for reproducibility.

Full claims, prompts, clinical findings text, credentials, and patient/visit IDs
are absent from reusable events. Use `cost` or API-phase events for API accounting;
never sum API, model and delegation phases together. Events are phase records, not
a timestamped tracing service, and no remote logging backend is enabled. These
Pydantic interfaces are independent of Streamlit and ready for a future dashboard
adapter. No Streamlit, DeepEval, judge-model evaluation, or dataset sweep was built.

## Files created or modified

Created:

- `src/maternal_risk_ai/live_agents.py`
- `src/maternal_risk_ai/services/live_budget.py`
- `src/maternal_risk_ai/schemas/live_execution.py`
- `tests/test_live_execution.py`
- `live_tests/conftest.py`
- `.vscode/launch.json` (local workspace launch configurations)
- `docs/milestone_6.md`

Modified:

- `src/maternal_risk_ai/live_explain.py`
- `src/maternal_risk_ai/config/settings.py`
- `src/maternal_risk_ai/schemas/orchestration.py`
- `live_tests/test_risk_agent_live.py`
- `.env.example`, `.gitignore`, `pyproject.toml`, `README.md`

Clinical source approval metadata, original nutrition documents, synthetic data,
and model predictions were preserved. The infrastructure is ready for an explicitly
authorized single-case live attempt; actual live behavior remains untested.
