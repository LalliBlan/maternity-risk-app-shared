# Milestone 2: Risk Explainability Agent

Implemented with the official **OpenAI Agents SDK 0.25.0**, pinned in
`pyproject.toml`. No live model calls were made during implementation or verification.
The SDK and its required dependencies were installed; installing packages is separate
from calling an OpenAI model. The SDK required updating the certificate bundle.

## Architecture

```text
Validated application request
  → SDK Agent + Runner (explicit model, bounded turns and timeout)
  → get_explanation_context function tool (request-scoped, read-only)
  → existing CsvRepository + filtered FeatureDictionary
  → SDK structured RiskExplanationDraft
  → deterministic SDK output guardrail
  → independent application-level validation
  → ProviderExplanation with source-owned prediction attached
```

SDK components used: `Agent`, `function_tool`, `RunContextWrapper` for local
dependencies, Pydantic `output_type`, `output_guardrail`, `GuardrailFunctionOutput`,
`Runner.run`, `RunConfig`, `ModelSettings`, and `RunHooks`. The optional live entry
point uses `OpenAIResponsesModel` with an explicitly created `AsyncOpenAI` client.
See the official [agent definitions](https://developers.openai.com/api/docs/guides/agents/define-agents),
[guardrails](https://developers.openai.com/api/docs/guides/agents/guardrails-approvals),
and [model configuration](https://developers.openai.com/api/docs/guides/agents/models) documentation.

The service is for this one specialist, not an Orchestrator Agent. No nutrition,
treatment advice, UI, handoffs, web search, SQL, filesystem tools, or persistent
sessions were added. The service requires a model object; it cannot silently
create a client or initiate a paid call because a key is present in the environment.

## Files

Created:

- `src/maternal_risk_ai/agents/risk_explainability.py`
- `src/maternal_risk_ai/tools/risk_tools.py`
- `src/maternal_risk_ai/guardrails/explanation_validation.py`
- `src/maternal_risk_ai/data_access/feature_dictionary.py`
- `src/maternal_risk_ai/live_explain.py`
- `tests/fake_risk_model.py`
- `tests/integration/test_risk_explainability.py`
- `tests/unit/test_risk_tools_and_validation.py`
- `live_tests/test_risk_agent_live.py`
- `.vscode/settings.json` (workspace-local; the existing `.gitignore` excludes `.vscode/`)
- `docs/milestone_2.md`
- `docs/example_risk_explanation.json`

Modified:

- `src/maternal_risk_ai/schemas/agent_output.py` (retained the existing `AgentOutput`)
- `src/maternal_risk_ai/services/agent_service.py` (implemented its placeholder)
- `src/maternal_risk_ai/config/settings.py`
- `tests/conftest.py`
- `pyproject.toml`
- `.env.example`
- `README.md`

Milestone 1 repository/guardrails and all original synthetic data are unchanged.

## Tool and data boundary

The SDK tool is `get_explanation_context(visit_id, prediction_run_id=None)`.
`retrieve_explanation_context(repository, visit_id, prediction_run_id)` remains an
ordinary independently testable Python function. CSV reads and prediction validation
are delegated to Milestone 1; no CSV reading is duplicated inside the agent.

Tool arguments must match the application request exactly. The model cannot choose
a different patient/visit, choose an unrequested prediction run, or bypass ambiguous
run selection. A second identical invocation uses the cached result; a third fails
closed. Any tool failure is latched for the run, and errors never include raw row
values or exception text. Unknown visits, missing predictions, invalid evidence, and
scope violations yield a structured unavailable-evidence abstention or safe failure.

The feature dictionary reads the supplied `dictionary_source.csv` in the data-access
layer. It exposes only whitelisted snapshot-feature definitions, units, and types.
Outcome-label/scenario dictionary entries are excluded. The tool returns validated
context, definitions for selected-outcome drivers, approved claim sentences,
required warnings, and the required or optional abstention object. No new clinical
interpretations are inferred from the definitions.

## Structured output and deterministic validation

The model authors `RiskExplanationDraft`:

```text
visit_id, selected_outcome, prediction_id, prediction_run_id
status: explained | abstained
abstention_reason: masked_outcome | incomplete_provenance |
                   evidence_unavailable | insufficient_evidence | null
narrative
contributing_features[]:
  feature_name, feature_value (canonical string or null)
  shap_value (exact source string), direction, shap_scale
  used_mock_imputation, text
  evidence: prediction_id, feature_snapshot_id, feature_name, rank
warnings[]: code, feature_names[]
is_synthetic: true
clinically_validated: false
```

There are **no probability or risk-category fields** in the model output schema.
Extra fields are forbidden. The service attaches `authoritative_prediction` directly
from the immutable retrieved context, preserving its supplied values and metadata,
including model version, prediction timestamp, baseline, residual, and masking.
`assert_prediction_unchanged` runs at the assembly boundary. A rejected draft is
never included in `ProviderExplanation`; only a safe message and failure codes remain.

The deterministic validator checks each claim against the selected outcome's actual
supplied driver, including value, scale, direction, imputation, rank, prediction ID,
and snapshot ID. Required warnings must match exactly. Masked outcomes cannot be
explained as scored. Incomplete provenance requires abstention even when the underlying
repository was explicitly configured with `provenance_policy="flag"`. A repository
using its default strict policy instead produces an unavailable-evidence abstention
when provenance is incomplete. Ordinary missing measurements can still be explained
when their missingness/imputation and source provenance are explicitly represented.

**Conservative prose policy:** the agent may select and order supplied top-five driver
claims, but each claim sentence must exactly match its source-derived template. The
narrative must be the approved introduction followed by those sentences. Abstention
sentences are also fixed. This is intentionally more restrictive than free-form prose:
reference checks alone cannot prove an arbitrary sentence is supported. It rejects
causal conclusions, invented probabilities/categories, and treatment advice rather
than trying to detect them with an incomplete keyword list. It does not constitute
clinical language understanding or validation. The curated dictionary is trusted
source metadata; changes to it require review.

The SDK output guardrail runs the validator and trips on invalid output. The service
then performs an independent validation pass before releasing any accepted result.
A test removes the SDK guardrail and confirms the application still rejects bad text.
Schema-invalid JSON fails safely before presentation. No silent correction or retry
of a rejected explanation is performed.

Execution is limited by `RISK_AGENT_MAX_TURNS` (default 3), maximum output tokens
(default 4096), timeout (default 60 seconds), two tool invocations, and disabled SDK/API
retries. Tracing and sensitive trace data are disabled, Responses storage is disabled,
and no session/conversation identifiers are used. Local execution metadata contains
tool/model call counts, latency, available token usage, guardrail status, and sanitized
failure codes. The application does not log prompts, evidence, or rejected text.
Leave SDK sensitive model/tool debug logging disabled.

## Offline automated tests

From the project root:

```bash
.venv/bin/python -m pytest -q
```

All default tests are offline. An autouse fixture removes `OPENAI_API_KEY`, disables
SDK tracing, blocks socket connections and DNS, and fails the test even if application
code catches an attempted network call. No API key or account balance is needed.

Final verification: `env -u OPENAI_API_KEY .venv/bin/python -m pytest -q`
reported **147 passed, 0 failed, 0 skipped** in 3.47 seconds. `pip check` found no
broken requirements. All 17 files recorded in the source dataset manifest still
match their original checksums. The live test was not executed.

`ScriptedRiskModel` subclasses the SDK's public `Model` interface. Its first response
is a `ResponseFunctionToolCall`; the real Runner executes the real tool and repository.
The model substitute then consumes the actual tool result and returns a typed Responses
message containing JSON. The SDK applies the real structured-output schema and output
guardrail, followed by the independent service validator. The only substituted component
is the LLM response boundary. The substitute supplies deterministic token usage for
testing metadata; those counts are not billed or measured API usage.

Valid cases include scored, masked, imputed, incomplete-provenance, unavailable-evidence,
and voluntary-abstention outputs. Invalid responses include fabricated feature values
and SHAP contributions, wrong direction/IDs/ranks, missing warnings, causal/treatment
text, added prediction fields, invalid JSON, and skipped retrieval. Additional cases
exercise actual corrupted repository data, cross-visit tool attempts, turn/time limits,
safe model failures, immutable output, imports without credentials, and live opt-in checks.

To use VS Code's Testing panel:

1. Open `maternal-risk-ai-2` as the workspace folder.
2. Use **Python: Select Interpreter** and select `.venv/bin/python`.
3. Open the Testing panel and refresh discovery. The workspace settings enable pytest
   with `tests` as the discovery path. If prompted, choose pytest and the `tests` folder.
4. Choose **Run All Tests**. Neither `.env` nor an API key is required.

The separate `live_tests` directory is outside the default `testpaths` and VS Code
pytest arguments. It is not collected by the default suite.

## Optional live execution — not run for this milestone

Choose a tool/structured-output-capable model available to your API project. Set
`OPENAI_API_KEY` and `OPENAI_MODEL` in your environment or a local, gitignored `.env`.
The model name has no hard-coded default. Do not commit credentials.

Only when you explicitly intend to make a paid API call:

```bash
.venv/bin/python -m maternal_risk_ai.live_explain \
  --live --visit-id PG00001_V05 --outcome gdm
```

Optional run selection: `--prediction-run-id RUN_PG00001_V05`.
Without `--live`, the CLI refuses execution before creating a client. The Python
entry point likewise requires `enabled=True`, credentials, and a configured model.

To run the separate live integration test later, explicitly specify both the test
path and opt-in flag after configuring credentials:

```bash
MATERNAL_RISK_ENABLE_LIVE=1 .venv/bin/python -m pytest \
  live_tests/test_risk_agent_live.py -q
```

Without that flag, even an explicitly selected live test is skipped. The live test
accepts a validated explanation or a valid safe abstention; validation/execution
failure fails the test. It has not been executed during this milestone.

## Example and remaining limits

`example_risk_explanation.json` is an actual provider response produced through the
SDK using the deterministic model substitute and existing synthetic visit
`PG00001_V05`, outcome `gdm`. It is not a live-model result or new synthetic patient.
Its authoritative probability is `0.1186577218` and category is `Low`, both attached
by the service. One validated claim reads:

> gestational_age_days (Gestational age known at encounter) has recorded value 196 days. Its supplied contribution of -0.168 log odds decreases the model score relative to its explanation baseline.

The model evidence remains fabricated and not clinically validated. The original
74 scored-visit provenance gaps remain; no source data was repaired. Derived-feature
lineage remains the Milestone 1 limitation. Mock testing validates application behavior,
not whether a live model reliably follows the constrained format or its clinical utility.
An explicit live smoke test and provider review are still needed before broader use.

The `explain_risk` service is ready for incremental integration with a future
Orchestrator Agent, using its structured explained/abstained/failure results and
source-owned predictions. Orchestrator, Nutrition Agent, and provider UI are not
implemented here. Future clinical systems also need application-level authentication
and authorization; pinning a tool to a request does not itself authorize that request.
