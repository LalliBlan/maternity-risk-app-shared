# Local live presentation and recorded replay

## Startup correction — November 23, 2026

The reported `Settings.presentation_mode_enabled` AttributeError came from the old project Streamlit process, not a missing field or incorrect environment alias. The existing listener (PID 56255) started at 10:14 AM, before the presentation settings edit at approximately 14:27. A fresh project interpreter loaded the field correctly, with default `False` and the local environment override `True`. Settings instances are constructed on demand, but their imported Python class can remain cached in a running Streamlit process. Resource caching stores repositories, not Settings. The Presentation launch uses the same provider app and settings loader as the other dashboard launches.

Only that identified project server was stopped. A fresh server using `.venv/bin/python` and the Presentation launch's environment/arguments now serves `http://127.0.0.1:8501`. The running HTTP health endpoint and actual Streamlit WebSocket render were verified, including pregnancy, visit, complication, nutrition policy, all three workflows, all three execution modes, and Developer Diagnostics. No analysis form was submitted. Browser automation was unavailable; the server-rendered widgets were checked directly, alongside Streamlit AppTest.

The sidebar now opens expanded. Incompatible settings are checked before accessing presentation fields and produce a specific process-restart instruction; no missing value is replaced by an invented default. Recording availability restrictions are explained explicitly when presentation mode is disabled or the environment is not local/development/test. Production cannot expose demo nutrition, recordings, or developer diagnostics. Ordinary workflow and execution controls remain present, with existing live preflight authorization unchanged.

Startup correction verification: **593 passed, 0 failed, 0 skipped** in the full offline suite (64.41 seconds). Additional tests cover fresh-process rendering with networking blocked, Pydantic boolean defaults/environment mapping, stale pre-presentation Settings, all three offline SDK workflows with mandatory review/release, sidebar controls, live consent, production restrictions, and launch configuration. Existing save/replay and clinical guardrail tests also pass. All four model selections, credentials, budgets, timeouts, token limits, visit allowlists, and source metadata were preserved. No paid OpenAI calls were made.

Files changed for this correction:

- `src/maternal_risk_ai/config/dashboard.py` (new compatibility validation)
- `src/maternal_risk_ai/config/settings.py` (documented existing typed boolean field)
- `apps/provider_app/app.py` (early validation, expanded sidebar, explicit restriction explanation)
- `tests/test_dashboard_startup.py` (new regression tests)
- `docs/presentation_workflow.md`

The existing `.vscode/launch.json` and `.env.example` mappings were already correct and required no changes. For a future VS Code launch, stop the current project server first, then choose **Maternity: Provider Dashboard (Presentation)** and press F5. A new process cannot replace an existing listener on port 8501. Browser refresh alone cannot replace cached imported classes. Developer Diagnostics may show a historical failed run on startup; its saved event-104 error is not a new execution or a startup failure.

Implemented November 23, 2026. Development verification used mocked inference only; no paid OpenAI calls were made. The SDK Orchestrator, Risk, Nutrition, and Clinical Safety/Review agents remain separate. Existing deterministic authorization, SHAP grounding, citation validation, and release checks remain active.

## What failed in the previous run

The existing SQLite records for workflow `9bb9834b-f292-4676-a872-853c23760ecf` show **a combined workflow**, including Nutrition execution. They do not describe a risk-only run. The earliest failure is event **104**, `clinical_review / api`, error category `application_budget_limit`, specific code **`live_token_limit`**. It happened during review of nutrition content, **after** OpenAI returned a response with known usage.

| Evidence | Recorded result |
| --- | --- |
| Nutrition inference | Events 41 and 47 completed |
| Risk clinical review | Events 73 and 79 completed |
| Nutrition review retrieval | Events 100–101 completed |
| Final review request | Event 103 sent; conservative reservation $0.208460 |
| Final review response | Event 104: 6,117 input + 278 output = 6,395 tokens |
| Earlier observed usage | 22,287 tokens; 1,713 remained under the 24,000 cap |
| Final observed usage | 28,682 tokens; cap exceeded by 4,682 |
| Release | Risk released at event 116; nutrition withheld at event 123 (`clinical_review_unavailable`) |

Cost reconciliation was functioning: previously observed estimated cost was **$0.590560**; the final response added **$0.038925**, bringing the total to **$0.629485**. Its reservation was settled, as were earlier completed calls. Outstanding unknown-usage reservations were **$0**. Relative to the currently configured $5 global cap, this leaves **$4.370515**; the historical cap itself was not stored in those events. The request was not blocked for insufficient dollars. No authentication, rate-limit, citation, or SHAP failure was recorded as the initial cause.

The existing token limiter clipped maximum output to the remaining 1,713 tokens, but the final request's input also consumed the shared token allowance. It stopped the workflow when returned usage exceeded the cap. This is an observed-usage stop, not a guarantee that provider usage can never overshoot by one in-flight response. Increasing only the dollar cap would not correct that failure.

New API diagnostic fields show accumulated estimated cost, outstanding reservation, released reservation, current request reservation, remaining dollar budget, and remaining token budget. Unknown usage after timeouts still retains the conservative reservation and stops further execution.

## Effective local configuration

Models are configured in the project `.env`, not a notebook. `config/agent_models.py` resolves the existing per-agent JSON maps for SDK models, inference settings, and pricing. Global Pro configuration remains available for comparisons.

| Agent | Model | Reasoning | Verbosity | Maximum output tokens |
| --- | --- | --- | --- | ---: |
| Orchestrator | gpt-5.4-mini | none | low | 512 |
| Risk Explainability | gpt-5.5 | low | low | 4,096 |
| Nutrition | gpt-5.4-mini | none | low | 6,000 |
| Clinical Safety/Review | gpt-5.5 | low | low | 6,000 |

Both models document function calling and structured outputs. GPT-5.4 mini supports `none` reasoning. The installed `openai-agents==0.25.0` / `openai==3.57.0` combination was tested through the real Responses client and SDK runner with an in-memory HTTP transport: all four models' names/settings, tools, strict Pydantic outputs, and guardrails exercised without networking. This verifies local integration, not account-specific model access. See [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) and [GPT-5.5](https://developers.openai.com/api/docs/models/gpt-5.5).

The local file now contains this profile (credentials are omitted here):

```dotenv
AGENT_MODEL_OVERRIDES={"orchestrator":{"model":"gpt-5.4-mini","reasoning_effort":"none","verbosity":"low"},"risk":{"model":"gpt-5.5","reasoning_effort":"low","verbosity":"low"},"nutrition":{"model":"gpt-5.4-mini","reasoning_effort":"none","verbosity":"low"},"clinical_review":{"model":"gpt-5.5","reasoning_effort":"low","verbosity":"low"}}
PRESENTATION_MODE_ENABLED=true
PRESENTATION_MAX_COST_USD=10
CLINICAL_REVIEW_COMPACT_EVIDENCE=true
```

`LIVE_MODEL_PRICES` includes exact-model standard prices per million tokens: mini **$0.75 input / $4.50 output**, GPT-5.5 **$5 input / $30 output**. Existing Pro pricing remains available. Cached-input discounts are not assumed. Credentials are neither printed nor included in recordings.

The explicit presentation allowance applies only to the SDK Orchestrator's **combined** local workflow. The existing global `LIVE_MAX_COST_USD=5` is unchanged. Isolated Risk/Nutrition modes keep that global cap. Production rejects presentation execution and recording/replay. The example environment leaves presentation mode disabled by default.

Timeouts remain unchanged: request 45 seconds; each specialist and clinical review 95 seconds; delegation 100 seconds; orchestration workflow 540 seconds; overall live run 550 seconds. The existing 24,000 total-token limit, 12 model calls, six tool calls, visit allowlist, explicit paid opt-in, and no-retry controls remain unchanged.

## Conservative combined cost preflight

Per-call ceiling = `(80,000 reserved input × input rate + maximum output × output rate) / 1,000,000`.

| Agent | Normal calls | Maximum turns across components | Per-call ceiling |
| --- | ---: | ---: | ---: |
| Orchestrator | 3 | 4 | $0.062304 |
| Risk | 2 | 3 | $0.522880 |
| Nutrition | 2 | 3 | $0.087000 |
| Clinical review (two components) | 4 | 6 | $0.580000 |

The normal 11-call envelope is **$3.726672**. The conservative envelope takes the 12 most expensive permitted calls across the agents' turn limits: `6 × .58 + 3 × .52288 + 3 × .087 = $5.309640`. It fits the explicit **$10** local combined cap. This deliberately overestimates possible scheduling and input size, rather than reducing reservations to make a run pass. It is a preflight envelope, not an upfront charge or an estimate of typical billing. Each actual request separately reserves its complete prompt/schema/history using the existing conservative byte-based estimator and reconciles against observed usage.

The Streamlit preview displays these values before paid confirmation. A presentation run is rejected before client creation if the full cost envelope or normal call count cannot fit. A cheaper supported model or a reviewed change to output caps must then be configured; there is no automatic budget increase.

**Dollar fit does not guarantee token fit or successful release.** Clinical review can require up to 20 findings with exact statement evidence. Output caps were retained because a short passing response does not demonstrate that a lower cap can accommodate legitimate adverse findings. Extra turns, generated text, reasoning usage, or a valid safety finding can still stop or partially complete a run.

## Reduced review duplication

The compact tool representation contains every review statement, its evidence identifiers, deterministic checks, selected authoritative prediction, original candidate hash and review identity/version. Nutrition also retains its validated source route, including exact recommendations, citations, unapproved status, exercise version, masking/context, warnings, and restrictions. The full original candidate remains in Python review state; all validation and release checks use that full object. No source documents, approvals, predictions, or SHAP values were edited.

Measured UTF-8 tool-result sizes for the scripted `PG00001_V05` / GDM combined case:

| Review | Previous full package | Compact package | Reduction |
| --- | ---: | ---: | ---: |
| Risk | 14,562 bytes | 6,832 bytes | 53.1% |
| Nutrition | 19,214 bytes | 11,039 bytes | 42.5% |

These are measured payload bytes, not provider token counts. Real generated text will differ. Actual latency/token improvement and whether the unchanged 24,000-token cap accommodates a particular live run require the next explicitly authorized test.

## Start the dashboard and execute one combined request

1. Open `maternal-risk-ai-2` as the VS Code workspace. Stop the old Streamlit debugger with **Shift+F5**; browser refresh alone can retain stale imported settings classes. If a terminal-owned server occupies port 8501, stop that server with Ctrl+C.
2. In **Run and Debug**, select **Maternity: local preflight (NO API)** and press F5. The local preflight passed during development with `live_calls_made: 0` and the cost envelope above. Preflight does not validate credentials with OpenAI.
3. Select **Maternity: Provider Dashboard (Presentation)** and press F5. Open `http://127.0.0.1:8501`. This starts the UI with local presentation controls and developer diagnostics; it does not execute an agent. The existing Developer Diagnostics launch also works with the configured local `.env`.
4. Select pregnancy **PG00001**, visit **PG00001_V05**, prediction run **RUN_PG00001_V05**, complication **GDM**.
5. Explicitly select **Demo — Exercise Only** under nutrition policy. New sessions still default to Strict. The warning must read: “Exercise-only nutrition education. Sources have not been clinically approved.”
6. Select **Combined analysis** under **Local presentation workflow**, then **Live OpenAI**. Verify all four displayed models, the **$5.309640** conservative envelope, and the **$10** cap.
7. Only when ready for a paid test, check the single-run authorization and click **Generate AI Analysis once**. Do not use **Maternity: PAID opt-in risk** to demonstrate all four agents; that configuration intentionally runs isolated Risk plus mandatory review.
8. Inspect the separate Risk, Nutrition, Clinical Safety/Review, and Orchestrator tabs. Review component release decisions, SHAP chart/references, citation warnings, tool sequence, latency, token usage, and estimated cost. If a component fails, its content remains withheld. Inspect Developer Diagnostics rather than repeating paid requests automatically.

## Save and replay a successful live result

After a fully completed combined response has both components released, click **Save validated live demonstration**. The application revalidates prediction integrity, specialist grounding, historical review identity/hash, current release policy, and completed model execution metadata before saving. Partial, failed, abstained, unreleased, offline, and replayed results cannot be saved as new live demonstrations.

Artifacts live in gitignored `artifacts/demonstrations/`. Each UUID-named JSON envelope includes structured released content, run ID, save timestamp, model/agent versions in execution metadata, prediction version, exercise-policy version, source fingerprint, and sanitized telemetry. No settings object, API credential, or unrestricted raw prompt is stored. Files are created without overwriting, with owner-only permissions and a local HMAC integrity key. This detects file modification; it is **local application provenance**, not an independent OpenAI signature or clinical endorsement. Keep the folder and key together for replay on this machine.

To present a saved result:

1. Keep the **same pregnancy, visit, prediction run, outcome, workflow, and nutrition policy** selected.
2. Select **Recorded live demonstration** as execution mode.
3. Select the saved run/date and click **Replay validated recording**.
4. The UI labels it **Recorded live OpenAI demonstration** and displays historical model/prediction/source metadata. No paid form, API key, live preflight, model invocation, or new semantic review is needed.

Replay verifies file integrity, exact selection/policy, source fingerprint, original probabilities/SHAP/citations, and current deterministic release restrictions. Changed evidence or invalid content is withheld. Changing the case, policy, mode, or selected recording clears the old response. Recorded latency/cost/token values are historical, not replay usage. Original nutrition approval remains unapproved and the exercise warnings remain visible.

No real live recording was fabricated during development. Automated save/replay tests use mocked inference and temporary directories only. The existing diagnostics database does not contain complete released narratives, so it cannot supply a missing recording. A successful authorized live run must be saved through the button first.

## Verification and changed files

Final complete-suite result: **582 passed, 0 failed, 0 skipped** (`.venv/bin/python -m pytest -q`, 63.10 seconds). The final recording-selection UI adjustment also passed its targeted Streamlit test. Local combined preflight passed with `live_calls_made: 0`.

The default pytest suite blocks networking and requires no API key. Tests cover real SDK orchestration with mocked inference, all four models/settings through an in-memory HTTP transport, combined release and partial withholding, clinical-review token failure/cost settlement, conservative preflight rejection, compact evidence preservation, signed recording round trips, tampering and changed-source rejection, current guardrail revalidation, production restrictions, and a Streamlit live-save-replay interaction with zero additional model calls.

New files:

- `src/maternal_risk_ai/services/presentation_budget.py`
- `src/maternal_risk_ai/services/demo_recordings.py`
- `src/maternal_risk_ai/data_access/demo_store.py`
- `src/maternal_risk_ai/schemas/demo_recording.py`
- `apps/provider_app/recordings.py`
- `tests/test_presentation.py`
- `docs/presentation_workflow.md`

Modified files:

- `.env` (local model/pricing/presentation settings only; credentials preserved)
- `.env.example`, `.gitignore`, `.vscode/launch.json`, `README.md`
- `src/maternal_risk_ai/config/settings.py`
- `src/maternal_risk_ai/config/agent_models.py`
- `src/maternal_risk_ai/live_agents.py`
- `src/maternal_risk_ai/services/provider_dashboard.py`
- `src/maternal_risk_ai/services/live_budget.py`
- `src/maternal_risk_ai/services/clinical_review_service.py`
- `src/maternal_risk_ai/schemas/clinical_review.py`
- `src/maternal_risk_ai/schemas/diagnostics.py`
- `src/maternal_risk_ai/schemas/provider.py`
- `src/maternal_risk_ai/tools/clinical_review_tools.py`
- `apps/provider_app/app.py`
- `apps/provider_app/components.py`
- `apps/provider_app/diagnostics_panel.py`
- `tests/test_provider_dashboard.py`
- `tests/test_live_execution.py`

No dependencies were installed. No prediction, SHAP, knowledge-base approval, reference-document, visit-allowlist, token-limit, timeout, or clinical-release-rule changes were made. DeepEval and a separate evaluation dashboard were not implemented.
