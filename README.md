# Maternity Risk App: An Orchestrated Multi-Agent AI System for Explainable Maternal Risk Assessment and Nutrition Guidance

Maternity Risk App is a provider-facing research prototype that combines authoritative prediction records, structured evidence retrieval, bounded OpenAI Agents SDK orchestration, and deterministic validation. It helps users inspect pregnancy-risk trajectories, understand supplied feature contributions, and retrieve diagnosis-specific nutrition education.

> **This project is a research and educational prototype. It is not a clinically validated medical device and must not be used to make autonomous clinical decisions. All clinical interpretation and treatment decisions remain the responsibility of qualified healthcare professionals.**

**Current scope:** four implemented SDK agents, a Streamlit provider dashboard, synthetic longitudinal data, offline mocked execution, explicitly authorized OpenAI execution, and local diagnostics/recorded replay. **A trained predictive neural network, actual model-derived SHAP computation, FastAPI endpoints, and the separate evaluation application are not implemented.**

## Project Overview

The application targets obesity-related risk interpretation for four pregnancy complications:

1. Gestational diabetes mellitus (GDM).
2. Preeclampsia.
3. Emergency cesarean delivery.
4. Large-for-gestational-age (LGA) birth or macrosomia.

The intended architecture separates supervised prediction from agent reasoning. The predictive layer owns probabilities and risk classifications; agents must never independently calculate, modify, or override them. **In the current prototype, the authoritative records are precomputed synthetic mock predictions**, not outputs from a clinically validated trained model.

The bundled fixture generator uses hand-authored additive logit scores and configured thresholds. It supplies top-five additive contributions in a SHAP-compatible record format. These are labeled mock evidence; they are **not SHAP values computed with the `shap` library against a trained model**. The running dashboard retrieves these existing records rather than training or invoking a predictive model.

Agents retrieve this structured evidence, construct tightly constrained explanations, retrieve versioned nutrition passages, and submit candidate content to the configured review and release boundaries. Predictions and educational guidance remain distinct from confirmed diagnoses and personalized treatment.

## Problem Statement and Intended Users

Risk probabilities alone do not show which recorded features contributed to a prediction, whether information was missing, how the estimate changed across visits, or whether an outcome has already been diagnosed and masked. Providers also need traceable information sources and visible uncertainty when reviewing educational guidance.

The intended users are **obstetricians and prenatal healthcare professionals**. The prototype supports interpretation and information retrieval. It does not diagnose patients, prioritize clinical interventions autonomously, prescribe treatment, or replace professional judgment.

The current Complication selector deliberately requests one outcome for explanation and nutrition retrieval. It is not a diagnosis and does not change the four prediction records. Automatic highest-risk clinical prioritization is not enabled.

## System Architecture

### Implemented agents and responsibilities

| Component | Responsibility | Implementation |
| --- | --- | --- |
| Orchestrator Agent | Calls only the specialist tools authorized by the selected workflow and returns a structured delegation receipt. | [orchestrator.py](src/maternal_risk_ai/agents/orchestrator.py) |
| Risk Explainability Agent | Retrieves the selected prediction, feature definitions, permitted claims, warnings, and top-five contributions; returns a grounded explanation or abstention. | [risk_explainability.py](src/maternal_risk_ai/agents/risk_explainability.py) |
| Nutrition Recommendations Agent | Retrieves the selected diagnosis's permitted reference content and returns source-exact general education or abstention. | [nutrition.py](src/maternal_risk_ai/agents/nutrition.py) |
| Clinical Safety Review Agent | In full-review mode, evaluates supplied statements for clinical-language concerns and returns structured findings tied to exact statements and evidence. | [clinical_safety.py](src/maternal_risk_ai/agents/clinical_safety.py) |

### Coordination and state

The Orchestrator is an SDK `Agent`, executed with `Runner.run`; it is not merely a deterministic service. However, its authority is deliberately narrow:

- Python determines the permitted components from `risk_explanation`, `nutrition`, or `combined`. Combined execution enforces Risk before Nutrition.
- SDK `@function_tool` wrappers, `run_risk_explanation` and `run_nutrition_education`, call the existing specialist Python services. Each specialist then executes its own SDK agent.
- The implementation does **not** use SDK handoffs or `Agent.as_tool()`. Delegation is implemented through custom SDK function tools.
- Request-scoped `WorkflowState`, passed through `RunContextWrapper`, holds the pinned source, component statuses, validated outputs, review evidence, budget counters, and events. Specialist contexts hold their retrieved evidence and tool state.
- Delegation tools return compact component/status observations to the Orchestrator. Full specialist results remain in Python state; Python performs mandatory review and assembles the final report.
- SDK output schemas, output guardrails, run hooks, and turn limits complement independent application validation. The LLM cannot authorize clinical release.

This provides a **bounded ReAct-style tool-use cycle**: a model requests an allowed action, observes its tool result, and returns structured output. It is not an unrestricted planner, autonomous diagnosis-selection loop, or exposed chain-of-thought system. No persistent conversational memory is used for clinical evidence.

### Actual workflow

```mermaid
flowchart TD
    UI["Provider Streamlit interface"]
    CSV["Existing synthetic prediction and SHAP-style CSV records"]
    REPO["Read-only repository and input validation"]
    STATE["Python orchestration service and pinned WorkflowState"]
    ORCH["SDK Orchestrator Agent"]
    DELEGATE["Authorized function-tool delegation"]
    RISK["SDK Risk Explainability Agent"]
    RTOOL["get_explanation_context"]
    NUT["SDK Nutrition Recommendations Agent"]
    NTOOL["get_nutrition_reference"]
    KB["Versioned nutrition KB, DOCX sources, exercise manifest"]
    RG["Deterministic prediction and SHAP validation"]
    NG["Deterministic nutrition and citation validation"]
    POLICY{"Nutrition review policy"}
    REVIEW["SDK Clinical Safety Review Agent and evidence tool"]
    SOURCE["Local source-only verification; no nutrition review LLM call"]
    RELEASE["Deterministic component release policy"]
    REPORT["Released results, abstentions, or partial failure"]
    LOG["Sanitized local diagnostics and usage events"]
    FUTURE["Planned trained-model prediction service"]
    UI --> REPO
    CSV --> REPO
    REPO --> UI
    REPO --> STATE
    STATE --> ORCH
    ORCH --> DELEGATE
    DELEGATE --> RISK
    DELEGATE --> NUT
    RISK --> RTOOL
    REPO --> RTOOL
    NUT --> NTOOL
    REPO --> NTOOL
    KB --> NTOOL
    RTOOL --> RISK
    NTOOL --> NUT
    RISK --> RG
    NUT --> NG
    RG --> REVIEW
    NG --> POLICY
    POLICY -->|full_clinical_review| REVIEW
    POLICY -->|source_only_demo| SOURCE
    REVIEW --> RELEASE
    SOURCE --> RELEASE
    RELEASE --> REPORT
    REPORT --> UI
    STATE --> LOG
    FUTURE -.-> CSV
```

Arrows summarize evidence and control flow; specialist tool results are consumed by their SDK agents before output validation. Review is invoked by Python after specialist collection, not selected by the Orchestrator LLM. Safe abstentions contain no clinical advice and do not require semantic review. The future prediction-service node is explicitly planned; the present input is the existing fixture repository.

## Technology Stack

| Technology | Actual use |
| --- | --- |
| Python | Package declares Python **3.11+**; verification used Python **3.13**. |
| OpenAI Agents SDK | `openai-agents==0.25.0`: agents, function tools, `Runner`, Pydantic outputs, output guardrails, model adapters, and hooks. |
| OpenAI Python SDK | `openai==3.57.0`: explicitly enabled Responses API execution with retries disabled. |
| Streamlit and Plotly | Provider interface, longitudinal probability trajectories, SHAP-style contribution charts, review/status displays, diagnostics, and replay controls. |
| Pydantic and pydantic-settings | Typed requests, immutable evidence/output contracts, validation, and environment configuration. |
| pytest and Streamlit AppTest | Offline unit/integration/UI testing; scripted SDK models and mocked HTTP inference. |
| SQLite | Standard-library `sqlite3` persistence for sanitized local diagnostic events. |
| Python standard library | CSV/JSON retrieval, exact `Decimal` values, hashing, DOCX ZIP/XML extraction, asynchronous execution, and local recording integrity checks. |

`pandas`, NumPy, scikit-learn, SHAP, FastAPI, and Uvicorn are declared dependencies in [pyproject.toml](pyproject.toml). Their presence does not establish a trained ML pipeline or an implemented FastAPI service. Application evidence retrieval uses the standard-library CSV reader. The ML protocols, API entry point, evaluation modules, and evaluation dashboard remain placeholders. DeepEval is not implemented or declared as a dependency.

## Repository Structure

```text
.
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── apps/
│   ├── provider_app/
│   │   ├── app.py                  # Streamlit entry point
│   │   ├── components.py           # Released outputs and review displays
│   │   ├── charts.py               # Longitudinal and contribution charts
│   │   ├── diagnostics_panel.py    # Local diagnostic UI
│   │   └── recordings.py           # Explicit save/replay controls
│   └── evaluation_dashboard/
│       └── app.py                  # Placeholder; not a runnable evaluation UI
├── src/maternal_risk_ai/
│   ├── agents/                    # Four active SDK definitions plus legacy placeholders
│   ├── tools/                     # Scoped evidence retrieval and delegation
│   ├── services/                  # Orchestration, routing, review, release, budgets, UI adapters
│   ├── data_access/               # CSV/KB repositories, SQLite and recording stores
│   ├── schemas/                   # Pydantic evidence, agent, review and telemetry contracts
│   ├── guardrails/                # Independent deterministic validation
│   ├── config/                    # Settings, per-agent models/prices, startup checks
│   ├── demo_models/               # Scripted SDK models for offline demonstrations
│   ├── ml/                        # Protocols and placeholders, not trained inference
│   ├── evaluation/                # Placeholder evaluation modules
│   ├── api/main.py                # Placeholder; no HTTP routes
│   ├── live_agents.py             # Opt-in live CLI and local preflight
│   └── live_explain.py            # Compatibility entry point for isolated Risk
├── data/
│   ├── knowledge/
│   │   ├── nutrition.json
│   │   └── nutrition_demo_manifest.json
│   └── synthetic/
│       └── Maternity_Risk_GPT_200_Synthetic_Pregnancies/
│           ├── dictionary_source.csv
│           ├── config.json
│           ├── generate_demo.py   # Fixture generator; not run during normal setup
│           └── data/              # Existing longitudinal tables and validation report
├── docs/
│   ├── examples/                  # Scripted examples and sanitized diagnostic examples
│   ├── presentation_workflow.md
│   ├── source_only_review.md
│   ├── nutrition_source_review.md
│   └── ...                        # Milestone notes and four nutrition DOCX sources
├── scripts/
│   ├── demo_orchestrator_offline.py
│   ├── demo_milestone_5_offline.py
│   ├── measure_risk_payload_offline.py
│   └── import_nutrition_sources.py
├── tests/                         # Default offline suite, including integration/UI tests
├── live_tests/                    # Separate explicitly opted-in paid smoke test
└── notebooks/                     # EDA/modeling directories with placeholders only
```

Legacy filenames such as `src/maternal_risk_ai/agents/explainability_agent.py`, `src/maternal_risk_ai/agents/nutrition_agent.py`, and `src/maternal_risk_ai/agents/safety_agent.py` are placeholders; use the active files linked in the architecture table. There is no notebook-based model-selection implementation.

### Synthetic evidence and provenance

The supplied fixture contains **200 pregnancies, 1,980 prenatal visits, 4,720 outcome prediction rows, and 21,250 contribution rows**. These counts were checked against the CSV files and the fixture's [validation report](data/synthetic/Maternity_Risk_GPT_200_Synthetic_Pregnancies/data/validation_report.json). Prediction-bearing visits are a subset of all visits; masked rows are not active probability estimates.

Within the [fixture data directory](data/synthetic/Maternity_Risk_GPT_200_Synthetic_Pregnancies/data/), the serving repository reads seven evidence tables: `pregnancies.csv`, `prenatal_visits.csv`, `feature_snapshot.csv`, `predictions.csv`, `shap_top5.csv`, `observations.csv`, and `snapshot_observation_sources.csv`, plus `config_used.json`. Pregnancy/visit/run/snapshot identifiers connect them; contribution rows link to prediction IDs and ranks. Records preserve timestamps, model/preprocessing/calibration/threshold versions, masking status, feature values, and contribution scale.

Future outcome events, training labels, and scenario metadata are present for fixture development but are not loaded by the serving repository. The generator's demo highest-probability lookup is not the application's nutrition-prioritization policy. Observation availability is checked against the snapshot cutoff to reject future evidence. The dashboard uses the repository's explicit provenance-flagging option; this does not permit contradictory evidence, and incomplete evidence can still lead to abstention.

## Installation and Setup

### 1. Prerequisites and clone

Use Python 3.11 or newer and Git. Python 3.13 was used for the verified local tests. Replace the marked URL placeholder with the actual public project repository URL; no repository URL is assumed here.

```bash
git clone https://github.com/LalliBlan/maternity-risk-app-shared.git maternity-risk-app
cd maternity-risk-app
```

Run subsequent commands from the directory containing `pyproject.toml`. The public repository must include the supplied synthetic tables, dictionary, knowledge-base JSON files, and original nutrition DOCX files. A Python wheel alone does not supply the documented repository-based data layout.

### 2. Create and activate an environment

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
```

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

If PowerShell activation is restricted, use `.\.venv\Scripts\python.exe` directly in place of `python`. Do not overwrite an existing configured `.env` when updating a checkout.

The install command comes from the project's setuptools configuration and `dev` extra. **A clean installation from a public clone and Windows execution were not performed during this README verification.** Most dependency ranges are not locked, so a fresh resolver may choose different versions. No data regeneration, ingestion, model training, or external database initialization is needed for the supplied offline demo. Local diagnostic/recording directories are created when those features are used.

### 3. Environment and secure credentials

`.env.example` is the configuration template. `.env` is gitignored. **Offline demonstrations and default tests need no OpenAI key.** Keep credentials out of source code, terminal output, screenshots, recordings, and Git history. For a later paid test, enter your own key in the local `OPENAI_API_KEY` field using an editor.

Useful defaults and controls:

| Setting | Behavior |
| --- | --- |
| `APP_ENV` | Defaults to `development`; demo/live/diagnostic features require an allowed local environment. |
| `LIVE_API_ENABLED` | Defaults to `false`; enabling it alone does not submit a paid request. |
| `OPENAI_MODEL`, `AGENT_MODEL_OVERRIDES` | Global model fallback and per-agent model/reasoning/verbosity settings. |
| `LIVE_MODEL_PRICES` | Exact-model input/output rates and pricing date for conservative cost accounting. Missing/mismatched prices block live execution. |
| `NUTRITION_SOURCE_POLICY` | Defaults to `strict`; exercise guidance requires explicit `demo`. |
| `NUTRITION_REVIEW_POLICY` | Defaults to `full_clinical_review`; optional `source_only_demo` has additional context restrictions. |
| `PRESENTATION_MODE_ENABLED` | Defaults to `false`; enables local presentation/replay controls. |
| `DEVELOPER_DIAGNOSTICS_ENABLED` | Defaults to `false`; cannot expose diagnostics in production. |
| `LIVE_ALLOWED_VISIT_IDS` | Template allows `PG00001_V05`; other live visits require explicit authorization in configuration. |
| `LIVE_MAX_COST_USD` | Template defaults to `$0.50`; execution stops if reservations cannot fit. |
| `PRESENTATION_MAX_COST_USD` | Explicit local combined-run allowance, up to `$10`, subject to conservative full-workflow preflight. |

For offline presentation features, edit the existing entries in `.env`:

```dotenv
APP_ENV=development
LIVE_API_ENABLED=false
PRESENTATION_MODE_ENABLED=true
DEVELOPER_DIAGNOSTICS_ENABLED=true
NUTRITION_SOURCE_POLICY=strict
NUTRITION_REVIEW_POLICY=full_clinical_review
```

The sidebar starts in Strict nutrition / Full clinical review and requires explicit selection of the exercise policies. The template remains the public default; local presentation settings are not universal production settings.

### 4. Optional model configuration for live testing

Independent overrides use the keys `orchestrator`, `risk`, `nutrition`, and `clinical_review`. The local presentation profile supports the following configuration; model names are not hard-coded in the agent workflow:

| Agent | Presentation model | Reasoning | Verbosity |
| --- | --- | --- | --- |
| Orchestrator | `gpt-5.4-mini` | `none` | `low` |
| Risk Explainability | `gpt-5.5` | `low` | `low` |
| Nutrition | `gpt-5.4-mini` | `none` | `low` |
| Clinical Safety Review | `gpt-5.5` | `low` | `low` |

```dotenv
AGENT_MODEL_OVERRIDES={"orchestrator":{"model":"gpt-5.4-mini","reasoning_effort":"none","verbosity":"low"},"risk":{"model":"gpt-5.5","reasoning_effort":"low","verbosity":"low"},"nutrition":{"model":"gpt-5.4-mini","reasoning_effort":"none","verbosity":"low"},"clinical_review":{"model":"gpt-5.5","reasoning_effort":"low","verbosity":"low"}}
```

Before enabling live execution, supply `LIVE_MODEL_PRICES` entries for every configured model, each with `input_usd_per_million`, `output_usd_per_million`, and `pricing_as_of`. Alternatively, the legacy global pricing fields are accepted only for their exactly named model. Verify current provider prices and account access before a paid run. Pro-model configurations remain available for comparisons; the resolver rejects unsupported reasoning combinations for recognized models. No API key is required merely to import agent modules.

## Running the Provider Application

With the environment activated:

```bash
python -m streamlit run apps/provider_app/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Open **http://127.0.0.1:8501**. The application starts in **Offline Demo**. The existing UI still contains its earlier product label; this README uses the capstone name Maternity Risk App without changing application code.

The provider interface supports:

- Synthetic pregnancy, prenatal visit, prediction run, and complication selection.
- Risk explanation, Nutrition, and Combined workflows.
- All four authoritative probability/category/status cards and recorded source versions.
- Longitudinal probability curves by gestational age, including a selected-visit marker; masked/missing scores remain gaps. Connecting lines are not intervening predictions.
- Top-five supplied contribution charts, feature values, imputation warnings, and evidence identifiers.
- Separate specialist, clinical-review, and orchestration results, with component release decisions.
- Latency, token counts, estimated cost, and local diagnostic timelines when enabled.
- Collapsed **Advanced execution settings**, explicit paid-run confirmation, and optional local recording/replay.

Stop an existing server before starting another on the same port. After changing Python settings/schema definitions, fully restart Streamlit; refreshing the browser does not replace cached imported classes. Optional local VS Code launch configurations may exist, but `.vscode/` is ignored by this repository: terminal commands above do not depend on them. In VS Code, select the project virtual environment as the interpreter.

### Nutrition source and review policies

These are separate controls; **Offline Demo does not automatically permit unapproved nutrition material**.

| Control | Policy | Result |
| --- | --- | --- |
| Nutrition sources | `strict` | Requires approved, applicable references with valid approval scope/dates/content binding and verified citations. All four bundled documents remain unapproved, so current strict requests abstain. |
| Nutrition sources | `demo` | Local synthetic exercise only. Uses the separate hash-bound exercise manifest, verifies original passage/citation links, retains restrictions and unapproved/unverified metadata. |
| Nutrition review | `full_clinical_review` | SDK semantic review plus deterministic validation/release. Flagged or blocked content is withheld for human review. |
| Nutrition review | `source_only_demo` | Requires local presentation mode and nutrition `demo`; deterministic source/grounding verification, **no nutrition LLM clinical-language assessment**. Risk still receives full clinical review. |

Source-only success is labeled **“Source verified — clinical safety not assessed.”** It does not change source approval, independently verify external citations, or bypass deterministic release restrictions. Both review policies preserve the warning **“Exercise-only nutrition education. Sources have not been clinically approved.”** Changing source/review policy invalidates old responses and paid confirmation.

### Optional live execution

Configure credentials, model-specific prices, permitted visits, and a sufficient reviewed budget before setting `LIVE_API_ENABLED=true`. Local preflight does not contact OpenAI or verify account credentials/model access:

```bash
python -m maternal_risk_ai.live_agents --preflight --mode orchestrator --visit-id PG00001_V05 --outcome gdm
```

Then either choose **Live OpenAI** in the dashboard and authorize one paid request, or deliberately execute the following **paid** command:

```bash
python -m maternal_risk_ai.live_agents --live --mode orchestrator --visit-id PG00001_V05 --outcome gdm
```

CLI `orchestrator` mode runs the combined SDK workflow. Direct `risk`, `nutrition`, and `review` modes reuse specialist/review services without the SDK coordinator. CLI Nutrition mode requires explicit demo source policy. No live commands were executed for this README update.

The live adapter enforces per-request reservations, model-call/tool-call/turn limits, shared token limits, layered deadlines, and no automatic retries. A conservative cost preview is not a billing guarantee. The token stop is based on returned usage; one in-flight response can cross the shared token cap. Unknown provider usage after a failed/timed-out request retains its reservation and stops further calls. Presentation mode does not bypass these controls.

### Recorded Live Demonstration

A fully completed, released live result can be saved explicitly through the dashboard to gitignored `artifacts/demonstrations/`. Records include versions, selection/policies, source fingerprint, structured outputs, sanitized usage metadata, and local HMAC integrity protection. Partial, failed, abstained, offline, or replayed results cannot be saved as new live demonstrations.

Replay requires a matching pregnancy/visit/run/outcome/workflow/source policy/review policy, unchanged source fingerprint, and current deterministic release checks. It needs no new API call or key. The UI labels it **Recorded live OpenAI demonstration**; it is historical output, not fresh semantic review. Local integrity checks are not independent provider attestation. No saved live responses are required or distributed for the offline setup.

## Running Tests

Run the complete default offline suite:

```bash
python -m pytest -q
```

Useful existing subsets:

```bash
python -m pytest -q tests/unit tests/integration
python -m pytest -q tests/test_orchestrator.py tests/test_milestone_5.py tests/test_source_review.py
python -m pytest -q tests/test_provider_dashboard.py tests/test_presentation.py tests/test_dashboard_startup.py
python -m pytest -q tests/test_live_execution.py tests/test_live_latency.py tests/test_agent_model_configuration.py tests/test_diagnostics.py
```

**Verified on November 23, 2026:** **615 passed, 0 failed, 0 skipped**, in **73.25 seconds**, from an actual execution of `python -m pytest -q` in the existing Python 3.13 environment during this README update. This is a point-in-time test result, not a clinical accuracy or general reliability score. No JUnit report was created for this documentation-only change.

`tests/conftest.py` removes the API key from the test environment, disables SDK tracing, blocks socket networking, and fails the suite if a network attempt occurs. Scripted models exercise the actual SDK runner, tools, schemas, and deterministic guards. Tests also replace the OpenAI HTTP transport with an in-memory mock to verify request serialization without paid inference. Tests named “live execution” under `tests/` are still offline.

`pyproject.toml` limits default discovery to `tests/`. The separate `live_tests/` smoke test requires an explicit mode, opt-in flag, enabled live configuration, and credentials:

```bash
# Safe: the separate live test skips without its explicit opt-in flags.
python -m pytest -q live_tests

# PAID: execute only after reviewing configuration, account access, and costs.
python -m pytest -q live_tests --run-live --live-mode risk
```

Other explicitly selected live modes are `nutrition`, `review`, and `orchestrator`. The live test runs one existing synthetic case; it is not a full-dataset evaluation. It can accept a partial result or abstention, so a passing smoke test is not proof that every component was released. It was not run with paid opt-in during this update. VS Code's Testing panel can discover `tests/` after selecting the virtual environment and configuring pytest.

## Example Workflow

Use the existing synthetic pregnancy **PG00001**, visit **PG00001_V05**, run **RUN_PG00001_V05**, outcome **GDM**:

1. Choose the case and **Combined analysis** in the provider interface.
2. The repository loads the immutable visit context and all four outcome records. The GDM fixture is `scored`, with probability `0.1186577218`, category `Low`, and model version `MOCK_NO_TRAINED_NN_v1`; these are synthetic values read directly from the supplied CSV.
3. Python authorizes both delegation tools. The SDK Orchestrator invokes Risk and then Nutrition for the selected outcome; it does not decide which diagnosis is clinically most important.
4. Risk retrieves permitted feature claims and supplied contributions through `get_explanation_context`. SDK and independent validators check the structured explanation against the source.
5. Nutrition retrieves diagnosis-specific passages through `get_nutrition_reference`. Strict mode abstains on the bundled unapproved sources. Explicit **Demo — Exercise Only** permits applicable exercise passages while retaining warnings.
6. Python applies the selected review policy. Full review can flag even source-exact language; source-only nutrition review verifies grounding without claiming clinical assessment. Risk retains full review.
7. The deterministic release policy exposes only permitted content, or returns an abstention, failure, or partial response requiring provider attention.

For reproducible **mocked** demonstrations without a browser or credentials:

```bash
python scripts/demo_orchestrator_offline.py
python scripts/demo_milestone_5_offline.py --nutrition-source-policy demo
```

Both scripts were executed successfully during README verification with networking blocked and without output-file arguments. The first demonstrates strict-mode abstention/partial results; the second demonstrates all four nutrition exercise contexts plus an intentionally flagged case. Its clinical review is scripted, not evidence of clinical validity.

Representative existing outputs:

- [Risk explanation](docs/example_risk_explanation.json).
- [Scripted combined GDM exercise](docs/examples/milestone_5/demo_gdm.json).
- [Intentionally flagged nutrition example](docs/examples/milestone_5/demo_gdm_flagged.json).
- [Provider demonstration snapshot](docs/examples/milestone_7_provider_demo.json).
- [Simulated authentication-failure diagnostics](docs/examples/milestone_7_1_simulated_auth_failure.json).

These are stored development examples, not new live results. Older examples may predate newer optional metadata fields.

## Safety, Guardrails, and Human Oversight

The implementation uses multiple independent boundaries:

- **Input and temporal validation:** Pydantic contracts, table schemas, unique identifiers, relationships, observation availability, and pinned visit/run context. Contradictory or future evidence is rejected.
- **Prediction integrity:** exact comparison against source records; agents cannot supply replacement probabilities or categories. Masked values are not converted into zero risk.
- **SHAP grounding:** feature identity/value, rank, contribution, direction, scale, snapshot/prediction references, and required limitations are checked. Contributions are associations in log odds, not causal effects or percentage-point changes.
- **Restricted language:** Risk claims must match application-supplied templates and their source evidence. Nutrition output is compared against the expected source-derived structured draft. Arbitrary paraphrases or extra advice are rejected; this is not unconstrained personalized recommendation generation.
- **Nutrition provenance:** diagnosis/version routing, original document hashes, source-exact passages, citation identities, approval policy, exercise permissions, applicability, and provider-review conditions. Internal citation matching is distinct from external verification of the underlying clinical claim.
- **Scoped tools:** retrieval functions have pinned identifiers and bounded calls. Agents cannot supply arbitrary file paths/SQL, search the web freely, mutate source records, or change policies. Separate Python infrastructure writes diagnostics and explicitly requested recordings.
- **Clinical review:** full mode checks exact statements for causal overstatement, diagnosis confusion, unsupported interpretation/treatment, citation support, missing limitations/restrictions, and misleading language. Structured findings themselves must pass validation. This LLM review is not clinical certification.
- **Release control:** Python revalidates specialists and review receipts, checks hashes/policies, and withholds affected content after failure, timeout, or required human review. A successful independent component may remain released as a partial result.
- **Operational control:** explicit paid consent, synthetic-only live input, visit allowlisting, local-environment gates, bounded execution, and no silent retries. Human review is a visible status, not an implemented referral/notification system.
- **Tracing/privacy:** SDK remote tracing and response storage are disabled for controlled runs. Application-owned allowlisted metadata records stages, tools, models, validation/release outcomes, latency, usage, and failure codes. Raw prompts, credentials, and rejected clinical text are not included in diagnostic events.

Clinical review findings, absent/unapproved/inapplicable evidence, provenance limitations, or runtime failure must not be represented as comprehensive approval. Source-only nutrition review explicitly leaves clinical-language safety unassessed. All exercise content remains for qualified human review.

## Evaluation and Testing

### Predictive model evaluation — planned

A future supervised multi-label model needs per-outcome ROC AUC and PR AUC, Brier score, calibration curves/calibration error, and subgroup performance analysis. Longitudinal splitting must avoid pregnancy-level leakage, and masking/label timing require explicit evaluation. External validation and clinical review are prerequisites for clinical use.

No trained model, measured predictive discrimination/calibration results, fairness benchmark, or completed evaluation implementation exists here. The fixture validation report checks structural consistency and mock arithmetic; it is **not** a model-performance report.

### Multi-agent evaluation — implemented checks and remaining work

Implemented tests cover prediction integrity, selected-outcome SHAP grounding, correct retrieval/tool arguments, source-exact nutrition/citations, masking/abstention, adversarial invalid outputs, review/release decisions, production restrictions, timeout/budget propagation, UI state invalidation, and replay integrity.

Local telemetry already captures run IDs, component/model versions, execution stages, tool outcomes, validation status, review status, latency, token usage when known, estimated cost/reservations, and sanitized failure/abstention reasons. Developer Diagnostics reads these events from SQLite with bounded retention. Unknown usage remains explicitly unknown. Clinical finding categories appear in workflow evaluation events; not every underlying finding detail is persisted in the SQLite diagnostic schema.

What remains planned is a repeatable evaluation application/pipeline that aggregates these checks across cases and model versions, measures retrieval relevance and explanation faithfulness with an appropriate reference set, quantifies hallucinations/tool correctness, and evaluates clinical usefulness with qualified reviewers. **The separate Agent Evaluation Application is the next development priority.** Existing diagnostics are not that evaluation application. DeepEval/LLM-as-judge scoring is not currently implemented.

## Current Implementation Status

| Component | Status | Evidence / Notes |
| --- | --- | --- |
| Synthetic mock scorer/fixtures | Implemented | The [fixture generator](data/synthetic/Maternity_Risk_GPT_200_Synthetic_Pregnancies/generate_demo.py) contains additive fixture scoring; existing CSV predictions are served at runtime. Not trained ML. |
| Supervised multi-label predictive model | Planned | `src/maternal_risk_ai/ml/model_interface.py` is a protocol; `src/maternal_risk_ai/ml/predictor.py` and `src/maternal_risk_ai/services/prediction_service.py` are placeholders. |
| Actual model-derived SHAP computation | Planned | `src/maternal_risk_ai/ml/explainability.py` is a protocol. Current serving uses supplied mock contributions. |
| Orchestrator | Implemented | SDK Agent, scoped delegation tools, shared request state, deterministic authorization and final assembly. |
| Risk Explainability Agent | Implemented | Structured retrieval, permitted claims, exact grounding, warnings and abstention. |
| Nutrition Agent | Implemented | Versioned lookup and source-exact education; clinical source approval remains incomplete. |
| Clinical Safety Review Agent | Implemented | SDK full review and deterministic local nutrition source-only policy; neither is clinical certification. |
| Provider application | Implemented | Streamlit/Plotly case browser, three workflows/modes, policy controls, reviewed output and diagnostics. |
| Deterministic guardrails/release | Implemented | Independent Python checks at retrieval, agent output, delegation, review, replay, and final release. |
| Offline automated tests | Implemented | 615 passing tests in the verified local run; mocked inference and blocked networking. |
| Integration tests | Implemented | Offline repository/SDK/HTTP/UI integration plus a separate opt-in paid smoke-test entry point. |
| Live execution and local diagnostics | Implemented | Explicit one-case execution, model-specific reservations, telemetry and SQLite panel. |
| Recorded live replay | Implemented | Explicit save, integrity/source/policy binding, deterministic revalidation, historical labeling. |
| Predictive/agent evaluation pipelines | Partially implemented | Contract tests and telemetry exist; general evaluation modules are placeholders, no benchmark dashboard. |
| Agent Evaluation Application | Planned | `apps/evaluation_dashboard/app.py` is a placeholder. |
| FastAPI service | Planned | `src/maternal_risk_ai/api/main.py` has no routes or runnable API. |
| Literature agent/vector search | Planned | Legacy placeholders; no active literature retrieval, embeddings, or vector database. |

## Known Limitations

- Synthetic scenarios and hand-authored scores do not establish clinical realism, predictive accuracy, generalizability, or benefit.
- Current top-five contributions are mock additive associations; omitted features, imputation, and incomplete derived-feature lineage limit interpretation.
- The knowledge base has four diagnosis-specific source documents, all clinically unapproved and with externally unverified citations. The exercise manifest authorizes only a subset of their recommendations in specified contexts.
- Exact-text validation constrains language flexibility. A clinically questionable source passage can still be source-exact; full review may flag it, and source-only mode does not assess its clinical safety.
- Highest-risk automatic routing and personalized clinical treatment are not implemented.
- Sequential tool/model calls can be slow, consume tokens, or exceed configured budgets. A completed API request does not guarantee a released result.
- No authentication/role-management, production deployment assurance, clinical governance approval, or real-patient data workflow is provided. Keep this prototype local and synthetic.
- Local artifacts are not part of a public reproducibility package; saved example JSON and mock tests do not prove live model quality.
- Package data/distribution, fresh-install portability, dependency locking, and CI need further work. The Python declaration does not establish testing on every supported OS/version.
- Some milestone notes and legacy docstrings describe earlier stages. The active code and this verified README take precedence when identifying implemented functionality.

## Future Development Roadmap

1. Build the separate **Agent Evaluation Application** with Streamlit and Plotly, consuming sanitized events and explicit evaluation datasets.
2. Add repeatable evaluation pipelines around existing pytest checks; introduce DeepEval only where its metrics, reference data, cost, and opt-in behavior are justified.
3. Measure SHAP grounding, retrieval relevance, faithfulness, hallucinations, and tool-call correctness across scenarios and model versions.
4. Extend existing safety-failure metadata into explicit escalation monitoring and review workflows.
5. Aggregate and compare the latency, tokens, and estimated costs already collected; add reproducible experiment reporting.
6. Train and validate the supervised multi-label model, calibrate outputs, evaluate subgroups, and connect real model-derived SHAP through the ML interfaces.
7. Obtain qualified review of nutrition sources, externally verify citations, strengthen applicability rules, and version approvals without altering historical provenance.
8. Improve installation/packaging, licensing, CI, documentation consistency, deployment controls, and clinical governance readiness.

These are planned extensions; they must not be inferred from placeholder modules or installed dependencies.

## For Capstone Reviewers

1. **Start with the four active agent files** linked in System Architecture, then inspect [orchestrator_service.py](src/maternal_risk_ai/services/orchestrator_service.py), [orchestration_tools.py](src/maternal_risk_ai/tools/orchestration_tools.py), and [orchestration_state.py](src/maternal_risk_ai/services/orchestration_state.py).
2. **Run the local demo:** install the editable package, launch [apps/provider_app/app.py](apps/provider_app/app.py), select `PG00001_V05` / GDM / Combined, keep Offline Demo, and explicitly choose Demo nutrition if you want exercise recommendations. Use Full clinical review to exercise all four scripted agents.
3. **Run tests:** `python -m pytest -q`. No key or paid request is needed. Read [tests/conftest.py](tests/conftest.py) for the offline enforcement.
4. **Inspect inputs:** [the fixture directory](data/synthetic/Maternity_Risk_GPT_200_Synthetic_Pregnancies/), [example agent inputs](data/synthetic/Maternity_Risk_GPT_200_Synthetic_Pregnancies/data/example_agent_inputs.json), [nutrition KB](data/knowledge/nutrition.json), and [exercise manifest](data/knowledge/nutrition_demo_manifest.json).
5. **Inspect outputs:** use the linked examples above and [docs/examples/](docs/examples/). They are explicitly development/synthetic examples, not validated clinical findings.
6. **Inspect safety and review:** [guardrails/](src/maternal_risk_ai/guardrails/), [release_policy.py](src/maternal_risk_ai/services/release_policy.py), and [source_review.py](src/maternal_risk_ai/services/source_review.py).
7. **Inspect telemetry:** [schemas/diagnostics.py](src/maternal_risk_ai/schemas/diagnostics.py), [services/diagnostics.py](src/maternal_risk_ai/services/diagnostics.py), and [diagnostic_store.py](src/maternal_risk_ai/data_access/diagnostic_store.py). Runtime SQLite/events/recordings belong under ignored `artifacts/` subdirectories and are not required for review.

### Public repository readiness

Publish the project directory containing this README, not an unrelated parent workspace. Confirm that all required source/data/reference files are actually tracked and available from the public clone; `.gitignore` alone does not publish files or remove previously committed secrets. The publication copy was prepared separately from the working application. On November 29, 2026, all 615 offline tests passed against the copied source using the existing Python environment (0 failed, 0 skipped; 71.58 seconds). A fresh installation from the public repository has not yet been verified. The included `.vscode/launch.json` supplies the existing launch configurations and is required by two offline tests; other local VS Code settings remain excluded.

No project license, dependency lockfile, or CI workflow was found. Confirm rights to redistribute the nutrition documents and synthetic source materials, add an appropriate license and reproducibility/CI documentation as separate work, and review DOCX metadata before publication. Exclude `.env`, private workspaces, temporary Office files, diagnostic databases, and saved demonstration integrity keys. A bounded text scan of project code/data/docs found no API-key-shaped strings; this is not a full Git-history, binary-metadata, or security audit.

The README paths, CLI arguments, source/dependency descriptions, and simple Mermaid node/edge structure were checked against the local repository. Mermaid rendering in GitHub, fresh package installation from the public URL, Windows execution, and paid live execution were not verified during this documentation-only update.

## Author

**Citlalli Blanchet**  
Agentic AI Capstone Project
