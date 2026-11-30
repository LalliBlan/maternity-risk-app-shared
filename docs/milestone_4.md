# Milestone 4 — Orchestrator Agent

Implemented with the existing OpenAI Agents SDK 0.25.0 and existing specialist
services. No packages were installed and no live API calls were made. The
predictor, synthetic dataset, nutrition knowledge base, and source documents
were not changed. No provider UI or Clinical Safety/Review Agent was implemented.

## Delegation and authority

`services/orchestrator_service.py:orchestrate` accepts a typed request plus explicit
SDK `Model` objects and existing repository/dictionary/knowledge dependencies.
It validates the request, retrieves one immutable `ExplanationContext`, and pins
the resolved prediction run before invoking an LLM. Ambiguous runs require an
explicit run ID. The same validated snapshot feeds both specialist services.
The supplied repository's existing provenance policy is preserved.

| Explicit request type | SDK delegation tools | Existing validated service |
| --- | --- | --- |
| `risk_explanation` | `run_risk_explanation` | `explain_risk` |
| `nutrition` | `run_nutrition_education` | `recommend_nutrition` |
| `combined` | Both, sequentially | Both services independently |

These function tools have **no model-controlled arguments**. Application state
supplies the visit, run, selected outcome/diagnosis, repository, approval policy,
and specialist models. Tools return only component/status receipts to the
coordinator. The coordinator sees workflow/component names, not clinical records
or specialist narratives. It has no raw CSV, execution, search, or prediction
tools, and no SDK handoffs or sessions.

Each delegation runs the existing specialist's actual SDK `Runner`, retrieval
tool, structured output, SDK output guardrail, and independent application
validator. The orchestrator then independently checks that returned record using
the existing pure validators. Duplicate delegations are cached and count toward
the limit; they cannot overwrite a result or rerun a specialist. Partial failures
do not prevent an authorized remaining specialist from running within the budget.

The coordinator's only structured output is `OrchestratorReceipt`:
`delegated_components` in requested order and `status="delegation_finished"`.
It cannot author prediction fields, recommendations, or provider prose.
The SDK output guardrail and an independent application check require that every
requested delegation actually reached a terminal state. A receipt alone cannot
claim a specialist executed or succeeded.

## Input, output, and short-term state

`schemas/orchestration.py` defines immutable Pydantic contracts with extra fields
forbidden:

- `OrchestratorRequest`: `visit_id`, optional `prediction_run_id`, `request_type`,
  `selected_outcome`, and required `is_synthetic=True`. `selected_outcome` is also
  the explicitly selected nutrition diagnosis; no diagnosis is ranked or inferred.
- `OrchestratorResponse`: visit/run/outcome/workflow, unchanged
  `authoritative_prediction`, validated `risk_explanation` and `nutrition`,
  `agent_statuses`, `abstention_reasons`, `validation_warnings`, `shap_evidence`,
  `nutrition_evidence`, `execution`, and overall `status`.
- `ComponentExecution`: agent, status, validation result, abstention reason, and
  fixed failure codes. Unrequested agents are `not_requested`; unfinished
  delegations become `not_run`, never successful.
- `WorkflowExecution` and `EvaluationEvent`: opaque workflow ID, aggregate
  counts, latency, observed token usage, validation flags, fixed failure codes,
  and sanitized events.

Private `WorkflowState` contains the pinned request/source, dependencies,
component states, validated results, shared budget, and evaluation events.
It is created per call, never persisted or passed as model input. Concurrent
requests have separate states and budgets. The final response is the terminal
workflow snapshot. No conversation history, hidden reasoning, or patient-specific
memory is stored.

Final responses are assembled deterministically and repeat specialist validation
at release time, including nutrition approval expiry. Successful results preserve
their validated clinical payloads. Rejected child payloads and stale nutrition
routes are withheld, never repaired or paraphrased. Safe retrieval abstentions
retain their abstention output and the existing allowlisted retrieval failure codes.

| Overall status | Meaning |
| --- | --- |
| `completed` | Every requested component completed and coordinator checks passed |
| `partially_completed` | At least one valid completed component; another component or coordinator step was unavailable, abstained, or failed |
| `abstained` | Every requested component safely abstained, with coordinator checks passed |
| `failed` | No completed component and a component, input context, or coordinator failure occurred |

Malformed requests raise Pydantic `ValidationError` before inference. Structurally
valid requests with missing, invalid, or ambiguous source context return a failed
workflow with `source_context_unavailable` and no model calls. Missing explicit
model objects similarly fail before inference. A strict-provenance repository
may refuse preflight; a flag-mode repository preserves the existing specialist
abstention policy for incomplete provenance.

## Deterministic guardrails

1. Workflow type determines the exact tool allowlist. The shared model wrapper
   rejects unauthorized tools, nonempty delegation arguments, and parallel tool
   calls before execution. SDK unknown-tool handling also raises an error.
2. Both specialists receive the pinned visit/run/outcome. Returned records are
   reparsed through Pydantic and checked against that same source.
3. `assert_prediction_unchanged` checks every prediction field, including
   probability, category, model versions, timestamps, masking, and supplied SHAP.
   The final prediction is attached from application-owned evidence only.
4. Existing `validate_explanation` checks narrative templates, feature values,
   SHAP contributions, evidence references, warnings, and required abstentions.
5. Existing `validate_nutrition_output` recomputes routing/approval and validates
   exact permitted recommendations, citations, source versions, applicability,
   contraindications/review conditions, and abstention. Returned routes must also
   equal the recomputed route. Approval is rechecked immediately before release.
6. Status, clinical payload, message, warnings, and execution metadata must be
   consistent. A failure response or contradictory failure codes cannot become
   a successful explanation. Invalid payloads are withheld while safe independent
   results remain available.
7. SDK guardrails are additional checks; removing them cannot bypass the
   independent application checks. No existing specialist guardrail was weakened.

## Configuration and operational limits

All settings are environment-configurable through the existing `Settings` class.
The agent factory supports the existing `OPENAI_MODEL`; automated execution
injects SDK model objects. No module import or offline execution needs credentials.

| Environment setting | Default | Scope |
| --- | --- | --- |
| `ORCHESTRATOR_MAX_TURNS` | 4 | Coordinator SDK model turns |
| `ORCHESTRATOR_MAX_TOOL_CALLS` | 2 | Delegation attempts, including repeats |
| `ORCHESTRATOR_MAX_TOTAL_TOOL_CALLS` | 6 | All emitted function calls across coordinator and specialists |
| `ORCHESTRATOR_MAX_OUTPUT_TOKENS` | 512 | Coordinator model output cap per call |
| `ORCHESTRATOR_MAX_TOTAL_TOKENS` | 24000 | Shared observed input plus output token budget |
| `ORCHESTRATOR_TIMEOUT_SECONDS` | 120 | Entire async coordinator/specialist execution |
| `ORCHESTRATOR_SPECIALIST_TIMEOUT_SECONDS` | 60 | Each delegation's async specialist execution |

Existing specialist turn/output/timeout limits still apply. SDK model retries are
disabled. A shared `BudgetedModel` wraps all three models, caps each call's output
by the remaining token budget, and rejects over-budget responses before their
tools or outputs can be used. Observed token limits are **not a guaranteed billing
ceiling**: input usage is reported after a model call, so that call can exceed the
remaining total. Timeouts cover async execution, not synchronous repository
preflight or final validation. A future remote repository needs its own I/O limits.

Telemetry is returned in `execution.events`; nothing is persisted or sent to an
evaluation backend. Events contain agent/tool labels, phase, outcome, counts,
latency, usage, and fixed validation/failure codes. They exclude visit/pregnancy
IDs, clinical records, prompts, exception text, and model-authored tool names.
SDK tracing is disabled and model `store=False`. SDK 0.25.0 also disables logging
model/tool content by default; do not enable its sensitive debug logging for
clinical deployments. For dashboard aggregation, use top-level counters:
model-phase events count emitted calls and delegation-phase events count actual
delegations, so summing both phases would double-count delegation calls.

## Offline verification and examples

From this repository:

```bash
env -u OPENAI_API_KEY .venv/bin/python -m pytest -q
.venv/bin/python scripts/demo_orchestrator_offline.py
```

Default pytest tests remove the API key, disable tracing, and block socket access;
attempted network access fails even if an application catches the exception.
`ScriptedOrchestratorModel` replaces only model responses and emits real SDK
function calls and structured receipts. Existing `ScriptedRiskModel` and
`ScriptedNutritionModel` run through real child SDK runners and validators.
Mutated model outputs and returned service records test rejection at both layers.
Approved-nutrition success tests use temporary, explicitly `test_only` approvals;
the shipped knowledge base is never approved by tests.

In VS Code, select this repository's `.venv/bin/python`, open the Testing panel,
refresh discovery, then Run All Tests. Existing `.vscode/settings.json` already
uses pytest with `tests` as the discovery directory. The separate existing
`live_tests` directory remains outside default discovery and was not executed.
No orchestrator live entry point or live evaluation was added.

Verification: **272 tests passed**, including 66 new orchestration cases. Coverage
includes routing, nested specialist invocation, unauthorized calls, model/schema
violations, immutable predictions, exact SHAP/citation grounding, unapproved and
expired evidence, source/run ambiguity, masks, provenance, retrieval failures,
service/model exceptions, partial success, timeouts, all execution limits,
independent validation without SDK guardrails, and concurrent state isolation.
All 17 dataset manifest hashes and four source-document hashes match; all four
nutrition approvals remain unapproved.

These complete JSON examples were produced using existing synthetic visit
`PG00001_V05`, selected outcome `gdm`, run `RUN_PG00001_V05`, and the shipped KB:

| Workflow and full response | Risk | Nutrition | Overall |
| --- | --- | --- | --- |
| [Risk explanation](examples/milestone_4/orchestrator_risk_explanation.json) | Explained | Not requested | `completed` |
| [Nutrition](examples/milestone_4/orchestrator_nutrition.json) | Not requested | `unapproved_reference` abstention | `abstained` |
| [Combined](examples/milestone_4/orchestrator_combined.json) | Explained | `unapproved_reference` abstention | `partially_completed` |

All three preserve source probability `0.1186577218`, category `Low`, and model
version `MOCK_NO_TRAINED_NN_v1`. The risk explanation retains all five selected
source evidence references. Nutrition releases no recommendations or citations
from the unapproved reference; source ID/version remain visible for provenance.
Mock usage is 4 model calls for each single-specialist workflow and 7 for combined;
those counts are demonstration usage, not measurements of a live model.

To recreate full responses, run:

```bash
.venv/bin/python scripts/demo_orchestrator_offline.py --output-dir docs/examples/milestone_4
```

This exports responses from existing data, not new synthetic patient data.
Workflow UUIDs and timing vary on each execution.

## Files created or modified

Modified:

- `src/maternal_risk_ai/agents/orchestrator.py` — replaces placeholder with SDK agent.
- `src/maternal_risk_ai/config/settings.py` — bounded execution settings.
- `.env.example` — documented environment defaults.
- `README.md` — current milestone status and offline demo link.

Created:

- `src/maternal_risk_ai/schemas/orchestration.py`
- `src/maternal_risk_ai/services/orchestration_state.py`
- `src/maternal_risk_ai/services/orchestration_budget.py`
- `src/maternal_risk_ai/services/orchestrator_service.py`
- `src/maternal_risk_ai/tools/orchestration_tools.py`
- `src/maternal_risk_ai/guardrails/orchestration_validation.py`
- `tests/fake_orchestrator_model.py`
- `tests/test_orchestrator.py`
- `scripts/demo_orchestrator_offline.py`
- `docs/milestone_4.md`
- `docs/examples/milestone_4/orchestrator_risk_explanation.json`
- `docs/examples/milestone_4/orchestrator_nutrition.json`
- `docs/examples/milestone_4/orchestrator_combined.json`

## Remaining limitations

The application remains a synthetic research prototype with mock predictions
and mock additive contributions, not a clinically validated model or true trained
model SHAP output. Nutrition sources still require clinical review, citation
verification, applicability review, and version-bound approval. Exact source
templates remain intentional; this milestone does not authorize new clinical
paraphrases. Highest-risk routing remains disabled pending a reviewed policy.

Live-model behavior, operational costs, rate limits, deployment, authentication,
provider UI, evaluation persistence/dashboard, longitudinal conversation memory,
and a separate Clinical Safety/Review Agent remain future work. Mocked inference
verifies orchestration and deterministic safety paths, not live model quality.
