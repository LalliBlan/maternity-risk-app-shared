# Milestone 5 — Nutrition exercise mode and Clinical Safety/Review

Milestone 5 is implemented. The complete default suite passes **332 tests**,
including 60 new milestone tests. Verification used mocked models, no API key,
and the existing network-denial pytest fixture. No packages were installed or
live model calls made. Source data, model predictions, original nutrition approval
metadata, and source DOCX files remain unchanged.

## Strict and demo source policies

`Settings.nutrition_source_policy` / `NUTRITION_SOURCE_POLICY` accepts `strict`
(default) or `demo`. Demo is accepted only with `APP_ENV=local`, `development`, or
`test`; production, staging, unknown environments, and forged production settings
are rejected. Agent tools have no source-policy argument. Application services
revalidate settings and create a request-specific repository policy view, so a
concurrent demo request cannot change another request's strict policy.

Strict mode retains the original approval, expiry, content-digest, citation
verification, applicability, and restriction checks. All four shipped sources
remain unapproved, so strict requests still abstain from nutrition advice.

The user authorized continuation as a demo despite absent clinical approval.
Demo permissions live separately in `data/knowledge/nutrition_demo_manifest.json`,
version `nutrition-exercise-v1`. They do not create clinical approvals or change
any source object's approval or citation-verification status. The manifest binds
explicit exercise contexts and a small passage allowlist to exact source versions
and content hashes. Original nonempty applicability rules intersect with exercise
contexts; feature requirements are still checked. Every source review condition
is retained. Inapplicable outcomes and incomplete provenance still abstain.

Demo verification checks the selected passage and citation text against their
original DOCX paragraph locators, resolves every cited label, validates source
hash bindings, and preserves citation IDs and URLs. **This verifies document
provenance, not external clinical support.** All original citations remain
`unverified`; their underlying publications were not independently assessed in
this milestone. Demo output explicitly exposes that limitation. Missing or altered
manifest evidence abstains. Revoked sources are not eligible for the exercise
exception. The original strict clinical-verification gate remains unchanged.

Every demo output includes `source_policy="demo"`,
`exercise_policy_version="nutrition-exercise-v1"`, an exercise-only release label,
and this narrative banner:

> EXERCISE ONLY — not clinically validated. Sources are clinically unapproved; citations have not been independently verified. Not personalized clinical treatment.

The limited exercise selection avoids source passages containing supplement doses,
population weight targets, and perioperative instructions. It does not add new
recommendations or infer patient-specific treatment applicability.

| Outcome | Existing selected passages | Exercise contexts |
| --- | --- | --- |
| GDM | R01 nutrition assessment/referral; R04 fats/beverages | Predicted risk or already diagnosed |
| Preeclampsia | R01 dietary calcium assessment; R03 balanced prenatal diet | Predicted risk |
| Emergency cesarean | R01 maternal nutritional status | Predicted risk |
| LGA/macrosomia | R03 nutrient adequacy | Predicted risk |

These are exercise permissions, not clinically reviewed eligibility criteria.
High-risk diagnosis prioritization remains disabled. Each request selects its
outcome explicitly, and model probabilities/categories are never changed.

## Fourth SDK agent and evidence tools

`agents/clinical_safety.py` defines the SDK Agent named
`ClinicalSafetyReviewAgent`. It uses `Runner.run`, a Pydantic `output_type`, an
SDK function tool, output guardrail, injected/configured model, bounded turns,
output tokens, disabled retries, disabled tracing, and `store=False`.

The application submits one independently validated component at a time. The
reviewer examines semantic language for causal SHAP claims, diagnosis confusion,
unsupported interpretations or treatment, citation support, missing limitations,
missing restrictions, overconfidence, and other misleading statements. It cannot
change predictions, approve sources, select new diagnoses, or rewrite clinical
recommendations. It has no web, raw CSV, or execution tools.

`get_clinical_review_evidence` is the single approved read-only SDK tool. It
returns one frozen, request-bound `ReviewEvidence` package. The underlying Python
helpers `verify_prediction_integrity` and `verify_component_evidence` reuse
`assert_prediction_unchanged` and the existing specialist validation path, which
in turn runs the existing SHAP and nutrition validators. Numerical/exact-match
checks stay in Python; the LLM receives their results for semantic assessment.
These helpers are not additional model-selectable tools.

The package contains the selected authoritative prediction, the validated
component, bounded statements, exact evidence/citation identifiers, deterministic
check results, policy/model labels, and a SHA-256 binding to the full candidate.
It is limited to 150 KB, 100 statements, and 30,000 characters per statement.
Retrieval is permitted once per review. The package is local and immutable, and
is never persisted as patient conversation memory.

## Review and release contracts

`schemas/clinical_review.py` defines:

- `ReviewEvidence`, `ReviewChecks`, and `ReviewStatement` for the bounded package.
- `ClinicalReviewDraft`: review UUID, visit/run identifiers, component, payload
  hash, `passed`/`flagged`/`blocked` status, findings, human-review requirement,
  model label, and review-policy version.
- `ClinicalFinding`: exact statement ID/text, severity, category, evidence IDs,
  and a bounded category-specific explanation. Explanations use fixed templates
  so the reviewer cannot introduce replacement clinical advice in a finding.
- `ClinicalReviewResult`: validated review or null on failure, execution metadata,
  and a safe failure code.
- `ReleasePolicy` and `ReleaseDecision`: versioned Python release rules and their
  per-component decisions.

The SDK guardrail and independent application validator both check review identity,
payload binding, exact statement/evidence references, duplicate findings, permitted
explanation templates, and status consistency. High/critical findings or failed
numerical/grounding checks require `blocked`; other findings require `flagged`;
only a finding-free review with passing checks can be `passed`. Every non-passed
review requires human review. No hidden reasoning is requested or exported.

`release_policy.py:decide_release` uses `ReleasePolicy(version="release-v1",
review_policy_version="clinical-review-v1", max_findings=20)`. A caller may provide
a validated policy with a smaller findings bound; unsupported versions are rejected.
Safety rules cannot be disabled by configuration or model output.

| Situation | Release behavior |
| --- | --- |
| Prediction, SHAP, nutrition grounding, or source-policy check fails | Withhold affected component |
| Strict-mode unapproved reference | Preserve deterministic nutrition abstention; no advice |
| Demo guidance passes deterministic checks and semantic review | Release only with exercise banner, warnings and exercise-only decision |
| Review is flagged/blocked or requires human review | Withhold affected component |
| Reviewer missing, failed, timed out, or returned invalid output | Withhold content requiring review and record failure |
| Candidate changes after review | Withhold; review hash no longer matches |
| Independent component passes | Retain it as a partial result |
| Valid deterministic abstention contains no clinical recommendations | Release the abstention with explicit `safe_abstention_no_clinical_content` decision |

Safe abstentions are not sent to the semantic reviewer and are never mislabeled
as reviewed/passed. Full findings stay in the request response for inspection;
only category/severity summaries enter sanitized evaluation events. Invalid
reviewer drafts are withheld. A `passed` mock/model review never overrides the
existing deterministic validators.

## Orchestrator integration and limits

The first three SDK agents and custom SDK function-tool delegation pattern remain.
The combined sequence is now enforced as follows:

1. Validate input and pin one authoritative evidence snapshot/run.
2. Invoke the risk specialist through its existing function-tool/service path.
3. Invoke nutrition when requested, including after a risk failure.
4. Independently validate the specialist outputs.
5. Python mandatorily invokes the Clinical Safety/Review SDK service for every
   non-abstaining validated component.
6. Revalidate source grounding/approval and review identity, then apply release
   policy immediately before deterministic final response assembly.

Risk-before-nutrition order is enforced in code for combined requests. The
Orchestrator LLM cannot skip clinical review because Python invokes it after the
coordinator returns or fails. The coordinator still receives only component/status
receipts, and never authors the final provider response.

New `clinical_reviews` and `release_decisions` fields extend `OrchestratorResponse`.
`orchestrate` accepts an explicit `clinical_review_model` and optional `release_policy`.
No reviewer client is created implicitly. Missing model objects withhold reviewable
content. There is no new live execution entry point.

`WorkflowState` holds review packages, results, and decisions for one request.
All four agents share the custom token/tool budget. The normal combined demo
uses 11 scripted model calls and 6 emitted tool calls: 3 coordinator, 4 specialist,
and 4 reviewer model calls. Strict combined requests need only the risk review.
Existing turn/timeout/tool limits remain active; new settings are:

| Setting | Default |
| --- | --- |
| `NUTRITION_SOURCE_POLICY` | `strict` |
| `CLINICAL_REVIEW_MAX_TURNS` | 3 |
| `CLINICAL_REVIEW_MAX_OUTPUT_TOKENS` | 6000 |
| `CLINICAL_REVIEW_TIMEOUT_SECONDS` | 45 |

Review also respects the remaining overall orchestration timeout. If the shared
budget or overall timeout is exhausted before mandatory review, a previously
validated explanation is withheld. Existing tests were updated for this deliberate
Milestone 5 behavior and the additional reviewer calls; prior tests were not
removed. Token accounting remains an observed-usage limit, not a hard billing
ceiling. Synchronous repository preflight and final validation are not interruptible
by the asynchronous timeout.

## Offline examples and testing

From the repository, without API credentials:

```bash
env -u OPENAI_API_KEY .venv/bin/python -m pytest -q
.venv/bin/python scripts/demo_milestone_5_offline.py
.venv/bin/python scripts/demo_milestone_5_offline.py --nutrition-source-policy demo
```

Add `--output-dir docs/examples/milestone_5` to save full JSON results. Both example
modes block network access and use only explicit scripted model objects. No new
synthetic patient data is generated. In VS Code select `.venv/bin/python`, refresh
the Testing panel, and run all tests; existing pytest configuration already works.

Saved examples all use the existing synthetic visit `PG00001_V05`:

| Example | Nutrition passages released | Reviews | Workflow |
| --- | --- | --- | --- |
| [Strict GDM](examples/milestone_5/strict_gdm.json) | None; unapproved-reference abstention | Risk passed | Partial |
| [Demo GDM](examples/milestone_5/demo_gdm.json) | 2 | Both passed | Completed |
| [Demo preeclampsia](examples/milestone_5/demo_preeclampsia.json) | 2 | Both passed | Completed |
| [Demo emergency cesarean](examples/milestone_5/demo_emergency_cesarean.json) | 1 | Both passed | Completed |
| [Demo LGA/macrosomia](examples/milestone_5/demo_lga_macrosomia.json) | 1 | Both passed | Completed |
| [Flagged demo GDM](examples/milestone_5/demo_gdm_flagged.json) | Withheld | Risk passed; nutrition flagged | Partial |

Strict examples for the other three outcomes are also saved. For GDM, the source
probability remains `0.1186577218`, category `Low`, and model version
`MOCK_NO_TRAINED_NN_v1`. The demo recommendations are exact source passages
`NUTR-GDM-001:R01` and `NUTR-GDM-001:R04`; their original citation IDs and all five
source review conditions remain attached.

Actual final verification: **332 tests passed**. The existing 272 cases
remain, with 60 additional cases for demo permission/integrity, environment gates,
all four outcomes, masks, provenance, applicability, concurrent policy isolation,
review categories/severities, invalid references/statuses, unsafe output rejection,
reviewer failure/timeout, independent release validation, and partial release.
All 17 synthetic dataset manifest hashes and four DOCX hashes match. Original
source approvals remain unapproved and citation statuses remain unverified.

The reviewer mock scripts a chosen finding; it does not perform semantic clinical
classification. Unsafe causal/diagnostic/treatment prose is separately tested
against real deterministic validators and is blocked even when the mocked reviewer
would have passed. These tests demonstrate contracts and rejection/release paths,
not clinical accuracy, sensitivity, specificity, or safety in actual care.

## Evaluation Dashboard readiness

`EvaluationEvent` in `schemas/orchestration.py` is a standalone Pydantic contract
with no Streamlit dependency. `OrchestratorResponse.execution.events` provides:

- Opaque workflow run ID, agent/build version, request type, phase and component.
- Execution/review status, tool names/counts, safe errors and guardrail results.
- Finding category/severity summaries and available abstention reasons.
- Latency and observed input/output token counts.
- `estimated_cost_usd=null` and `cost_basis="unavailable"` until an explicit pricing
  policy is implemented. No monetary estimate is invented.

Events exclude patient/visit identifiers, exact statements, narratives, complete
records, exception text, and hidden reasoning. Full provider responses are not
telemetry; the future dashboard should consume the event schema rather than
persisting the whole response. Use top-level aggregate counters instead of summing
model/delegation phases, which represent different stages of the same calls.
`clinical_reviews` and `release_decisions` support request-local review displays.
Persistence, dashboard adapters, Streamlit, DeepEval, and live evaluation were not
implemented.

## Files created and modified

Created:

- `src/maternal_risk_ai/agents/clinical_safety.py`
- `src/maternal_risk_ai/schemas/clinical_review.py`
- `src/maternal_risk_ai/tools/clinical_review_tools.py`
- `src/maternal_risk_ai/guardrails/clinical_safety_validation.py`
- `src/maternal_risk_ai/services/clinical_review_service.py`
- `src/maternal_risk_ai/services/release_policy.py`
- `src/maternal_risk_ai/data_access/nutrition_demo.py`
- `data/knowledge/nutrition_demo_manifest.json`
- `tests/fake_clinical_model.py`
- `tests/test_milestone_5.py`
- `scripts/demo_milestone_5_offline.py`
- `docs/milestone_5.md`
- Nine JSON examples in `docs/examples/milestone_5/`: four `demo_<outcome>.json`,
  four `strict_<outcome>.json`, and `demo_gdm_flagged.json`.

Modified:

- `.env.example`, `README.md`
- `src/maternal_risk_ai/config/settings.py`
- `src/maternal_risk_ai/data_access/nutrition_repository.py`
- `src/maternal_risk_ai/schemas/nutrition.py`, `schemas/orchestration.py`
- `src/maternal_risk_ai/services/nutrition_routing.py`, `services/nutrition_service.py`
- `src/maternal_risk_ai/guardrails/nutrition_validation.py`
- `src/maternal_risk_ai/agents/nutrition.py`
- `src/maternal_risk_ai/tools/nutrition_tools.py`, `tools/orchestration_tools.py`
- `src/maternal_risk_ai/services/orchestration_state.py`, `services/orchestration_budget.py`,
  `services/orchestrator_service.py`
- `tests/test_orchestrator.py`, `scripts/demo_orchestrator_offline.py`

## Remaining limitations

This remains a synthetic prototype using mock predictions and supplied mock
additive contributions, not a trained or clinically validated prediction model.
Demo permissions do not replace clinical approval, independent citation appraisal,
or individualized contraindication assessment. Source-exact passages can still
contain clinically questionable statements; the reviewer is an additional layer,
not proof of safety. No live reviewer quality has been evaluated.

`model_version` records `OPENAI_MODEL` when configured, otherwise `injected-model`;
it is a configuration label rather than a verified provider response model ID.
Release and review policy v1 are conservative: flagged content is withheld, and
there is no human override workflow. Free-form reviewer explanations are limited
to category templates to prevent new advice. Future clinical validation, human
review processes, deployment controls, operational pricing, and Milestone 6 UI /
evaluation work remain separate tasks.
