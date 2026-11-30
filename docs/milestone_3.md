# Milestone 3 Nutrition Recommendations Agent

The second specialist uses the existing OpenAI Agents SDK 0.25.0 and offline model
substitutes. No new packages, live model calls, Orchestrator Agent, provider UI, or
Clinical Safety/Review Agent were introduced. The risk model remains authoritative.

**The shipped knowledge base has no clinically approved sources. Its normal response
is an explicit abstention with zero recommendations.** This is required behavior,
not an implementation error. The [source review](nutrition_source_review.md) describes
the four draft references, their evidence citations, restrictions, and missing approvals.

## Files

Created:

- `src/maternal_risk_ai/agents/nutrition.py`
- `src/maternal_risk_ai/tools/nutrition_tools.py`
- `src/maternal_risk_ai/schemas/nutrition.py`
- `src/maternal_risk_ai/guardrails/nutrition_validation.py`
- `src/maternal_risk_ai/data_access/nutrition_repository.py`
- `src/maternal_risk_ai/services/nutrition_routing.py`
- `src/maternal_risk_ai/services/nutrition_service.py`
- `scripts/import_nutrition_sources.py`
- `data/knowledge/nutrition.json`
- `tests/nutrition_fixtures.py`
- `tests/fake_nutrition_model.py`
- `tests/unit/test_nutrition_repository.py`
- `tests/integration/test_nutrition_agent.py`
- `docs/nutrition_source_review.md`
- `docs/milestone_3.md`
- `docs/example_nutrition_response.json`

Modified: `src/maternal_risk_ai/config/settings.py`, `.env.example`, `.gitignore`, and
`README.md`. Existing clinical CSVs, DOCX sources, and Milestone 1/2 implementations
are unchanged.

## Knowledge base and approval boundary

`NutritionKnowledgeBase` contains a schema version, import version/date, and immutable
`NutritionSource` records. Each source retains its original ID, diagnosis, version,
DOCX path/hash, review status, scope, and review notes. Child records contain:

- `NutritionRecommendation`: exact text, evidence characterization, paragraph locator,
  citation IDs, education-only flag, and explicit applicable clinical contexts.
- `Citation`: original label and bibliography/URL/locator, with verification status.
- `ReviewCondition`: all source safety limitations and provider-review conditions.
- `FeatureRequirement`: optional reviewer-authored Boolean applicability requirement
  tied to a documented restriction. Only recognized non-metadata Boolean snapshot
  features are accepted; unknown values never count as a satisfied requirement.
- `NutritionApproval`: status and scope, named obstetric/dietitian/patient-safety/
  governance reviewers, approval/review-due timestamps, content hash, reviewed
  applicability flag, and permitted recommendation IDs.

The default repository approval scope is `clinical`. An approval must be current,
cover the exact content/citations/restrictions/applicability version, explicitly permit
the recommendation, and have verified supporting citation records. Missing, future,
expired, revoked, mismatched, or incomplete approval blocks guidance. Source DOCX
checksums and reference integrity are checked when loading the repository. Multiple
source versions require explicit selection rather than silently choosing the latest.

The test suite constructs **temporary test-only approvals** for existing source text
to exercise positive paths. Those records are labeled `scope="test_only"`, require an
explicit test-mode repository, and cannot pass the default clinical-scope gate. Their
reviewer names and citation verification are simulations, not actual sign-offs. They
are never written to the shipped knowledge base. The model cannot select approval
scope or change permissions.

Approval metadata and hashes are consistency controls, not digital signatures or
identity verification. A future deployment needs controlled KB write access, an
authenticated clinical approval process, versioned releases and revocation handling.
The repository is an in-memory immutable export; create a new instance to load a new
release or revocation. Approval dates are rechecked during retrieval, SDK validation,
and final application validation. The final response uses the revalidated route so
an expired source cannot leak through an older cached route.

## Explicit routing

`NutritionRoutingPolicy` accepts only an explicitly selected diagnosis in normal use.
It can restrict enabled diagnoses and pin source versions. `highest_risk_eligible`
is a reserved mode that returns `routing_policy_not_enabled`; it never sorts model
probabilities or implements a clinical priority rule.

The current prediction contract supplies context:

| Model status | Nutrition clinical context | Behavior |
| --- | --- | --- |
| scored | predicted_risk | Not a diagnosis; require an approved recommendation explicitly applicable to predicted-risk education |
| already_diagnosed | already_diagnosed | Masked scores remain null; approved diagnosed-condition education can be returned only when explicitly permitted |
| not_applicable | not_applicable | Abstain; never silently reroute GDM to another diabetes diagnosis or outcome |

Prediction records are not recalculated or reclassified. The service attaches the
selected immutable prediction directly from the existing repository, including its
original status, masking reason, probability/category and version/timestamp metadata.
Incomplete snapshot provenance blocks nutrition guidance. Conditional recommendations
whose reviewed feature requirements are unmet or unknown are withheld and flagged.
All source restrictions accompany any approved guidance. General education still
requires provider assessment of individual applicability; this is not a complete
contraindication engine and does not infer unrecorded clinical conditions.

## SDK architecture and output

```text
Application-selected diagnosis + visit/run
 → SDK Agent / Runner
 → get_nutrition_reference read-only function tool
 → CsvRepository + NutritionRepository + deterministic routing policy
 → Pydantic NutritionDraft
 → deterministic SDK output guardrail
 → independent application validation and source prediction attachment
```

`retrieve_nutrition_reference` and `route_nutrition` are independently testable Python
functions. The tool accepts only visit, diagnosis, and prediction-run identifiers.
Arguments are pinned to the application request. No paths, SQL, web search, other
diagnoses, or approval switches are exposed to the LLM. Only approved applicable
clinical text is returned; unapproved sources yield administrative metadata and an
abstention, without their recommendation, citation, or contraindication passages.

The LLM's `NutritionDraft` contains:

```text
visit_id, selected_diagnosis, clinical_context
prediction_id, prediction_run_id
document_id, source_version, approval_scope
status: education | abstained
abstention_reason
narrative
recommendations[]:
  recommendation_id, text, document_id, source_version, source_locator
  citation_ids[], evidence_characterization, education_only=true
citations[]: citation_id, original_label, bibliographic_text, URL, locator, verification
missing_evidence_warnings[]
conditions_requiring_provider_review[]: restriction_id, text, locator
guidance_type: general_education_not_personalized_treatment
is_synthetic: true
```

There are no model-authored probability/risk-category fields. `NutritionResponse`
adds the validated route, authoritative source prediction, execution metadata, and
a safe service status. Rejected LLM output and stale routes are not released.

The validator independently reroutes and rechecks approval, then requires source-exact
recommendations, citation records, diagnosis/status, version, evidence references,
warnings, restrictions and narrative. This conservative policy rejects both changed
recommendation values and arbitrary additional advice. The narrative consists of a
fixed education/clinical-context introduction plus exact approved source passages,
or a fixed abstention message. This validates grounding without pretending that an
LLM or keyword filter can establish clinical safety. It also limits prose flexibility.

The SDK output guardrail and final service validation use the same pure validator
independently. Tests remove the SDK guardrail and confirm the service still blocks
invalid output. Schema-invalid output, tool errors and execution errors fail safely.

## Execution and testing

Model configuration uses existing `OPENAI_MODEL`/`OPENAI_API_KEY` settings. Agent
construction does not create a client or make an API call. The service requires an
explicit SDK `Model` object; tests supply `ScriptedNutritionModel`. No nutrition live
entry point or live test was added or executed.

New optional settings are `NUTRITION_AGENT_MAX_TURNS` (3),
`NUTRITION_AGENT_MAX_OUTPUT_TOKENS` (6000), and
`NUTRITION_AGENT_TIMEOUT_SECONDS` (60). The tool permits two calls, caching only the
clinical snapshot and rechecking approval. Retries, tracing, sensitive traces, response
storage, handoffs and persistent conversation sessions are disabled. Metadata records
call counts, available token usage, latency, validation status and sanitized failure
codes. No patient values or exception text are logged by the application.

Run the existing offline suite from the repository root:

```bash
env -u OPENAI_API_KEY .venv/bin/python -m pytest -q
```

VS Code's existing Testing-panel configuration discovers the new tests under `tests/`.
The existing autouse fixture removes credentials, blocks socket/DNS access and fails
on attempted network access even if application code catches it. Only the model
response boundary is substituted: the SDK executes actual tools, CSV validation,
reference retrieval, structured parsing, SDK guardrails and final service validation.

Final verification: **206 passed, 0 failed, 0 skipped in 4.55 seconds**, with
`OPENAI_API_KEY` removed and network access blocked. All 17 files in the original
synthetic-data manifest match their checksums, all four DOCX hashes match, and all
four shipped nutrition sources remain unapproved. No live API calls were made.

Tests cover all four test-approved diagnoses, real draft-source abstention, citation
and diagnosis corruption, unsupported advice, missing/unverified/expired references,
review conditions, applicability failures, masking, scope violations, actual data
validation failures, turn limits, imports without credentials and guarded source
version selection. No production approval is manufactured to make a test pass.

## Example and clinical requirements

The [example response](example_nutrition_response.json) was generated through the
SDK using the mocked model, existing synthetic visit `PG00001_V05`, and the actual
unapproved KB. It contains:

```json
{
  "selected_diagnosis": "gdm",
  "clinical_context": "predicted_risk",
  "document_id": "NUTR-GDM-001",
  "source_version": "v0.1",
  "status": "abstained",
  "abstention_reason": "unapproved_reference",
  "recommendations": []
}
```

Before guidance can be enabled clinically, qualified reviewers must verify primary
citations and dates, review each recommendation and all restrictions, distinguish
predicted-risk from diagnosed/postpartum/perioperative applicability, specify any
required patient information and local pathways, and approve a controlled version
with named reviewers and an explicit renewal date. Changing the JSON status alone
does not constitute clinical approval. Existing synthetic prediction limitations
and provenance gaps remain; this milestone does not establish clinical efficacy.
