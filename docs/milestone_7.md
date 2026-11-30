# Milestone 7 — Provider dashboard

The local Streamlit application displays the existing synthetic predictions and
release-filtered outputs from the OpenAI Agents SDK workflow. It is a research
prototype, not a clinically validated medical application. No predictive models,
source approvals, or clinical guardrails were changed. No live API calls were made.

## Start in VS Code

1. Open the `maternal-risk-ai-2` project folder in VS Code.
2. Open **Run and Debug** and select **Maternity: Provider Dashboard**.
3. Press the green start button or F5. This uses the project's `.venv` interpreter.
4. Open **http://127.0.0.1:8501** in your browser. The terminal also prints this URL.
5. Use VS Code's Stop button to stop the local server.

The launch binds only to localhost and disables Streamlit usage telemetry. It
does not open a public service. If port 8501 is occupied, stop the previous server
before starting another one. No dependency installation was needed in the current
environment (Streamlit 1.64.0 and Plotly 6.9.0 are installed).

Equivalent optional terminal command:

```bash
.venv/bin/python -m streamlit run apps/provider_app/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

## Demonstrate the offline workflow

1. Select pregnancy **PG00001** and prenatal visit **PG00001_V05** (28 weeks).
2. Keep prediction run **RUN_PG00001_V05** and complication **Gestational Diabetes Mellitus**.
3. Select **Combined risk and nutrition**, **Offline Demo**, and nutrition source policy **demo**.
4. Click **Generate AI Analysis**.
5. Open the four agent tabs. Both review results should be `passed`, with zero
   findings in this scripted example. Nutrition is labeled exercise-only.

This executes new mocked SDK responses, not recorded output. The existing real
Runner, function tools, structured output schemas, deterministic validators, and
release policy all run. Only the model boundary is replaced. Scripted review is
not evidence of a real model's clinical detection accuracy. The model label is
`offline-scripted-v1`, and offline execution removes credentials from the settings
passed to the workflow.

The existing authoritative records for this visit are:

| Outcome | Probability (0–1, exact source value) | Category | Status |
| --- | --- | --- | --- |
| GDM | 0.1186577218 | Low | scored |
| Preeclampsia | 0.0607008107 | Low | scored |
| Emergency Cesarean Delivery | 0.1142896462 | Low | scored |
| LGA/Macrosomia | 0.0895662956 | Low | scored |

The saved [offline demonstration](examples/milestone_7_provider_demo.json) includes
all four source predictions, the actual risk narrative, two retrieved GDM exercise
recommendations (`NUTR-GDM-001:R01` and `NUTR-GDM-001:R04`), citations, and these
structured review/release results:

```json
{
  "final_status": "completed",
  "reviews": [
    {"component": "risk", "status": "passed", "findings": 0},
    {"component": "nutrition", "status": "passed", "findings": 0}
  ],
  "release": [
    {"component": "risk", "released": true, "exercise_only": false},
    {"component": "nutrition", "released": true, "exercise_only": true}
  ]
}
```

`exercise_only: false` on the risk release does not imply clinical validity; all
risk predictions remain synthetic and not validated for patient care.

Select **strict** and rerun to see nutrition abstain on unapproved references while
the independently reviewed risk explanation remains available as a partial result.
Change pregnancy, visit, prediction run, outcome, workflow, mode, or nutrition policy
to clear previous outputs and paid consent. Source-file and nonsecret settings
changes also invalidate retained results. Ordinary reruns retain the same result
and never execute a new model call.

### Nutrition demo selection clarification

**Offline Demo** selects mocked model execution; it does not enable nutrition
exercise references. The reported `source_policy: strict`, exercise version `None`,
and `unapproved_reference` are the expected result when the separate nutrition
source selector remains strict. Inspection confirmed that the existing settings
adapter, Orchestrator, Nutrition Agent, repository, clinical review evidence, and
release policy already preserve an explicitly selected demo policy. No backend
policy-propagation defect was reproduced.

The sidebar now places **Nutrition source policy** at the top,
explains this distinction, and labels both choices. New sessions default to strict
even if `.env` enables demo for other entry points. In local/development/test, select
**Demo — Exercise Only**, then generate a new analysis. The
effective policy is displayed before execution; the returned policy and exercise
version appear in the Nutrition tab. Released demo content carries the label:
**Exercise-only nutrition education. Sources have not been clinically approved.**

For `PG00001_V05` / `gdm`, the tested complete mocked workflow returns effective
policy `demo`, exercise version `nutrition-exercise-v1`, two grounded recommendations,
their original citations, a passing scripted nutrition review, and an exercise-only
release. Source approvals remain `unapproved`; citation verification remains
`unverified`. Applicable context, citation-link, grounding, review, and release checks
still run. Demo selection does not guarantee release for other cases or failures.

Changing the policy clears old responses; switching back to strict returns the
original safe abstention. Demo is unavailable in production, and an attempted demo
request is independently rejected by settings validation. If an existing session's
environment changes to production, the UI discards its demo selection and results.

This clarification changed only `apps/provider_app/app.py`,
`apps/provider_app/components.py`, `tests/test_provider_dashboard.py`, and this guide.
The [four-outcome demonstration](examples/nutrition_demo_all_outcomes.json) was also
added as an output artifact from newly executed mocked workflows, not as source data.
Neither source metadata nor `.env` was changed. Additional regression tests exercise
strict → demo → strict through the actual SDK workflow, reviewer evidence, release
decisions, source immutability, explicit defaults, and production restrictions.

All four outcomes were tested through the Streamlit selector and complete combined
workflow for `PG00001_V05`. GDM and preeclampsia each return two permitted recommendations;
emergency cesarean and LGA/macrosomia each return one. All use source version `v0.1`,
exercise version `nutrition-exercise-v1`, preserve original citation records and review
conditions, and receive passing scripted reviews with exercise-only nutrition release.
These are selected passages allowed by the existing exercise manifest, not unrestricted
access to every recommendation in the documents. Other cases may still abstain or
be withheld when applicability, evidence, or review checks fail.

## Browsing, charts, and display boundaries

- The repository exposes 200 pregnancy IDs and pregnancy-scoped visit/run metadata.
  Only prediction-bearing visits can be selected for analysis. Earlier visits with
  no predictions appear as gaps in the longitudinal data and timeline table.
- Prediction cards use immutable repository records, retaining exact decimal
  probabilities, category, status, version, timestamp, and masking reason. Masked
  outcomes display `Not scored` plus the original status; no probability is invented.
- Plotly shows all four outcomes. Click a legend entry to hide/show it. The dotted
  vertical marker identifies the selected visit. Null/masked scores have
  `connectgaps=False`; no interpolation or risk thresholds are introduced.
- For each other visit, the timeline uses the latest prediction timestamp and the
  lexically greatest run ID for ties. The selected visit always uses its explicitly
  selected run, even if older. Hover details and the timeline table expose run IDs.
  This is a browsing rule, not a clinical model-version selection policy.
- SHAP bars and tables retain raw values, signed contributions, direction, missingness,
  mock-imputation flags, and the supplied log-odds scale. Float conversion is confined
  to plotting; source objects remain unchanged. Baseline and residual are displayed.
- Raw SHAP evidence is separate from the generated risk narrative. For non-scored
  outcomes, there is no SHAP chart or scored-risk narrative; the service can return
  a safe abstention. Existing nutrition rules distinguish diagnosed conditions from
  future predicted risk and inapplicable outcomes.
- Response tabs display only service-released content, with an additional check of
  each component's release decision. Withheld responses have status/reason only.
  Clinical review shows status, category, severity, evidence IDs, validation status,
  and release decisions without repeating potentially unsafe exact statements.
- Future outcome/training-label tables are not loaded by browsing or supplied to
  agents. Longitudinal chart data is never added to the selected agent request.

## Live OpenAI execution

The dashboard starts in **Offline Demo**, even when the local `.env` enables live
execution. The UI never displays API credentials, modifies `.env`, raises budgets,
changes model selection, or broadens the synthetic visit allowlist.

1. Configure the existing `.env` settings described in [Milestone 6](milestone_6.md):
   API credentials, `LIVE_API_ENABLED=true`, model, matching dated pricing, and limits.
2. Select an allowed synthetic visit. The default allowlist is **PG00001_V05**.
   All 200 pregnancies remain available for offline browsing/execution; live access
   requires an explicit configuration change to the allowlist for other visits.
3. Select **Live OpenAI**. Local preflight checks settings, source hashes, and the
   allowlist without constructing an API client. Failed preflight disables execution.
4. Inspect the configured model, initial coordinator request reservation, per-run
   estimated cost cap, pricing, turns, tokens, tools, model calls, and timeouts.
5. Check **I authorize this single paid OpenAI run within the displayed estimated
   limits**, then click **Generate AI Analysis**. Consent is consumed server-side
   and reset after every submission. A subsequent paid run requires fresh consent.

All three workflow choices go through the existing SDK Orchestrator and mandatory
Python-controlled clinical review. Risk-only invokes the risk specialist and review;
nutrition-only invokes nutrition and review when there is releasable content;
combined invokes both specialists and reviews them independently. Safe abstentions
contain no clinical advice and retain the existing review policy.

The adapter calls `live_agents.run_live(mode='orchestrator', request_type=...)`;
it never launches a subprocess or creates duplicate agents. The added optional
workflow argument preserves all previous CLI defaults and controls. Strict nutrition
may safely abstain; choosing demo explicitly enables the existing local-only exercise
policy without editing approval metadata.

The displayed initial reservation is for the first coordinator request, not the
entire run. Later requests reserve their own input/output estimates against the
remaining shared cap. No automatic retry is introduced. Actual charges are unknown
until usage is returned; cancellation/timeouts may still incur charges. A workflow
may stop or return partial results under its existing budgets or timeout limits.
The estimated budget is not a provider-enforced billing guarantee.

## Architecture and file inventory

| Files | Change and role |
| --- | --- |
| `apps/provider_app/app.py` | Replaced placeholder with thin Streamlit entry point, selectors, state invalidation, and explicit submission controls. |
| `apps/provider_app/charts.py` | Added pure Plotly chart builders and SHAP table projection. |
| `apps/provider_app/components.py` | Added prediction cards and release-aware response/review tabs. |
| `src/maternal_risk_ai/schemas/provider.py` | Added frozen visit/run browsing records and dashboard selection contract. |
| `src/maternal_risk_ai/data_access/csv_repository.py` | Added read-only pregnancy and visit/run listing methods, reusing existing parsed tables. |
| `src/maternal_risk_ai/services/provider_dashboard.py` | Added selected-case retrieval, deterministic timeline run selection, source/settings invalidation, offline/live adapters, and no-network preflight. |
| `src/maternal_risk_ai/live_agents.py` | Added optional explicit workflow selection to the existing orchestrator live path. |
| `src/maternal_risk_ai/demo_models/{__init__,risk,nutrition,orchestrator,clinical}.py` | Moved existing scripted model implementations into a reusable package. No clinical agent definitions duplicated. |
| `tests/fake_{risk,nutrition,orchestrator,clinical}_model.py` | Compatibility imports for existing tests and demo scripts. |
| `tests/test_provider_dashboard.py` | Added 41 repository/service/chart/AppTest cases, including mocked live execution controls and all-four-outcome nutrition policy round trips. |
| `.vscode/launch.json` | Added **Maternity: Provider Dashboard**, keeping all earlier launch configurations. |
| `README.md` | Added the provider app entry point and milestone link. |
| `docs/milestone_7.md` | This implementation, launch, safety, and verification guide. |
| `docs/examples/milestone_7_provider_demo.json` | Actual validated offline combined demo artifact; not replayed by the UI. |

No new runtime dependencies were needed. The four agent definitions, all prediction
CSV files, original nutrition references, source approval metadata, and guardrails
remain unchanged. No separate evaluation application or DeepEval was added.

## Verification and remaining limits

Run `.venv/bin/python -m pytest -q`, or use VS Code's Testing panel → Run All Tests.
Default pytest remains offline; its autouse fixture blocks socket access and fails
if any network attempt occurs, even if application code catches it. AppTest supplies
credential-free settings; mocked live tests use an inert placeholder and explicit
SDK model substitutes. No real API key is needed for automated tests.

Verification after the nutrition demo clarification: **409 passed** (368 existing + 41 dashboard tests), including prediction immutability,
pregnancy/visit scoping, repeated runs, null chart gaps, imputation, all workflows,
strict/demo behavior, failed/flagged review withholding, stale response invalidation,
no calls on initialization/reruns, and fresh per-run paid consent. The local Streamlit
server also started successfully. No connected browser was available for a visual
screenshot check; UI behavior was verified with Streamlit AppTest.

Live API behavior, authentication, model accessibility, clinical review accuracy, and
clinical suitability have not been validated by this milestone. Current source
approvals remain unapproved, citations remain independently unverified, and synthetic
SHAP values are simulated model associations. Session results are kept in memory;
refreshing or restarting a session can discard them. This local prototype does not
provide authentication, clinical audit storage, or a deployed multi-user service.
