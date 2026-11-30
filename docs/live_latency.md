# Controlled live latency improvements

The recorded November 23 failure reached the Risk retrieval tool successfully.
The first risk model response took 36.6 seconds; the second was cancelled 23.4
seconds later when the enclosing 60-second specialist deadline elapsed. The
coordinator's first model call took another 31 seconds. This was an execution
deadline failure, not a rejected SHAP explanation. No completed explanation was
available for clinical review.

## Configuration findings and changes

All four agents share `OPENAI_MODEL=gpt-5.5-pro`; no agent-specific model override
existed or was introduced. They remain four separate SDK Agents with structured
outputs and restricted tools. SDK version: `openai-agents==0.25.0`, OpenAI client
`3.57.0`. The installed SDK exposes `ModelSettings.reasoning` and `verbosity` and
serializes both alongside the strict response schema.

The original reasoning override was unset. [OpenAI's GPT-5.5 Pro documentation](https://developers.openai.com/api/docs/models/gpt-5.5-pro)
specifies high as the default, supports medium/high/xhigh, and warns that some
requests can take minutes. The local configuration now explicitly uses **medium**,
the lowest supported effort. Preflight rejects none/minimal/low for this model and
its snapshot names before creating a client. No model migration was performed.

`LIVE_VERBOSITY=low` is passed through the existing live model wrapper using the
SDK's supported `verbosity` field. [OpenAI's GPT-5.5 guidance](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-5.5)
describes verbosity separately from reasoning effort. Low verbosity does not waive
required claims, warnings, citations, or schema fields. Tests verify actual HTTP
serialization through an in-memory transport; model behavior still needs an
explicitly authorized live measurement.

| Agent | Model | Reasoning override, before → after | Verbosity override, before → after | Output cap, unchanged | Service deadline, before → after |
| --- | --- | --- | --- | --- | --- |
| Orchestrator | gpt-5.5-pro | unset → medium | unset → low | 512 | 120s → 540s shared workflow budget |
| Risk Explainability | gpt-5.5-pro | unset → medium | unset → low | 4,096 | 60s → 95s |
| Nutrition | gpt-5.5-pro | unset → medium | unset → low | 6,000 | 60s → 95s |
| Clinical Safety/Review | gpt-5.5-pro | unset → medium | unset → low | 6,000 | 45s → 95s per review |

The output caps are ceilings, not requested output lengths. Offline valid five-claim
risk JSON was 4,375 bytes for GDM and 4,623 bytes for preeclampsia, approximately
1,094/1,156 tokens using a rough bytes/4 heuristic. Reasoning also consumes output
capacity, and review findings can vary. These examples do not justify cutting the
caps or prove the existing caps will always be sufficient. All caps remain unchanged.

## Selected-outcome evidence

Previously, `get_explanation_context` sent the entire four-outcome repository
context, all snapshot features, pregnancy/visit values, and all provenance records,
in addition to allowed claims and definitions. The new frozen Pydantic
`RiskAgentEvidence` projects only the selected outcome into the agent-facing context.

It preserves the exact selected prediction record (probability, category, versions,
timestamp, mask status, baseline/residual, and top-five SHAP contributions), driver
feature values and provenance, snapshot/cutoff identifiers, gestational age, full
completeness metadata, and explanation limitations. Claim texts, definitions,
warnings, and abstention templates are unchanged. The projection checks scope,
prediction links, and driver values. It does not recalculate any prediction.

The complete validated `ExplanationContext` remains in the repository and
`RiskToolContext.evidence`. Both SDK and independent deterministic validators use
that full context. Missing provenance outside the selected drivers still causes
abstention. Masking and missingness are not inferred from a smaller feature set.
Nutrition and review evidence are unchanged.

`RISK_AGENT_COMPACT_EVIDENCE=true` is the default and the local setting. Setting it
to false restores the prior full payload for a controlled comparison. Compact JSON
also removes unnecessary separator whitespace. Both representations produced
identical validated scripted explanations across all four outcomes.

| Measurement | GDM full → compact | Preeclampsia full → compact |
| --- | --- | --- |
| Tool payload UTF-8 bytes | 30,055 → 9,258 (69% reduction) | 30,601 → 10,129 (67% reduction) |
| Second request serialized bytes | 40,157 → 17,058 | 40,730 → 17,990 |
| Approximate second request tokens, bytes/4 | 10,039 → 4,264 | 10,182 → 4,498 |
| Conservative input-token reservation | 44,253 → 21,154 | 44,826 → 22,086 |

These request measurements include instructions, tool schema, output schema, and
the SDK history produced by scripted responses. They exclude HTTP framing and any
additional live provider reasoning items. No local tokenizer is installed; bytes/4
is a rough comparison, **not actual model token usage**. The separate, deliberately
conservative cost reservation remains serialized bytes plus 4,096; it was not
replaced by the heuristic. Real returned usage remains authoritative for accounting.

Reproduce without API calls:

```sh
.venv/bin/python scripts/measure_risk_payload_offline.py
```

The [measurement artifact](examples/live_latency_payload_metrics.json) contains
aggregate sizes only, no raw evidence or credentials.

## Aligned local timeouts and unchanged cost controls

The former 60-second specialist deadline covered **both** model calls plus the tool,
while each individual request could take 45 seconds. The review service had only
45 seconds for its own two-call evidence/review sequence. The 120-second workflow
clock also constrained the mandatory reviews after delegation.

The local `.env` now uses this bounded profile; library defaults are unchanged:

```dotenv
LIVE_REASONING_EFFORT=medium
LIVE_VERBOSITY=low
RISK_AGENT_COMPACT_EVIDENCE=true
LIVE_REQUEST_TIMEOUT_SECONDS=45
RISK_AGENT_TIMEOUT_SECONDS=95
NUTRITION_AGENT_TIMEOUT_SECONDS=95
CLINICAL_REVIEW_TIMEOUT_SECONDS=95
ORCHESTRATOR_SPECIALIST_TIMEOUT_SECONDS=100
ORCHESTRATOR_TIMEOUT_SECONDS=540
LIVE_TIMEOUT_SECONDS=550
```

The 95-second service deadlines allow two 45-second requests plus five seconds
for tools and validation. The 100-second delegation deadline adds five seconds
around the service. A normal combined request makes three coordinator calls, two
calls per specialist, and two calls for each of two reviews: eleven model calls.
The workflow envelope is 3×45 + 2×100 + 2×95 + 15 = 540 seconds. The live budget adds
ten seconds of outer allowance. These are ceilings for a slow run, not latency
targets or promises of completion. Extra turns still consume the same deadlines.

The existing coordinator Runner timeout remains bounded. Reviews separately use
the remaining coordinator workflow clock, so they do not each receive a fresh
540 seconds. The live budget checks its remaining elapsed allowance before every
call and clips in-flight request deadlines to that remainder; it is not a separate
watchdog for arbitrary synchronous local work. The unchanged SDK HTTP timeout is
also 45 seconds. Cancellation retains unknown-usage reservations and withholds
unreviewed content. No automatic retries were enabled.

The local $5 cap, 24,000 total-token limit, model/tool call limits, pricing rates,
source approvals, synthetic visit allowlist, and all clinical guardrails are
unchanged. Longer wall-clock ceilings do not authorize extra spend. Existing cost
or token limits can still stop a run before the deadline.

## Diagnostics and offline verification

Existing per-model/request latency and returned input/output usage remain available.
Agent terminal events now aggregate their own observed model usage without adding
nested specialists or duplicate API events. Totals can be partial after a cancelled
request; unknown usage is not treated as zero. Tool events include payload byte
counts, and API events include input reservation, output cap, reasoning override,
and verbosity override. These metadata fields also appear in the developer table.
No raw prompts, evidence, outputs, or reasoning traces are added to diagnostics.

New offline tests exercise two-step SDK retrieval and output, equivalent full/compact
results for all outcomes, incomplete provenance, scope mismatches, SHAP/evidence/
warning/probability tampering, per-request/service/delegation/workflow/live-budget/
review timeouts, cost-stop propagation, all-agent usage metadata, and unsupported
Pro reasoning settings. The existing in-memory HTTP test now checks reasoning and
verbosity serialization on all eleven requests. Default tests block network access.

Final complete-suite result: **540 passed, 0 failed, 0 skipped in 50.94 seconds**.
No live OpenAI requests were made during implementation or verification.

## One controlled Risk test in VS Code

1. Restart any old Streamlit process after these code/settings changes; do not rely
   on a browser refresh to replace imported classes. Keep the API key in the local
   gitignored `.env` and never paste it into logs.
2. Select **Maternity: risk latency preflight (NO API)** in Run and Debug and press
   F5. This checks configuration and the bundled synthetic case without creating a
   client. Local preflight was run successfully during implementation.
3. Only when ready to authorize one paid execution, select **Maternity: PAID opt-in
   risk** and press F5 **once**. Its existing arguments select `PG00001_V05`, `gdm`,
   and `--mode risk`. The launch now explicitly enables sanitized diagnostics.
4. Risk mode runs the Risk Agent and its mandatory Clinical Safety/Review through
   existing services (normally four model calls). It does not invoke the
   Orchestrator LLM or Nutrition Agent. Combined mode retains all four agents.
5. Inspect the sanitized terminal summary and the saved workflow in **Maternity:
   Provider Dashboard (Developer Diagnostics)**. Do not run the full dataset or
   add an automatic retry on failure.

For comparison, use the same visit/outcome/model and record each request's latency,
returned input/output tokens, risk-agent duration, payload bytes, total estimated
cost, validation/review results, and release status. Confirm two risk model calls
and one successful retrieval. The target is a grounded released explanation within
95 seconds for the risk service, with smaller input and no weakened validation.
The previous failed case was a different visit/outcome, so its 36.6-second first
call is only context, not a controlled benchmark. One run cannot establish a stable
latency improvement; no live speedup has been claimed or measured here.

## Files changed

Created: `src/maternal_risk_ai/schemas/risk_evidence.py`,
`scripts/measure_risk_payload_offline.py`, `tests/test_live_latency.py`, this guide,
and `docs/examples/live_latency_payload_metrics.json`.

Modified: `src/maternal_risk_ai/config/settings.py`, `tools/risk_tools.py`,
`services/agent_service.py`, `services/live_budget.py`, `services/diagnostics.py`,
`schemas/diagnostics.py`, `live_agents.py` (all under `src/maternal_risk_ai/`),
`apps/provider_app/diagnostics_panel.py`, `tests/test_live_execution.py`,
`.env.example`, `.vscode/launch.json`, `README.md`, and the gitignored local `.env`
(only the named latency settings; credentials untouched).
