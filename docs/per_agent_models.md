# Per-agent live model configuration

The next isolated Risk test uses GPT-5.5 for Risk Explainability and its mandatory
Clinical Safety/Review. Orchestrator and Nutrition retain their existing Pro settings.
No paid request was made to configure or verify this change.

| Agent | Effective model | Reasoning | Verbosity | Standard input/output USD per million |
| --- | --- | --- | --- | --- |
| Orchestrator | gpt-5.5-pro | medium | low | 30 / 180, existing configuration |
| Risk Explainability | gpt-5.5 | low | low | 5 / 30 |
| Nutrition | gpt-5.5-pro | medium | low | 30 / 180, existing configuration |
| Clinical Safety/Review | gpt-5.5 | low | low | 5 / 30 |

[OpenAI's GPT-5.5 model documentation](https://developers.openai.com/api/docs/models/gpt-5.5)
confirms low reasoning, function calling, structured outputs, Responses API support,
and standard prices of $5 input/$30 output per million tokens. The existing
80,000-token input reservation ceiling is below the documented long-context pricing
threshold. Reservations do not assume a cached-input discount. These rates were
verified on November 23, 2026; actual model access and latency require a separately
authorized live test.

## One configuration path

`config/agent_models.py` resolves model, reasoning, verbosity, and price centrally.
The API factory, live-budget wrapper, preflight, dashboard preview, agent fallback
names, clinical review model metadata, and execution events use that resolver.
No agent definitions or orchestration paths were duplicated.

`OPENAI_MODEL`, `LIVE_REASONING_EFFORT`, and `LIVE_VERBOSITY` remain the defaults.
An optional typed `AGENT_MODEL_OVERRIDES` JSON object can override each of
`orchestrator`, `risk`, `nutrition`, and `clinical_review` independently. An omitted
agent or null field inherits the corresponding global default. Unknown agent names
and misspelled override fields are rejected.

The local gitignored `.env` now adds only these two settings:

```dotenv
AGENT_MODEL_OVERRIDES={"risk":{"model":"gpt-5.5","reasoning_effort":"low","verbosity":"low"},"clinical_review":{"model":"gpt-5.5","reasoning_effort":"low","verbosity":"low"}}
LIVE_MODEL_PRICES={"gpt-5.5":{"input_usd_per_million":"5","output_usd_per_million":"30","pricing_as_of":"2026-11-23"}}
```

The existing Pro fallback, Pro price metadata, global medium reasoning, low
verbosity, and credentials remain unchanged. Explicit mapping arguments replace
environment mappings, including `{}`. This prevents Pydantic's default deep merge
from reintroducing `.env` overrides into a revalidated configuration snapshot or
offline mocked workflow. Ordinary `.env` and process-environment loading still work.

For future Pro comparison, set an individual override to `gpt-5.5-pro` and reasoning
`medium`, or remove that agent's override to inherit the existing Pro defaults.
Do not retain `low` reasoning with Pro; preflight rejects it. Returning a model to
Pro automatically selects its matching existing legacy price record. No code
change is required. Changing an exact model ID without supplying matching price
metadata fails preflight rather than borrowing another model's rates.

## Accounting and reservations

Every live call reserves cost using the requesting agent's resolved model price.
Returned usage is settled with that same price. Cancelled/failed calls retain the
correct model-specific unknown-usage reservation. One shared $5 run cap still covers
all agents. Requests still use the standard service tier, with no automatic retries.

The cost summary lists the participating agents' models and rates. A single-model
Risk test reports `configured_model=gpt-5.5`. A mixed combined workflow reports
`configured_model=mixed`; its legacy single-rate fields are null and `agent_pricing`
contains the actual rates. API/model events and clinical review metadata identify
the effective configured model rather than labeling every response as the global
fallback. Offline Demo clears live overrides and remains scripted.

For `PG00001_V05`, outcome `gdm`, preflight reports:

| Quantity | Amount |
| --- | ---: |
| First Risk request input reservation | 10,721 tokens (conservative bytes/framing estimate) |
| First Risk request output cap | 4,096 tokens |
| First request estimated reservation | **$0.176485** |
| Normal four-call reservation envelope | **$2.20576** |
| Shared execution cost cap | **$5.00**, unchanged |

First reservation = `(10,721 × 5 + 4,096 × 30) / 1,000,000`.
The four-call envelope uses two Risk calls at the 80,000 input/4,096 output limits
and two review calls at 80,000 input/6,000 output limits. It is a conservative
planning envelope for the normal successful path, **not expected billing, a
single upfront reservation, or a guarantee for extra turns**. Actual reservations
are recalculated before each call. The 24,000 total-token limit remains active.

All timeouts are unchanged from the preceding latency work: 45 seconds per model
request, 95 seconds for Risk/Nutrition/review services, 100 seconds per delegated
specialist, 540 seconds for the coordinator workflow, and 550 seconds for the live
elapsed allowance. Output-token limits, turn/tool-call limits, synthetic allowlist,
SHAP/prediction integrity, nutrition approval rules, and release policy are unchanged.

## VS Code: preflight, then one explicitly authorized test

1. Open the `maternal-risk-ai-2` workspace.
2. Select **Maternity: risk latency preflight (NO API)** in Run and Debug and press F5.
   It reports all four effective profiles, prices, and the Risk reservation above.
3. When ready to authorize one paid execution, select **Maternity: PAID opt-in risk**
   and press F5 once. Its existing arguments are `--live --mode risk --visit-id
   PG00001_V05 --outcome gdm`; it reads the updated `.env` and enables local diagnostics.
4. This normally makes four model requests: Risk retrieval/output and review
   retrieval/output. Orchestrator and Nutrition LLMs are not invoked in isolated
   risk mode. Clinical review and deterministic release remain mandatory.
5. Inspect latency, returned tokens, effective model, estimated cost, grounding,
   and review/release status. Stop and inspect any failure before another paid run.

Existing VS Code launch definitions were inspected and reused without alteration.
Restart an existing Streamlit process after Python configuration schema changes;
browser refresh alone does not replace imported Settings classes.

## Offline checks and changed files

Tests cover all four independent overrides, JSON environment loading, explicit
snapshot replacement, missing/mismatched pricing, Pro reasoning validation,
mixed-model costs and telemetry, unknown-usage reservations, pre-request cost
rejection, and Risk preflight amounts. The actual production API factory and SDK
run an eleven-request mixed-model workflow against an in-memory HTTP transport,
verifying model IDs, reasoning, verbosity, strict schemas, tools, and guardrails.
Default pytest blocks network access and does not need an API key.

Final verification: **556 passed, 0 failed, 0 skipped in 52.82 seconds**. The real
local Risk preflight passed with `live_calls_made=0`, effective model `gpt-5.5`,
and the reservation figures above. No paid API execution was performed.

Created:

- `src/maternal_risk_ai/config/agent_models.py`
- `tests/test_agent_model_configuration.py`
- `docs/per_agent_models.md`

Modified (source paths relative to `src/maternal_risk_ai/`):

- `config/settings.py`, `live_agents.py`
- `services/live_budget.py`, `services/provider_dashboard.py`
- `schemas/live_execution.py`, `schemas/diagnostics.py`
- `agents/orchestrator.py`, `agents/nutrition.py`, `agents/clinical_safety.py`
- `tools/clinical_review_tools.py`
- Repository files: `apps/provider_app/diagnostics_panel.py`, `tests/test_live_execution.py`,
  `.env.example`, `README.md`, and the gitignored local `.env` (two settings only).
