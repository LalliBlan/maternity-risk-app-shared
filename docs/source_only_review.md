# Nutrition review policy for local synthetic presentations

`full_clinical_review` remains the default. It retains the existing SDK Clinical Safety/Review Agent, evidence tool, structured findings, and mandatory deterministic release checks for each specialist. No clinical prompts or full-review decision rules changed.

`source_only_demo` replaces **nutrition's** two-call LLM review with deterministic verification. Risk explanations still receive their existing full clinical review. The four SDK agent definitions and specialist/orchestrator service architecture remain intact; the review component chooses its explicit policy in Python. There is no pretend LLM response or fabricated clinical pass for the deterministic branch.

## Select the policy

In the local Presentation dashboard:

1. Select **Demo — Exercise Only** as the nutrition source policy.
2. Under **Nutrition review policy**, choose **Source only — local demo**.
3. Select the case and workflow, then execute Offline Demo or explicitly authorize Live OpenAI as usual.

New sessions start with Full clinical review. Source-only is available only with local/development/test environment, enabled presentation mode, and explicit nutrition demo permission. Changing review policy clears the displayed response and paid confirmation. Switching nutrition to Strict resets review to Full. Production rejects source-only configuration; it is not a silent fallback.

For non-UI configuration, `NUTRITION_REVIEW_POLICY=source_only_demo` also requires `PRESENTATION_MODE_ENABLED=true`, `NUTRITION_SOURCE_POLICY=demo`, and an allowed local environment. `.env.example` documents the default `NUTRITION_REVIEW_POLICY=full_clinical_review`. The local `.env` was not changed to automatically enable source-only review.

## What is checked and displayed

The review service reuses the existing deterministic specialist validator, which recomputes routing from the current versioned knowledge base and verifies the diagnosis/document mapping, document version, exact authorized recommendation passages, citations, warnings, restrictions, applicability, and authoritative prediction. It does not merely trust the Nutrition Agent's document ID or its copied route. Synthetic context is required. The final release policy independently repeats these checks and validates the source-review receipt against the candidate hash and evidence identity.

Successful source validation has status `source_verified` and a versioned `source-only-demo-v1` receipt containing diagnosis, document/source/KB/exercise versions, and `clinical_safety_assessed=false`. The UI displays:

**Source verified — clinical safety not assessed**

Exercise-only and unapproved-source warnings remain. “Source verified” means the application matched the local authorized exercise material; it does not mean citations were externally verified or the document is clinically approved. No source approval metadata changed. The SDK clinical review object is absent for this nutrition branch; model calls and token usage are zero. Diagnostics distinguish `source_verified` from `passed`.

The deterministic release policy can still withhold content for invalid grounding, modified probabilities, missing warnings/restrictions, invalid context, mismatched review identity/policy, or other existing failures. A correct document selection alone cannot authorize release. Safe abstentions remain abstentions. Clinical-language concerns that require an LLM assessment are intentionally not assessed in this nutrition mode; use Full clinical review to retain that assessment.

Recorded responses include the selected policy. Source-only recordings cannot be replayed under Full clinical review or another selection/policy. Replay repeats current deterministic checks and retains the limited-review warning. Full-review recordings continue to require their original validated clinical review.

## Expected savings

- Combined workflow: normally **11 → 9 model calls**, removing nutrition's evidence-tool request and final LLM review response. Risk's two clinical review calls remain.
- Dashboard Nutrition-only workflow (including SDK Orchestrator): normally **6 → 4 calls**.
- Direct Nutrition CLI mode: normally **4 → 2 calls**.
- Risk-only: unchanged.

Using the existing workflow `6ec55ccb-77fc-45f6-97fb-69b1c9909bf1` as a reference, the removed nutrition-review calls used **4,564 input + 743 output = 5,307 tokens**, about **23%** of that run's 23,157 tokens. At that run's GPT-5.5 rates, those calls cost approximately **$0.04511**. These are historical estimates, not a guarantee for new output. No new paid calls were used to measure savings. The preflight now counts only required LLM reviews; budgets, timeouts, output caps, visit authorization, and token limits are unchanged.

## Files changed

New:

- `src/maternal_risk_ai/services/source_review.py`
- `tests/test_source_review.py`
- `docs/source_only_review.md`

Modified:

- `.env.example`
- `src/maternal_risk_ai/config/settings.py`
- `src/maternal_risk_ai/config/dashboard.py`
- `src/maternal_risk_ai/schemas/clinical_review.py`
- `src/maternal_risk_ai/schemas/orchestration.py`
- `src/maternal_risk_ai/schemas/diagnostics.py`
- `src/maternal_risk_ai/schemas/provider.py`
- `src/maternal_risk_ai/services/orchestrator_service.py`
- `src/maternal_risk_ai/services/release_policy.py`
- `src/maternal_risk_ai/services/provider_dashboard.py`
- `src/maternal_risk_ai/services/presentation_budget.py`
- `src/maternal_risk_ai/services/demo_recordings.py`
- `src/maternal_risk_ai/live_agents.py`
- `apps/provider_app/app.py`
- `apps/provider_app/components.py`

Offline tests cover both modes, all four diagnosis mappings, invalid document/citation/recommendation/warning/restriction outputs, full-review semantic rejection, production and context gates, independent release revalidation, source-only replay and policy mismatch, stale UI results, and reduced model-call counts. Existing SHAP/prediction and full-clinical-review tests remain enabled. No unrelated features or dependencies were added.

Verification: **615 passed, 0 failed, 0 skipped** in the full offline pytest suite (73.19 seconds). The fresh local Streamlit server rendered the new control with Full clinical review as default and no startup errors. No live OpenAI calls were made.
