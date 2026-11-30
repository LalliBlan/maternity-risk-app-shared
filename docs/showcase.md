# Five-pregnancy showcase

The dashboard now has a **Showcase visit** selector with 15 existing synthetic
cases. No new pregnancy data, predictions, or nutrition recommendations were created.

| Pregnancy | V05: weeks | V07: weeks | V10: weeks |
| --- | --- | --- | --- |
| PG00001 | 28.0 | 31.714 | 38.0 |
| PG00002 | 28.0 | 32.0 | 37.857 |
| PG00003 | 28.0 | 32.143 | 38.286 |
| PG00007 | 28.0 | 32.0 | 38.143 |
| PG00008 | 28.0 | 32.143 | 38.286 |

The dataset has middle visits near 32 weeks, not exactly 31 weeks. The dashboard
shows the original recorded gestational ages. All four outcomes are scored and
the evidence has complete measurement provenance for these showcase visits.

## Present the application

1. Open http://127.0.0.1:8501 while the server is running. Alternatively, start
   **Maternity: Provider Dashboard** in VS Code's Run and Debug panel.
2. At the top of the sidebar, explicitly select **Demo — Exercise Only** under
   **Nutrition source policy**. Strict remains the default for new sessions.
3. Select a **Showcase visit**. Pregnancy, prenatal visit, and prediction-run
   selectors update together. Use V05, V07, and V10 for the three stages.
4. Select a complication and **Combined risk and nutrition**.
5. For a demonstration that requires no API access, keep **Offline Demo** and click
   **Generate AI Analysis**. Explain to your audience that the real SDK orchestration,
   evidence tools, validation, and release policy execute, but model responses and
   clinical review judgments are scripted.
6. Inspect the prediction cards, longitudinal chart, SHAP chart, nutrition sources,
   and clinical review tabs. Changing a showcase selection clears the old analysis.

Every one of the 15 showcase visits has been tested with all four complications:
**60 completed mocked combined workflows**, with explanations, permitted exercise
nutrition education, and passing scripted reviews. These tests do not establish
clinical validity or live-model reliability.

The complete default pytest suite passed: **471 tests**. Network access was blocked
by the existing offline test fixture throughout the suite.

## Expanded live authorization

The project's local, ignored `.env` now includes all 30 prediction-bearing visits
for these five pregnancies in `LIVE_ALLOWED_VISIT_IDS`. This includes intermediate
visits V06, V08, and V09 as well as the 15 showcase presets. Previously permitted
IDs are retained. Other pregnancies remain available for offline browsing and
execution; they are not automatically authorized for paid requests.

All 15 presets passed local live preflight with the saved configuration and no
network access. Selecting **Live OpenAI** still requires confirmation for each
paid run. The API key, model selection, $5 estimated per-run cap, token/tool limits,
timeouts, clinical guardrails, source approval metadata, and production restrictions
were not changed. There is no automatic execution across all cases.

The $5 cap is per run, not a total showcase budget. Separate paid runs can incur
additional costs. No live OpenAI calls were made while preparing this showcase.

The previously reported live-model error remains undiagnosed. Expanding the visit
allowlist resolves the visit-authorization block, but cannot guarantee a successful
API response or clinical release. Use the explicitly labeled offline workflow for
the verified demonstration until the separate live failure has been investigated.

## Changed files

- `.env`: expanded only `LIVE_ALLOWED_VISIT_IDS`; credentials and other settings preserved.
- `src/maternal_risk_ai/services/showcase.py`: curated IDs and repository-backed visit metadata.
- `apps/provider_app/app.py`: quick case selector and selection synchronization.
- `tests/test_provider_dashboard.py`: 60 full mocked workflows, catalog/preflight test,
  and UI selection/invalidation test.
- `docs/showcase.md`: this guide.
- `README.md`: showcase guide link.
