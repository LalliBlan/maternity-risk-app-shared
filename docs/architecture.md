# Planned architecture

All execution blocks below are future work. Only schemas, settings, and interface
contracts exist today.

```mermaid
flowchart TD
    V[Prenatal Visit Data] --> M[Predictive ML Model]
    T[Configurable ML Thresholds] --> R[Risk Probability + Risk Category]
    M --> R
    R --> S[SHAP Explainability]
    M -. same model and preprocessing .-> S
    V -. visit features .-> S
    S --> O
    subgraph A[Multi-Agent System]
        O[Orchestrator] --> E[Explainability Agent]
        O --> N[Nutrition Agent]
        O --> L[Literature Agent]
        O --> C[Safety Agent]
        E --> C
        N --> C
        L --> C
    end
    C --> P[Provider Application]
    R --> P
    M -. execution data .-> D[Evaluation Dashboard]
    S -. execution data .-> D
    A -. execution data .-> D
```

The ML layer owns probability and category assignment. Category thresholds will be
configurable, versioned, and validated later; no defaults are chosen now. LLM
agents may interpret supplied results, retrieve evidence, and flag issues. They
must never independently predict or change risk. Safety review may flag or withhold
unsafe narrative content, but must not rewrite the ML output.

`RiskPrediction` records are frozen and `AgentOutput` has no prediction fields.
These are initial boundaries, not a complete enforcement system: future services
must validate model output, retain provenance, and keep narrative output separate.

Patient → pregnancy → visit identifiers support future longitudinal histories.
Each prediction refers to one visit and a model version. Referential integrity,
chronological validation, persistence, and longitudinal visualizations are future work.

`RiskModel.predict_proba(features)` defines a single-visit probability contract;
`SHAPExplainer.explain(features)` defines a contribution-list contract. Neither is
implemented. SHAP output scale, baseline, and positive outcome must be specified
alongside the future explainer; signs describe model contributions, not causality.

FastAPI will coordinate services. Separate Streamlit applications are planned for
provider review and model/agent/tool evaluation. No application is runnable yet.
