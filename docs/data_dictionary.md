# Initial data dictionary

All identifiers are nonempty strings. Dates use ISO 8601 (`YYYY-MM-DD`); prediction
and agent timestamps require timezone offsets. Extra schema fields are rejected.

| Schema | Fields and meaning |
| --- | --- |
| Patient | `patient_id`; `age`: nonnegative integer years at example visit; `synthetic`: must be true (default true) |
| Pregnancy | `pregnancy_id`; `patient_id`; `estimated_due_date`; optional `pregnancy_start_date` (default null) |
| PrenatalVisit | `visit_id`; `pregnancy_id`; `visit_date`; `gestational_age_weeks`: nonnegative decimal weeks; `weight_kg`: positive kilograms; `bmi`: positive kg/m²; `systolic_blood_pressure` and `diastolic_blood_pressure`: positive mmHg |
| RiskPrediction | `prediction_id`; `visit_id`; `predicted_probability`: finite value in [0,1]; `risk_category`: LOW, MEDIUM, HIGH; `model_version`; `prediction_timestamp` |
| SHAPFeatureContribution | `feature_name`; `feature_value`: numeric, string, boolean, or null; `shap_value`: finite contribution on a future documented model-output scale; `direction`: INCREASES_RISK, DECREASES_RISK, or NEUTRAL, matching its sign |
| AgentOutput | `agent_name`; `run_id`; `output_text`; timezone-aware `timestamp`; `success`: boolean; optional `error_message` (default null) |

No risk thresholds or clinical upper measurement bounds are specified. The schema
accepts supplied risk categories without calculating or clinically validating them.
Cross-record links are demonstrated in the fixture test; database constraints,
feature preprocessing, missing measurement policy, and date consistency checks
are deferred. The pregnancy start date represents the synthetic gestational
reference date, not an inferred conception date.
