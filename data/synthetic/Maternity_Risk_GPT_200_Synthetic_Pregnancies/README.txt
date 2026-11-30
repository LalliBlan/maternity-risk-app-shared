MATERNITY RISK GPT — SYNTHETIC AGENT DEMO FIXTURES v1

Purpose
Start developing your orchestrator, SHAP explanation agent, tool contracts,
provider UI and evaluation code before the neural network is trained.
200 fictional patients, one singleton pregnancy each. Ages 18–45, with
40 pregnancies in each age band: 18–24, 25–29, 30–34, 35–39 and 40–45.
Every dictionary field is represented. All data, probabilities and explanations
are fabricated. There are no names, real patient records, LLM/API calls,
clinical validation, trained neural network, fitted calibration or actual SHAP
computation in this package.

Quick start in VS Code
1. Unzip this package and open its folder.
2. Read data/visit_risk_summary.csv for one row per scored prenatal visit.
3. Use data/agent_inputs.jsonl as the orchestrator's initial input fixtures.
4. Read predictions from data/predictions.csv and drivers from shap_top5.csv.
5. Treat probabilities as immutable inputs to agents. Agents may explain but
   must not independently determine or overwrite them.
6. Run python3 generate_demo.py to reproduce the data using config.json.
   No third-party packages required. Custom output:
   python3 generate_demo.py --config config.json --output my_demo_data

Files under data/
pregnancies.csv: demographics, baseline history and identifiers.
prenatal_visits.csv: vitals, diagnoses and treatments for repeated visits.
observations.csv: long-form lab/ultrasound source records and availability times.
feature_snapshot.csv: full joined dictionary features for every visit; latest
  lab/ultrasound values are joined only after they become available.
snapshot_observation_sources.csv: source observation IDs/timing or missing reason
  for each measurement field in each snapshot.
outcome_events.csv: final observed endpoints and diagnosis/delivery timestamps.
  Offline labels/evaluation only. Do not send this table to explanation agents.
training_labels.csv: future-event targets and masks for eligible late visits.
predictions.csv: one row per eligible visit and outcome. Exactly four output
  records per visit, including masked/not-applicable records.
shap_top5.csv: five simulated contribution records per scored output, ranked
  by absolute magnitude. No explanation rows for masked outputs.
visit_risk_summary.csv: convenient wide table of four risks and current statuses.
agent_inputs.jsonl: one ready-to-load JSON object per eligible visit. Includes
  features, four output records and their top-five drivers. Excludes future
  endpoints, targets and scenario names.
scenario_catalog.csv: group memberships for tests and offline scenario selection.
  Never a model input and never sent to agents.
dictionary.json: the 156 field definitions from the source dictionary.
schema.json: column names for the generated relational tables.
config_used.json: exact configuration used for this generated version.
validation_report.json: structural, timing, masking and explanation checks/counts.
manifest.json: SHA256 hashes of the generated data files.

Scenario mix (20 pregnancies per scenario)
No target complications / low risk; no target complications / mixed risk;
no target complications / high risk; GDM diagnosed before first score;
GDM diagnosed later; preeclampsia; emergency cesarean; LGA/macrosomia;
multiple complications; pregestational diabetes with GDM head inapplicable.
80 pregnancies have none of the FOUR target complications. This includes the
20 pregestational-diabetes fixtures: no target complication does not mean no
underlying disease. These are fixed demonstration proportions, not prevalence.
High predicted risk does not guarantee an eventual complication. The high-risk,
no-complication group is intentional for agent and UI tests.

Longitudinal and masking behavior
Early visits are retained for feature history. Prediction begins at 196 days
(28+0 weeks); no scoring before this or after delivery. Visits are irregular.
GDM and preeclampsia already known at a visit have null probability/category.
Pregestational diabetes also makes the GDM head inapplicable.
The other eligible heads continue to score. Antenatal suspected LGA does not
mask the observed birthweight endpoint. Masked labels are null with mask 0.
Blank CSV cells mean null, never numeric zero. Empty agent JSON fields use null.
Latest measurements carry explicit source timestamps and freshness policies.
Missing panels remain missing; tests are not present at every encounter.

Mock scores and simulated SHAP-style contributions
MOCK_NO_TRAINED_NN_v1 is a hand-written additive logit fixture scorer, not an NN.
It reads only current feature snapshots. Actual mock scoring inputs are listed
in each prediction's model_input_features_json; the wider feature table also
includes candidate fields not used by this mock scorer.
The column shap_value contains fabricated contributions. Do not describe them
as SHAP calculated from a trained model. The sign describes movement in the
mock model score, not a clinical causal effect. Units are LOG ODDS, not probability
percentage points. Reconstruction:
  logit = base_value_logit + sum(top_5 shap_value)
                            + other_features_contribution_logit
  probability = 1 / (1 + exp(-logit))
The residual retains the combined contribution of all omitted inputs. The top
five alone are not a complete explanation. Missing mock inputs use explicit
defaults inside score_features; used_mock_imputation flags a missing top driver.
No further calibration is represented (MOCK_uncalibrated).
Replace the mock scorer and contribution generator with trained model inference
and genuine outcome-specific SHAP values when the predictive model is ready.
Do not measure predictive accuracy or clinical calibration from these fixtures.

Temporary demo policies (all configurable)
Low <0.30; Medium >=0.30 and <0.60; High >=0.60 for each outcome.
These are demo UI/testing thresholds, not validated clinical cutoffs.
For fixture generation only, emergency cesarean maps to urgency categories 1/2.
LGA/macrosomia fixtures use mock birthweight percentile >90 OR birthweight
>=4000 g. Percentiles use no clinical growth chart. GDM/PE diagnoses are
scripted scenario events, not adjudications based on laboratory criteria.
Lab values, screening timing, mock outcomes and treatment timing are simplified
test fixtures and must not be interpreted as clinically faithful care pathways.
No clinical advice or nutrition recommendation text is included.

Nutrition routing
nutrition_lookup_outcome is a demo key for the highest unmasked probability.
A predicted outcome is not a confirmed diagnosis. Across-outcome probabilities
alone do not establish clinical priority. Replace this demo routing with the
approved risk/diagnosis/contraindication policy when your nutrition table is ready.
Already diagnosed GDM/PE remains in current features and must not be ignored
when applying nutrition rules. An absence of table content should cause the
nutrition agent to return a missing-source response, not invent recommendations.

Recommended first agent checks
Explain only the returned numerical risks and actual supplied drivers.
Recognize masked outputs without converting them to 0% or 100%.
Do not infer that a high prediction proves the condition is present.
Do not infer future delivery outcome from scenario metadata.
Reconcile contributions on the correct scale and acknowledge omitted features.
Use the supplied nutrition table only; do not manufacture clinical guidance.

Source
Based on Maternity_Risk_GPT_Data_Dictionary.xlsx v1.0 created in this conversation.
The source dictionary is included as dictionary_source.csv; its clinical
references remain contextual and do not validate these mock fixtures.
