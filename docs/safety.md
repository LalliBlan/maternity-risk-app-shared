# Research safety boundaries

This is a research/portfolio prototype using synthetic data and is not intended
for clinical use. No validated model, recommendations, or clinical workflow exists.

Only synthetic patient records are permitted during this stage. The synthetic
flag is a development constraint; it does not verify provenance or anonymize data.
Do not add real patient data or credentials to source control.

Future probabilities and risk categories must originate in the ML layer. Agents
may explain, retrieve evidence, and review narrative outputs, but may not create
or modify risk estimates. A safety agent is not a substitute for clinical validation.

Schema validation checks basic data shape, not clinical plausibility. Clinical
outcome selection, threshold validation, calibration, fairness, privacy controls,
and prospective evaluation remain future work.
