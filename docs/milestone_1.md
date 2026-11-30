# Milestone 1: validated explanation evidence

This milestone implements read-only CSV retrieval, immutable Pydantic contracts,
and deterministic validation. It contains no LLM calls, agents, inference,
probability reconstruction, risk categorization, or model training.

## Usage

Run from the repository root with the existing virtual environment:

```python
from pathlib import Path
from maternal_risk_ai.data_access.csv_repository import CsvRepository

data_dir = Path(
    "data/synthetic/Maternity_Risk_GPT_200_Synthetic_Pregnancies/data"
)
repository = CsvRepository(data_dir)
context = repository.get_explanation_context("PG00001_V05")
serialized = context.model_dump_json(indent=2)
```

`PG00001_V05` is an existing synthetic fixture, not a patient identifier from a
clinical system. `example_explanation_context.json` is the full validated output
of this call, exported from existing records; it is not newly generated test data.

If several runs exist at a visit, pass `prediction_run_id` explicitly. No run is
silently selected by time or version. An early visit without predictions produces
`PredictionRunNotFoundError`, never a fabricated zero-risk record.

## Architecture and contracts

- `data_access/repository.py`: storage-independent `ExplanationRepository`
  protocol and public error hierarchy.
- `data_access/csv_repository.py`: CSV loading, indexing, selection, and assembly.
  The constructor checks headers, key uniqueness, structural relationships, and
  observation records. Retrieval validates the selected run, snapshot, and evidence.
  Tables are cached in memory for the repository lifetime; instantiate again to
  reload. Treat source files as a stable export while constructing a repository.
- `schemas/prediction.py`: new `OutcomePrediction` and
  `SuppliedSHAPContribution` contracts alongside the unchanged original
  `RiskPrediction`/`SHAPFeatureContribution` contracts. The old contracts remain
  for compatibility; the repository uses only the new outcome-specific contracts.
- `schemas/explanation_context.py`: `ExplanationContext`, `PregnancyEvidence`,
  `VisitEvidence`, `FeatureValue`, `ObservationProvenance`, and `Completeness`.
  Nested records are frozen and collections are tuples, rather than mutable lists
  or dictionaries. `context.feature(name)` distinguishes an absent feature
  (`KeyError`) from a present feature whose value is null.

CSV decimal numbers use `Decimal`, including probabilities, SHAP values, baseline,
residual, and continuous features. JSON serializes decimals as strings, preserving
precision. Do not have a future LLM reformat these into authoritative numeric
records; display values from the original evidence. Categories retain the original
`Low`/`Medium`/`High` spelling. Blank CSV values remain null. No risk thresholds are
used or inferred. `model_input_features_json` becomes an immutable tuple of names;
explanation version metadata is preserved as the supplied `explanation_source`.

The seven allowed evidence tables are pregnancies, prenatal visits, snapshots,
predictions, SHAP drivers, observations, and snapshot observation sources.
Only the two measurement freshness settings are used from `config_used.json`.
No outcome-event, training-label, scenario, wide-summary, or prebuilt agent-payload
table is opened. Column allowlists are pinned to the existing dictionary schema;
unexpected columns, including injected future labels, fail closed.

## Deterministic guardrails

| Guardrail | Implementation | Behavior |
| --- | --- | --- |
| A: prediction integrity | `prediction_integrity.validate_prediction`, `assert_prediction_unchanged`; `OutcomePrediction` | Finite [0,1] probabilities, exact category vocabulary, status/null consistency, metadata preservation; never calculate a category or probability |
| B: masking | `prediction_integrity.validate_masking`; `OutcomePrediction` | Check supplied known-diagnosis flags and pregestational diabetes; masked outputs have no scores, baseline, residual, inputs, or drivers; preserve available reason |
| C: temporal boundaries | `data_validation.validate_snapshot_links`, `validate_available_observation`, `validate_provenance`; context validator | Baseline/visit/cutoff/prediction ordering, source timing, and latest available measurement checks under the export's freshness policy |
| D: SHAP grounding | `prediction_integrity.validate_shap_grounding`; contribution/prediction validators | Correct prediction/outcome/snapshot links, matching raw feature values, ranks 1–5, descending supplied magnitude, direction/sign consistency, log-odds scale, and imputation flags |
| E: provenance | `data_validation.validate_provenance`; repository policy | Distinguish missing audit rows from missing clinical measurements; independently check available observation values; return structured coverage |
| F: referential integrity | `data_validation.unique_index`, `validate_snapshot_links`; repository relationship checks and context validator | Reject duplicate keys, broken/cross-pregnancy joins, missing outcomes, inconsistent run metadata, unknown visits/runs, and ambiguous run selection |

Python's frozen Pydantic models protect ordinary field and nested collection
mutation. Pydantic deliberately permits unvalidated `model_copy(update=...)` and
`model_construct(...)`; these are not trusted boundaries. `validate_prediction`
serializes and revalidates an object, and `assert_prediction_unchanged` compares
all fields against retained source evidence. Future services should use these
checks before accepting externally supplied or agent-returned prediction objects.
Immutability is not a security boundary against arbitrary Python code.

## Provenance policy and limitations

Default `provenance_policy="reject"` raises `IncompleteProvenanceError` if any of
the expected 19 measurement provenance records is missing for a selected snapshot.

For explicit inspection, `CsvRepository(data_dir, provenance_policy="flag")`
returns `completeness.status="incomplete_provenance"`. Missing records remain
`provenance_status="missing_record"` with no invented observation ID or timestamps.
The repository independently checks the snapshot's raw measurement values against
observations available at the cutoff before returning even a flagged context.
Contradictory joins, source timestamps, future values, ambiguous observations, and
malformed predictions always block in either mode. No unverified raw measurement
is returned because an audit row happened to be missing.

The original data has 2,300 missing provenance rows: 121 snapshots have no rows and
one has 18 of 19. Of 1,180 scoring visits, 1,106 have complete measurement provenance
and 74 require the explicit flag policy. These source gaps have not been repaired.

`complete` means coverage of the 19 measurement provenance records. It does not
mean all clinical values are present or all feature derivations have been audited.
Baseline/current visit fields use their record-level availability timestamps.
Derived trend features remain supplied upstream snapshot values, with no separate
per-feature derivation lineage in this dataset; they are not independently
recomputed by this milestone. This limitation is included in every context.

The contract intentionally targets this synthetic fixture version: four outputs,
five drivers for scored outputs, mock explanation provenance, and log-odds scale.
Adapting it to a trained model, different scales, partial explanations, revised
schemas, or independently versioned outcome heads requires an explicit contract
change. These fixtures cannot establish predictive or clinical validity.

Error messages from repository operations omit row values and identifiers. The
repository performs no logging and has no write methods. Tests create altered
fixtures only in pytest temporary directories; original source CSVs are unchanged.

## Verification and next milestone

Run `.venv/bin/python -m pytest -q` from the repository root. Tests include all
1,180 scoring visits, existing diagnosed/not-applicable cases and imputed drivers,
the actual provenance gap, immutable output and JSON round trips, exact numerical
preservation, and isolated corrupted fixtures. An I/O boundary test ensures no
future-label/scenario tables are read. A hash check ensures source CSVs are unchanged.

The editable installation now points at `maternal-risk-ai-2`, using the existing
Python 3.13.2 environment. Pip obtained the declared setuptools backend in an
isolated build environment and reinstalled the local project with `--no-deps`;
runtime dependencies were not upgraded.

The next milestone is one OpenAI Agents SDK function tool wrapping this repository,
followed by one Risk Explainability Agent with a structured narrative/evidence-reference
output. Keep authoritative probabilities in retained source records, validate
grounding deterministically, and evaluate on scored, masked, imputed, and incomplete
provenance cases before adding orchestration or nutrition workflows.
