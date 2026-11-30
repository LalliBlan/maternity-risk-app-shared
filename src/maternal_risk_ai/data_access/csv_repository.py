"""Read-only repository for the existing synthetic fixture format.

Only seven evidence tables and config_used.json are opened. Source CSVs are never
written. Records are indexed at construction; construct a new repository to reload.
Missing audit rows block by default. `provenance_policy="flag"` permits incomplete
audit coverage only after independently checking measurement values against the
available observation history. Contradictions and future evidence always block.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from maternal_risk_ai.data_access.repository import (
    AmbiguousPredictionRunError, IncompleteProvenanceError, InvalidDataError,
    PredictionRunNotFoundError, RepositoryError, UnknownVisitError,
)
from maternal_risk_ai.guardrails.data_validation import (
    MEASUREMENT_TYPES, METADATA_FIELDS, PREGNANCY_TYPES, SNAPSHOT_TYPES,
    VISIT_TYPES, boolean, feature_values, number, parse_fields,
    parse_value, read_csv, require, timestamp, unique_index,
    validate_provenance, validate_snapshot_links,
)
from maternal_risk_ai.guardrails.prediction_integrity import (
    validate_masking, validate_prediction, validate_shap_grounding,
)
from maternal_risk_ai.schemas.explanation_context import (
    Completeness, ExplanationContext, PregnancyEvidence, VisitEvidence,
)
from maternal_risk_ai.schemas.prediction import OUTCOMES, OutcomePrediction, SuppliedSHAPContribution
from maternal_risk_ai.schemas.provider import PredictionRunOption, VisitOption


OBSERVATION_COLUMNS = (
    "observation_id", "pregnancy_id", "visit_id", "observation_code", "test_panel_id",
    "ordered_at", "measured_at", "available_at", "value_numeric", "value_text", "unit",
    "missing_reason", "ogtt_protocol",
)
SOURCE_COLUMNS = (
    "feature_snapshot_id", "feature_name", "observation_id", "measured_at", "available_at", "missing_reason",
)
PREDICTION_COLUMNS = (set(OutcomePrediction.model_fields) - {"model_input_features", "top_5_shap"}) | {"model_input_features_json"}


class CsvRepository:
    """Retrieve synthetic evidence without loading a model, SDK, or future labels."""

    def __init__(self, data_dir: str | Path, *, provenance_policy: Literal["reject", "flag"] = "reject") -> None:
        require(provenance_policy in {"reject", "flag"}, "Unknown provenance policy")
        self._policy = provenance_policy
        root = Path(data_dir)
        schemas = {
            "pregnancies": PREGNANCY_TYPES,
            "prenatal_visits": VISIT_TYPES,
            "feature_snapshot": SNAPSHOT_TYPES,
            "predictions": PREDICTION_COLUMNS,
            "shap_top5": SuppliedSHAPContribution.model_fields,
            "observations": OBSERVATION_COLUMNS,
            "snapshot_observation_sources": SOURCE_COLUMNS,
        }
        tables = {name: read_csv(root / f"{name}.csv", columns) for name, columns in schemas.items()}
        self._pregnancies = self._index(tables["pregnancies"], "pregnancy_id", "pregnancies")
        self._visits = self._index(tables["prenatal_visits"], "visit_id", "prenatal_visits")
        self._snapshots = self._index(tables["feature_snapshot"], "feature_snapshot_id", "feature_snapshot")
        self._predictions = self._index(tables["predictions"], "prediction_id", "predictions")
        raw_observations = self._index(tables["observations"], "observation_id", "observations")
        self._sources = unique_index(tables["snapshot_observation_sources"], ("feature_snapshot_id", "feature_name"), "snapshot_observation_sources")
        unique_index(tables["shap_top5"], ("prediction_id", "rank"), "shap_top5")
        self._drivers = defaultdict(list)
        self._runs = defaultdict(lambda: defaultdict(list))
        self._observations = {}
        self._observation_history = defaultdict(list)
        try:
            config = json.loads((root / "config_used.json").read_text())
            self._max_age = {"lab": config["latest_lab_max_age_days"], "ultrasound": config["latest_ultrasound_max_age_days"]}
            require(all(type(v) is int and v > 0 for v in self._max_age.values()), "Invalid observation freshness configuration")
            self._validate_references(tables, raw_observations)
            for identifier, row in raw_observations.items():
                observation = self._parse_observation(row)
                self._observations[identifier] = observation
                self._observation_history[(row["pregnancy_id"], row["observation_code"])].append(observation)
        except RepositoryError:
            raise
        except (OSError, ValueError, KeyError, TypeError):
            raise InvalidDataError("Malformed evidence or freshness configuration") from None

    @staticmethod
    def _index(rows: list[dict], key: str, table: str) -> dict[str, dict]:
        return {k[0]: row for k, row in unique_index(rows, (key,), table).items()}

    def _validate_references(self, tables: dict, observations: dict) -> None:
        for visit in self._visits.values():
            require(visit["pregnancy_id"] in self._pregnancies, "Visit refers to an unknown pregnancy")
        for snap in self._snapshots.values():
            visit = self._visits.get(snap["visit_id"])
            require(visit is not None and visit["pregnancy_id"] == snap["pregnancy_id"], "Snapshot visit/pregnancy link is invalid")
            require(snap["patient_id"] == self._pregnancies[snap["pregnancy_id"]]["patient_id"], "Snapshot patient link is invalid")
        run_visits = {}
        for prediction in self._predictions.values():
            visit = self._visits.get(prediction["visit_id"])
            snap = self._snapshots.get(prediction["feature_snapshot_id"])
            require(visit is not None and snap is not None, "Prediction refers to an unknown visit or snapshot")
            require(visit["pregnancy_id"] == prediction["pregnancy_id"] == snap["pregnancy_id"] and snap["visit_id"] == visit["visit_id"], "Prediction relationship is inconsistent")
            run = prediction["prediction_run_id"]
            require(bool(run.strip()), "Prediction run identifier is empty")
            require(run not in run_visits or run_visits[run] == prediction["visit_id"], "Prediction run spans multiple visits")
            run_visits[run] = prediction["visit_id"]
            self._runs[prediction["visit_id"]][run].append(prediction)
        for row in tables["shap_top5"]:
            prediction = self._predictions.get(row["prediction_id"])
            require(prediction is not None, "Driver refers to an unknown prediction")
            require(row["feature_snapshot_id"] == prediction["feature_snapshot_id"] and row["outcome_name"] == prediction["outcome_name"], "Driver prediction/outcome/snapshot link is invalid")
            self._drivers[row["prediction_id"]].append(row)
        for row in observations.values():
            visit = self._visits.get(row["visit_id"])
            require(visit is not None and visit["pregnancy_id"] == row["pregnancy_id"], "Observation pregnancy/visit link is invalid")
            require(row["observation_code"] in MEASUREMENT_TYPES, "Unknown observation code")
        for (snapshot_id, feature), row in self._sources.items():
            require(snapshot_id in self._snapshots and feature in MEASUREMENT_TYPES, "Unknown provenance snapshot or feature")
            if row["observation_id"]:
                obs = observations.get(row["observation_id"])
                require(obs is not None, "Provenance refers to an unknown observation")
                require(obs["pregnancy_id"] == self._snapshots[snapshot_id]["pregnancy_id"] and obs["observation_code"] == feature, "Provenance observation relationship is invalid")

    @staticmethod
    def _parse_observation(row: dict) -> dict:
        observation = dict(row)
        for field in ("ordered_at", "measured_at", "available_at"):
            observation[field] = timestamp(row[field])
        require(observation["ordered_at"] <= observation["measured_at"] <= observation["available_at"], "Observation timestamps are out of order")
        numeric = number(row["value_numeric"]) if row["value_numeric"] else None
        text = row["value_text"] or None
        require(not (numeric is not None and text is not None), "Observation has both numeric and text values")
        value = numeric if numeric is not None else text
        require((value is None) == bool(row["missing_reason"]), "Observation missingness contradicts its value")
        if value is not None:
            require((MEASUREMENT_TYPES[row["observation_code"]] == "float") == (numeric is not None), "Observation value has the wrong type")
        observation["value"] = value
        return observation

    def list_pregnancy_ids(self) -> tuple[str, ...]:
        """Browse only the already-loaded baseline table; never training labels."""
        return tuple(sorted(self._pregnancies))

    def list_visits(self, pregnancy_id: str) -> tuple[VisitOption, ...]:
        """Expose visit/run metadata without selecting a run on the caller's behalf."""
        require(pregnancy_id in self._pregnancies, "Unknown pregnancy")
        visits = []
        for raw in self._visits.values():
            if raw['pregnancy_id'] != pregnancy_id:
                continue
            visit = parse_fields(raw, VISIT_TYPES)
            runs = []
            for run_id, rows in self._runs.get(visit['visit_id'], {}).items():
                for field in ('prediction_timestamp', 'model_version'):
                    require(len({r[field] for r in rows}) == 1, "Inconsistent run metadata")
                runs.append(PredictionRunOption(prediction_run_id=run_id,
                    prediction_timestamp=timestamp(rows[0]['prediction_timestamp']),
                    model_version=rows[0]['model_version']))
            visits.append(VisitOption(pregnancy_id=pregnancy_id, visit_id=visit['visit_id'],
                visit_started_at=visit['visit_started_at'], gestational_age_weeks=visit['gestational_age_weeks'],
                runs=tuple(sorted(runs, key=lambda r: (r.prediction_timestamp, r.prediction_run_id)))))
        return tuple(sorted(visits, key=lambda v: (v.gestational_age_weeks, v.visit_started_at, v.visit_id)))

    def get_explanation_context(self, visit_id: str, prediction_run_id: str | None = None) -> ExplanationContext:
        if visit_id not in self._visits:
            raise UnknownVisitError("Unknown prenatal visit")
        runs = self._runs.get(visit_id, {})
        if prediction_run_id is None:
            if len(runs) > 1:
                raise AmbiguousPredictionRunError("Multiple prediction runs exist; supply prediction_run_id")
            if not runs:
                raise PredictionRunNotFoundError("No prediction run exists for this visit")
            prediction_run_id = next(iter(runs))
        if prediction_run_id not in runs:
            raise PredictionRunNotFoundError("Requested prediction run does not belong to this visit")
        try:
            return self._build_context(visit_id, prediction_run_id, runs[prediction_run_id])
        except RepositoryError:
            raise
        except (ValidationError, ValueError, KeyError, TypeError):
            raise InvalidDataError("Malformed explanation evidence") from None

    def _build_context(self, visit_id: str, run_id: str, rows: list[dict]) -> ExplanationContext:
        require(len(rows) == 4 and {r["outcome_name"] for r in rows} == set(OUTCOMES), "Prediction run must contain exactly four distinct outcomes")
        for field in ("feature_snapshot_id", "model_version", "preprocessing_version", "calibration_version", "threshold_config_version", "explanation_source", "prediction_timestamp"):
            require(len({r[field] for r in rows}) == 1, "Prediction run has inconsistent snapshot or version metadata")
        snapshot = parse_fields(self._snapshots[rows[0]["feature_snapshot_id"]], SNAPSHOT_TYPES)
        visit = parse_fields(self._visits[visit_id], VISIT_TYPES)
        pregnancy = parse_fields(self._pregnancies[visit["pregnancy_id"]], PREGNANCY_TYPES)
        validate_snapshot_links(snapshot, pregnancy, visit)
        predictions = tuple(self._parse_prediction(row, snapshot) for row in sorted(rows, key=lambda r: OUTCOMES.index(r["outcome_name"])))
        provenance = validate_provenance(
            snapshot, self._sources, self._observations, self._observation_history, self._max_age,
        )
        missing_sources = tuple(p.feature_name for p in provenance if p.provenance_status == "missing_record")
        if missing_sources and self._policy == "reject":
            raise IncompleteProvenanceError("Missing measurement provenance; explicit flag policy is required for inspection")
        context = ExplanationContext(
            patient_id=pregnancy["patient_id"], pregnancy_id=pregnancy["pregnancy_id"],
            visit_id=visit_id, prediction_run_id=run_id,
            feature_snapshot_id=snapshot["feature_snapshot_id"], feature_schema_version=snapshot["feature_schema_version"],
            feature_cutoff_at=visit["feature_cutoff_at"], gestational_age_days=visit["gestational_age_days"],
            gestational_age_weeks=visit["gestational_age_weeks"],
            pregnancy=PregnancyEvidence(**{k: pregnancy[k] for k in ("patient_id", "pregnancy_id", "baseline_recorded_at", "pregnancy_start_date")}, values=feature_values(pregnancy)),
            visit=VisitEvidence(**{k: visit[k] for k in ("visit_id", "pregnancy_id", "visit_started_at", "feature_cutoff_at", "gestational_age_days", "gestational_age_weeks")}, values=feature_values(visit, METADATA_FIELDS | {"gestational_age_days", "gestational_age_weeks"})),
            feature_values=feature_values(snapshot), predictions=predictions, observation_provenance=provenance,
            completeness=Completeness(
                status="incomplete_provenance" if missing_sources else "complete",
                expected_provenance_records=len(MEASUREMENT_TYPES), present_provenance_records=len(provenance) - len(missing_sources),
                missing_provenance_features=missing_sources,
                missing_measurement_features=tuple(name for name in MEASUREMENT_TYPES if snapshot[name] is None),
                missing_snapshot_features=tuple(name for name, value in snapshot.items() if value is None),
                imputed_driver_features=tuple(sorted({d.feature_name for p in predictions for d in p.top_5_shap if d.used_mock_imputation})),
                policy=self._policy,
            ),
        )
        return context

    def _parse_prediction(self, row: dict, snapshot: dict) -> OutcomePrediction:
        values = {k: (v if v != "" else None) for k, v in row.items()}
        input_json = values.pop("model_input_features_json")
        inputs = json.loads(input_json) if input_json is not None else []
        require(isinstance(inputs, list) and all(isinstance(k, str) and k in SNAPSHOT_TYPES and k not in METADATA_FIELDS for k in inputs), "Invalid model input feature list")
        values["model_input_features"] = tuple(inputs)
        values["gestational_age_days"] = parse_value(row["gestational_age_days"], "integer")
        values["is_synthetic"] = boolean(row["is_synthetic"])
        drivers = []
        for raw in self._drivers.get(row["prediction_id"], []):
            require(raw["feature_name"] in SNAPSHOT_TYPES and raw["feature_name"] not in METADATA_FIELDS, "Unknown or prohibited driver feature")
            d = dict(raw)
            d["rank"] = parse_value(raw["rank"], "integer")
            d["feature_value"] = parse_value(raw["feature_value"], SNAPSHOT_TYPES[raw["feature_name"]])
            d["used_mock_imputation"] = boolean(raw["used_mock_imputation"])
            d["is_synthetic"] = boolean(raw["is_synthetic"])
            drivers.append(SuppliedSHAPContribution.model_validate(d))
        values["top_5_shap"] = tuple(sorted(drivers, key=lambda d: d.rank))
        prediction = validate_prediction(values)
        validate_masking(prediction, snapshot)
        validate_shap_grounding(prediction, snapshot)
        return prediction

