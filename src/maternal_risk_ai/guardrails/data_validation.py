"""CSV shape, referential, temporal, and provenance guardrails.

Field allowlists are pinned to the supplied dictionary v1. Unknown columns fail
closed; the dictionary itself is not loaded as executable serving configuration.
No outcome/label/scenario tables are read by this module.
"""
from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from maternal_risk_ai.data_access.repository import InvalidDataError
from maternal_risk_ai.schemas.explanation_context import FeatureValue, ObservationProvenance

PREGNANCY_TYPES = {'patient_id': 'string',
 'pregnancy_id': 'string',
 'baseline_recorded_at': 'timestamp',
 'pregnancy_start_date': 'date',
 'maternal_age_years': 'float',
 'height_cm': 'float',
 'prepregnancy_weight_kg': 'float',
 'prepregnancy_bmi': 'float',
 'race': 'string',
 'ethnicity': 'string',
 'insurance_type': 'enum',
 'smoking_status_baseline': 'enum',
 'assisted_reproduction': 'nullable boolean',
 'chronic_hypertension': 'nullable boolean',
 'pregestational_diabetes': 'nullable boolean',
 'prediabetes_history': 'nullable boolean',
 'pcos_history': 'nullable boolean',
 'chronic_kidney_disease': 'nullable boolean',
 'autoimmune_disease': 'nullable boolean',
 'family_history_diabetes': 'nullable boolean',
 'family_history_preeclampsia': 'nullable boolean',
 'prior_bariatric_surgery': 'nullable boolean',
 'prior_gdm': 'nullable boolean',
 'prior_preeclampsia': 'nullable boolean',
 'prior_cesarean': 'nullable boolean',
 'prior_macrosomic_infant': 'nullable boolean',
 'prior_preterm_delivery': 'nullable boolean',
 'prior_stillbirth': 'nullable boolean',
 'gravidity': 'integer',
 'parity': 'integer',
 'fetus_count': 'integer'}

VISIT_TYPES = {'visit_id': 'string',
 'pregnancy_id': 'string',
 'visit_started_at': 'timestamp',
 'feature_cutoff_at': 'timestamp',
 'gestational_age_days': 'integer',
 'gestational_age_weeks': 'float',
 'current_weight_kg': 'float',
 'gestational_weight_gain_kg': 'float',
 'current_bmi': 'float',
 'systolic_bp_mm_hg': 'float',
 'diastolic_bp_mm_hg': 'float',
 'mean_arterial_pressure_mm_hg': 'float',
 'heart_rate_bpm': 'float',
 'smoking_status_current': 'enum',
 'gdm_known': 'nullable boolean',
 'preeclampsia_known': 'nullable boolean',
 'gestational_hypertension_known': 'nullable boolean',
 'insulin_active': 'nullable boolean',
 'antihypertensive_active': 'nullable boolean',
 'low_dose_aspirin_active': 'nullable boolean',
 'nutrition_counseling_received': 'nullable boolean',
 'planned_cesarean_current': 'nullable boolean'}

MEASUREMENT_TYPES = {'glucose_challenge_50g_1h': 'float',
 'ogtt_fasting': 'float',
 'ogtt_1h': 'float',
 'ogtt_2h': 'float',
 'ogtt_3h': 'float',
 'hba1c': 'float',
 'fasting_glucose': 'float',
 'platelet_count': 'float',
 'serum_creatinine': 'float',
 'ast': 'float',
 'alt': 'float',
 'urine_protein_creatinine_ratio': 'float',
 'hemoglobin': 'float',
 'estimated_fetal_weight_g': 'float',
 'estimated_fetal_weight_percentile': 'float',
 'abdominal_circumference_percentile': 'float',
 'amniotic_fluid_index_cm': 'float',
 'fetal_presentation': 'enum',
 'placental_location': 'enum'}

DERIVED_TYPES = {'systolic_bp_change_mm_hg': 'float',
 'diastolic_bp_change_mm_hg': 'float',
 'systolic_bp_slope_mm_hg_per_week': 'float',
 'max_systolic_bp_to_date_mm_hg': 'float',
 'weight_change_since_prior_kg': 'float',
 'weight_gain_rate_kg_per_week': 'float',
 'efw_percentile_change': 'float',
 'prenatal_visits_to_date': 'float',
 'days_since_previous_visit': 'float',
 'latest_glucose_value_mg_dl': 'float',
 'glucose_test_type': 'enum',
 'days_since_latest_glucose': 'float',
 'days_since_latest_platelet_count': 'float',
 'days_since_latest_creatinine': 'float',
 'days_since_latest_urine_protein': 'float',
 'days_since_latest_ultrasound': 'float',
 'feature_snapshot_id': 'string',
 'feature_schema_version': 'string'}

SNAPSHOT_TYPES = PREGNANCY_TYPES | VISIT_TYPES | MEASUREMENT_TYPES | DERIVED_TYPES
METADATA_FIELDS = frozenset({
    "patient_id", "pregnancy_id", "visit_id", "feature_snapshot_id",
    "baseline_recorded_at", "pregnancy_start_date", "visit_started_at",
    "feature_cutoff_at", "feature_schema_version",
})
ULTRASOUND_FIELDS = frozenset({
    "estimated_fetal_weight_g", "estimated_fetal_weight_percentile",
    "abdominal_circumference_percentile", "amniotic_fluid_index_cm",
    "fetal_presentation", "placental_location",
})


def require(condition: bool, message: str) -> None:
    """Raise a domain error without embedding row values or identifiers."""
    if not condition:
        raise InvalidDataError(message)


def read_csv(path: Path, expected_columns: Iterable[str]) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            names = reader.fieldnames or []
            require(len(names) == len(set(names)), f"Duplicate CSV columns in {path.name}")
            require(set(names) == set(expected_columns), f"Unexpected CSV schema in {path.name}")
            rows = list(reader)
            require(all(None not in r and all(v is not None for v in r.values()) for r in rows),
                    f"Malformed CSV row in {path.name}")
            return rows
    except (OSError, UnicodeError, csv.Error):
        raise InvalidDataError(f"Cannot read required evidence table {path.name}") from None


def unique_index(rows: Iterable[dict[str, str]], keys: tuple[str, ...], table: str) -> dict:
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        require(all(part.strip() for part in key), f"Empty key in {table}")
        require(key not in result, f"Duplicate key in {table}")
        result[key] = row
    return result


def timestamp(value: str) -> datetime:
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        require(result.tzinfo is not None and result.utcoffset() is not None,
                "Evidence timestamp must include timezone")
        return result
    except (ValueError, TypeError):
        raise InvalidDataError("Malformed or timezone-naive evidence timestamp") from None


def boolean(value: str) -> bool:
    require(value in {"0", "1", "True", "False"}, "Malformed boolean field")
    return value in {"1", "True"}


def number(value: str) -> Decimal:
    try:
        result = Decimal(value)
        require(result.is_finite(), "Nonfinite numeric evidence")
        return result
    except InvalidOperation:
        raise InvalidDataError("Malformed numeric evidence") from None


def parse_value(value: str, datatype: str) -> Any:
    if value == "":
        return None
    if "boolean" in datatype:
        return boolean(value)
    if "integer" in datatype:
        result = number(value)
        require(result == result.to_integral_value(), "Expected an integer field")
        return int(result)
    if "float" in datatype:
        return number(value)
    if datatype == "timestamp":
        return timestamp(value)
    if datatype == "date":
        try:
            return date.fromisoformat(value)
        except ValueError:
            raise InvalidDataError("Malformed date field") from None
    return value


def parse_fields(row: Mapping[str, str], types: Mapping[str, str]) -> dict[str, Any]:
    return {name: parse_value(row[name], kind) for name, kind in types.items()}


def feature_values(values: Mapping[str, Any], excluded: Iterable[str] = METADATA_FIELDS) -> tuple[FeatureValue, ...]:
    exclusions = set(excluded)
    return tuple(FeatureValue(name=k, value=v) for k, v in values.items() if k not in exclusions)


def validate_snapshot_links(snapshot: dict, pregnancy: dict, visit: dict) -> None:
    for reference in (pregnancy, visit):
        require(all(snapshot[k] == value for k, value in reference.items()),
                "Snapshot contradicts linked pregnancy or visit")
    require(pregnancy["baseline_recorded_at"] <= visit["feature_cutoff_at"],
            "Baseline is later than feature cutoff")
    require(visit["visit_started_at"] <= visit["feature_cutoff_at"],
            "Visit starts after feature cutoff")
    require(pregnancy["pregnancy_start_date"] <= visit["visit_started_at"].date(),
            "Pregnancy start is later than visit")


def validate_available_observation(observation: dict, cutoff: datetime) -> None:
    require(observation["ordered_at"] <= observation["measured_at"] <= observation["available_at"],
            "Observation timestamps are out of order")
    require(observation["available_at"] <= cutoff, "Observation is unavailable at feature cutoff")


def validate_provenance(
    snapshot: Mapping[str, Any],
    sources: Mapping[tuple[str, str], Mapping[str, str]],
    observations: Mapping[str, Mapping[str, Any]],
    observation_history: Mapping[tuple[str, str], list[dict]],
    max_age_days: Mapping[str, int],
) -> tuple[ObservationProvenance, ...]:
    """Validate raw measurement lineage without creating missing audit records.

    Missing rows are returned explicitly for caller policy enforcement. A mismatch,
    future observation, or unverified measurement always raises InvalidDataError.
    """
    result = []
    cutoff = snapshot["feature_cutoff_at"]
    for name in MEASUREMENT_TYPES:
        # Cross-check even when the audit row is missing. Never reconstruct or
        # claim a missing source record exists, and never expose future rows.
        max_age = max_age_days["ultrasound" if name in ULTRASOUND_FIELDS else "lab"]
        candidates = [o for o in observation_history.get((snapshot["pregnancy_id"], name), [])
                      if o["available_at"] <= cutoff and o["value"] is not None
                      and (cutoff - o["measured_at"]).total_seconds() / 86400 <= max_age]
        latest = max(candidates, key=lambda o: o["measured_at"]) if candidates else None
        if latest:
            require(sum(o["measured_at"] == latest["measured_at"] for o in candidates) == 1, "Ambiguous latest observation")
        require(snapshot[name] == (latest["value"] if latest else None), "Snapshot measurement is not the latest available value at cutoff")
        source = sources.get((snapshot["feature_snapshot_id"], name))
        if source is None:
            result.append(ObservationProvenance(feature_name=name, provenance_status="missing_record", measurement_missing=snapshot[name] is None))
            continue
        if source["observation_id"]:
            observation = observations[source["observation_id"]]
            validate_available_observation(observation, cutoff)
            require(latest is not None and latest["observation_id"] == observation["observation_id"], "Provenance does not reference the selected as-of observation")
            require(timestamp(source["measured_at"]) == observation["measured_at"] and timestamp(source["available_at"]) == observation["available_at"], "Provenance timestamps contradict source observation")
            require(source["missing_reason"] == "", "Available provenance has a missingness reason")
            result.append(ObservationProvenance(
                feature_name=name, provenance_status="present", measurement_missing=False,
                observation_id=observation["observation_id"], measured_at=observation["measured_at"],
                available_at=observation["available_at"], unit=observation["unit"],
            ))
        else:
            require(snapshot[name] is None and not source["measured_at"] and not source["available_at"], "Missing observation provenance contradicts measurement")
            require(source["missing_reason"] in {"not_ordered", "pending", "unavailable"}, "Missing observation requires an explicit known reason")
            result.append(ObservationProvenance(feature_name=name, provenance_status="present", measurement_missing=True, missing_reason=source["missing_reason"]))
    return tuple(result)
