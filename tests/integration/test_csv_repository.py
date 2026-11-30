"""Evidence retrieval, privacy boundaries, and corruption rejection."""
import csv
import hashlib
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from maternal_risk_ai.data_access.csv_repository import CsvRepository
from maternal_risk_ai.data_access.repository import (
    AmbiguousPredictionRunError, IncompleteProvenanceError, InvalidDataError,
    PredictionRunNotFoundError, UnknownVisitError,
)
from maternal_risk_ai.schemas.explanation_context import ExplanationContext
from maternal_risk_ai.schemas.prediction import OUTCOMES


def selected_visit(tables):
    return tables["predictions"][0]["visit_id"]


def test_scored_visit_preserves_all_model_values(repository, source_tables):
    row = source_tables["predictions"][0]
    context = repository.get_explanation_context(row["visit_id"])
    assert len(context.predictions) == 4
    assert tuple(p.outcome_name for p in context.predictions) == OUTCOMES
    originals = {r["prediction_id"]: r for r in source_tables["predictions"]}
    drivers = {(r["prediction_id"], int(r["rank"])): r for r in source_tables["shap_top5"]}
    for prediction in context.predictions:
        raw = originals[prediction.prediction_id]
        assert prediction.predicted_probability == Decimal(raw["predicted_probability"])
        assert prediction.risk_category == raw["risk_category"]
        for field in ("model_version", "preprocessing_version", "calibration_version", "threshold_config_version", "explanation_source"):
            assert getattr(prediction, field) == raw[field]
        assert prediction.base_value_logit == Decimal(raw["base_value_logit"])
        assert prediction.other_features_contribution_logit == Decimal(raw["other_features_contribution_logit"])
        for d in prediction.top_5_shap:
            assert d.shap_value == Decimal(drivers[(d.prediction_id, d.rank)]["shap_value"])
            assert d.feature_value == context.feature(d.feature_name)
            assert d.shap_scale == "log_odds"
    assert ExplanationContext.model_validate_json(context.model_dump_json()) == context
    assert context.is_synthetic and not context.clinically_validated


@pytest.mark.parametrize("status,reason", [("already_diagnosed", "already_diagnosed"), ("not_applicable", "pregestational_diabetes")])
def test_masking(repository, source_tables, status, reason):
    raw = next(r for r in source_tables["predictions"] if r["prediction_status"] == status)
    context = repository.get_explanation_context(raw["visit_id"])
    p = next(p for p in context.predictions if p.prediction_id == raw["prediction_id"])
    assert p.prediction_status == status and p.status_reason == reason
    assert p.predicted_probability is None and p.risk_category is None
    assert p.top_5_shap == ()
    assert any(q.prediction_status == "scored" for q in context.predictions)


def test_imputation_is_not_an_observation(repository, source_tables):
    driver = next(r for r in source_tables["shap_top5"] if r["used_mock_imputation"] == "True")
    prediction = next(r for r in source_tables["predictions"] if r["prediction_id"] == driver["prediction_id"])
    context = repository.get_explanation_context(prediction["visit_id"])
    d = next(d for p in context.predictions for d in p.top_5_shap if d.prediction_id == driver["prediction_id"] and d.feature_name == driver["feature_name"])
    assert d.used_mock_imputation and d.feature_value is None
    assert d.feature_name in context.completeness.imputed_driver_features
    assert d.feature_name in context.completeness.missing_measurement_features


def test_all_existing_scoring_visits_and_source_immutability(repository, data_dir, source_tables):
    files = tuple(data_dir.glob("*.csv"))
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    visits = {p["visit_id"] for p in source_tables["predictions"]}
    counts = Counter(repository.get_explanation_context(v).completeness.status for v in visits)
    assert counts == {"complete": 1106, "incomplete_provenance": 74}
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files} == before


def test_existing_provenance_gap_is_explicit(repository, data_dir, source_tables):
    represented = {r["feature_snapshot_id"] for r in source_tables["snapshot_observation_sources"]}
    raw = next(r for r in source_tables["predictions"] if r["feature_snapshot_id"] not in represented)
    context = repository.get_explanation_context(raw["visit_id"])
    assert context.completeness.status == "incomplete_provenance"
    assert context.completeness.present_provenance_records == 0
    assert len(context.completeness.missing_provenance_features) == 19
    assert any(p.provenance_status == "missing_record" and not p.measurement_missing for p in context.observation_provenance)
    assert all(p.observation_id is None for p in context.observation_provenance)
    with pytest.raises(IncompleteProvenanceError):
        CsvRepository(data_dir).get_explanation_context(raw["visit_id"])


def test_unknown_visit_and_run(repository, source_tables):
    with pytest.raises(UnknownVisitError):
        repository.get_explanation_context("unknown-private-identifier")
    with pytest.raises(PredictionRunNotFoundError):
        repository.get_explanation_context(selected_visit(source_tables), "unknown-run")
    early = next(v for v in source_tables["prenatal_visits"] if int(v["gestational_age_days"]) < 196)
    with pytest.raises(PredictionRunNotFoundError):
        repository.get_explanation_context(early["visit_id"])


def test_deep_immutability(repository, source_tables):
    context = repository.get_explanation_context(selected_visit(source_tables))
    with pytest.raises(ValidationError):
        context.predictions[0].predicted_probability = Decimal("0.99")
    with pytest.raises(ValidationError):
        context.feature_values[0].value = "modified"
    with pytest.raises(ValidationError):
        context.predictions[0].top_5_shap[0].shap_value = Decimal("0")
    with pytest.raises(TypeError):
        context.predictions[0] = context.predictions[1]
    assert isinstance(context.pregnancy.values, tuple)
    assert isinstance(context.observation_provenance, tuple)
    with pytest.raises(KeyError):
        context.feature("not_a_feature")


def test_no_offline_tables_opened_or_returned(monkeypatch, data_dir, source_tables):
    forbidden = {"outcome_events.csv", "training_labels.csv", "scenario_catalog.csv", "agent_inputs.jsonl", "visit_risk_summary.csv"}
    original = Path.open
    def guarded_open(self, *args, **kwargs):
        assert self.name not in forbidden
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded_open)
    context = CsvRepository(data_dir).get_explanation_context(selected_visit(source_tables))
    def keys(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield k
                yield from keys(v)
        elif isinstance(obj, (tuple, list)):
            for v in obj:
                yield from keys(v)
    assert not any(k.startswith(("target_", "mask_", "delivery_", "birthweight")) or k == "demo_scenario" for k in keys(context.model_dump()))
    assert not any(f.name.startswith(("target_", "delivery_", "birthweight")) for f in context.feature_values)


def test_multiple_runs_require_explicit_selection(isolated_tables, write_tables):
    tables = isolated_tables
    visit_id = selected_visit(tables)
    originals = [r for r in tables["predictions"] if r["visit_id"] == visit_id]
    prediction_ids = {r["prediction_id"] for r in originals}
    tables["predictions"].extend(dict(r, prediction_id=r["prediction_id"] + "_rerun", prediction_run_id="isolated-rerun") for r in originals)
    tables["shap_top5"].extend([dict(r, prediction_id=r["prediction_id"] + "_rerun") for r in tables["shap_top5"] if r["prediction_id"] in prediction_ids])
    repository = write_tables(tables)
    with pytest.raises(AmbiguousPredictionRunError):
        repository.get_explanation_context(visit_id)
    context = repository.get_explanation_context(visit_id, "isolated-rerun")
    assert {p.prediction_run_id for p in context.predictions} == {"isolated-rerun"}


@pytest.mark.parametrize("table", ["pregnancies", "prenatal_visits", "feature_snapshot", "predictions", "observations", "shap_top5", "snapshot_observation_sources"])
def test_duplicate_keys_rejected(isolated_tables, write_tables, table):
    isolated_tables[table].append(dict(isolated_tables[table][0]))
    with pytest.raises(InvalidDataError, match="Duplicate"):
        write_tables(isolated_tables)


@pytest.mark.parametrize("table,field", [
    ("prenatal_visits", "pregnancy_id"), ("feature_snapshot", "visit_id"),
    ("predictions", "feature_snapshot_id"), ("shap_top5", "prediction_id"),
    ("observations", "pregnancy_id"), ("snapshot_observation_sources", "feature_snapshot_id"),
])
def test_broken_relationships_rejected(isolated_tables, write_tables, table, field):
    isolated_tables[table][0][field] = "private-invalid-id"
    with pytest.raises(InvalidDataError) as error:
        write_tables(isolated_tables)
    assert "private-invalid-id" not in str(error.value)


@pytest.mark.parametrize("field,value", [
    ("predicted_probability", "-0.01"), ("predicted_probability", "1.01"),
    ("predicted_probability", "NaN"), ("predicted_probability", "Infinity"),
    ("predicted_probability", ""), ("risk_category", ""),
    ("risk_category", "LOW"), ("prediction_status", "unknown"),
    ("prediction_timestamp", "2000-01-01T00:00:00Z"),
    ("prediction_timestamp", "2026-01-01T00:00:00"),
    ("model_version", ""), ("model_input_features_json", '["birthweight_g"]'),
    ("model_input_features_json", "null"), ("is_synthetic", "False"),
    ("status_reason", "already_diagnosed"),
])
def test_malformed_predictions_rejected(isolated_tables, write_tables, field, value):
    visit = selected_visit(isolated_tables)
    isolated_tables["predictions"][0][field] = value
    with pytest.raises(InvalidDataError):
        write_tables(isolated_tables).get_explanation_context(visit)


@pytest.mark.parametrize("field,value", [("feature_value", "9999"), ("direction", "neutral"), ("rank", "5"), ("shap_scale", "probability"), ("used_mock_imputation", "True"), ("outcome_name", "not_an_outcome"), ("shap_value", "NaN")])
def test_malformed_shap_rejected(isolated_tables, write_tables, field, value):
    isolated_tables["shap_top5"][0][field] = value
    with pytest.raises(InvalidDataError):
        write_tables(isolated_tables).get_explanation_context(selected_visit(isolated_tables))


def test_incomplete_outcome_set_rejected(isolated_tables, write_tables):
    removed = isolated_tables["predictions"].pop(0)
    isolated_tables["shap_top5"] = [r for r in isolated_tables["shap_top5"] if r["prediction_id"] != removed["prediction_id"]]
    with pytest.raises(InvalidDataError, match="four"):
        write_tables(isolated_tables).get_explanation_context(removed["visit_id"])


def test_missing_provenance_is_not_missing_measurement(isolated_tables, write_tables):
    snap_id = isolated_tables["predictions"][0]["feature_snapshot_id"]
    source = next(r for r in isolated_tables["snapshot_observation_sources"] if r["feature_snapshot_id"] == snap_id and r["observation_id"])
    isolated_tables["snapshot_observation_sources"].remove(source)
    repository = write_tables(isolated_tables, provenance_policy="flag")
    context = repository.get_explanation_context(selected_visit(isolated_tables))
    p = next(p for p in context.observation_provenance if p.feature_name == source["feature_name"])
    assert p.provenance_status == "missing_record" and not p.measurement_missing
    assert p.feature_name not in context.completeness.missing_measurement_features


def test_future_observations_are_excluded(isolated_tables, write_tables):
    repository = write_tables(isolated_tables)
    context = repository.get_explanation_context(selected_visit(isolated_tables))
    assert all(p.available_at is None or p.available_at <= context.feature_cutoff_at for p in context.observation_provenance)
    selected_ids = {p.observation_id for p in context.observation_provenance}
    from maternal_risk_ai.guardrails.data_validation import timestamp
    future = {r["observation_id"] for r in isolated_tables["observations"] if timestamp(r["available_at"]) > context.feature_cutoff_at}
    assert future and not selected_ids.intersection(future)


def test_future_source_and_value_cannot_be_smuggled_in(isolated_tables, write_tables):
    snap_id = isolated_tables["predictions"][0]["feature_snapshot_id"]
    snapshot = next(r for r in isolated_tables["feature_snapshot"] if r["feature_snapshot_id"] == snap_id)
    source = next(r for r in isolated_tables["snapshot_observation_sources"] if r["feature_snapshot_id"] == snap_id and r["observation_id"])
    observation = next(r for r in isolated_tables["observations"] if r["observation_id"] == source["observation_id"])
    observation["available_at"] = "2099-01-01T00:00:00Z"
    source["available_at"] = observation["available_at"]
    assert snapshot[source["feature_name"]] != ""
    with pytest.raises(InvalidDataError):
        write_tables(isolated_tables, provenance_policy="flag").get_explanation_context(selected_visit(isolated_tables))


def test_future_value_blocked_even_without_provenance(isolated_tables, write_tables):
    snap_id = isolated_tables["predictions"][0]["feature_snapshot_id"]
    snapshot = next(r for r in isolated_tables["feature_snapshot"] if r["feature_snapshot_id"] == snap_id)
    field = "hemoglobin"  # Not a mock model driver: isolates temporal validation.
    snapshot[field] = "999.123"
    isolated_tables["snapshot_observation_sources"] = [r for r in isolated_tables["snapshot_observation_sources"] if (r["feature_snapshot_id"], r["feature_name"]) != (snap_id, field)]
    with pytest.raises(InvalidDataError, match="latest available"):
        write_tables(isolated_tables, provenance_policy="flag").get_explanation_context(selected_visit(isolated_tables))


def test_extra_label_column_rejected(isolated_tables, write_tables, tmp_path):
    write_tables(isolated_tables)
    path = tmp_path / "feature_snapshot.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) + ["target_gdm"])
        writer.writeheader()
        writer.writerows(dict(r, target_gdm="1") for r in rows)
    with pytest.raises(InvalidDataError, match="schema"):
        CsvRepository(tmp_path)


def test_supplied_category_not_recomputed(isolated_tables, write_tables):
    raw = isolated_tables["predictions"][0]
    raw["risk_category"] = "High" if raw["risk_category"] != "High" else "Low"
    context = write_tables(isolated_tables).get_explanation_context(raw["visit_id"])
    assert context.predictions[0].risk_category == raw["risk_category"]
    assert context.predictions[0].predicted_probability == Decimal(raw["predicted_probability"])


@pytest.mark.parametrize("corruption", ["source_timestamp", "snapshot_cutoff", "baseline_future", "wrong_snapshot_value"])
def test_temporal_and_snapshot_contradictions(isolated_tables, write_tables, corruption):
    visit = selected_visit(isolated_tables)
    snap_id = isolated_tables["predictions"][0]["feature_snapshot_id"]
    snap = next(r for r in isolated_tables["feature_snapshot"] if r["feature_snapshot_id"] == snap_id)
    if corruption == "source_timestamp":
        source = next(r for r in isolated_tables["snapshot_observation_sources"] if r["feature_snapshot_id"] == snap_id and r["observation_id"])
        source["available_at"] = "2000-01-01T00:00:00Z"
    elif corruption == "snapshot_cutoff":
        snap["feature_cutoff_at"] = "2099-01-01T00:00:00Z"
    elif corruption == "baseline_future":
        isolated_tables["pregnancies"][0]["baseline_recorded_at"] = "2099-01-01T00:00:00Z"
        snap["baseline_recorded_at"] = "2099-01-01T00:00:00Z"
    else:
        snap["maternal_age_years"] = "100"
    with pytest.raises(InvalidDataError):
        write_tables(isolated_tables).get_explanation_context(visit)


def test_exported_example_is_a_valid_existing_context(data_dir):
    example = data_dir.parents[3] / "docs/example_explanation_context.json"
    context = ExplanationContext.model_validate_json(example.read_text())
    repository = CsvRepository(data_dir, provenance_policy=context.completeness.policy)
    assert context == repository.get_explanation_context(context.visit_id, context.prediction_run_id)
