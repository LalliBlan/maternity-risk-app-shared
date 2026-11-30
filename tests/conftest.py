"""Existing CSV fixtures; negative tests mutate only isolated temporary copies."""
import csv
import json
from pathlib import Path

import pytest

from maternal_risk_ai.data_access.csv_repository import CsvRepository


DATA = Path(__file__).resolve().parents[1] / "data/synthetic/Maternity_Risk_GPT_200_Synthetic_Pregnancies/data"
EVIDENCE_TABLES = (
    "pregnancies", "prenatal_visits", "feature_snapshot", "predictions",
    "shap_top5", "observations", "snapshot_observation_sources",
)


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    """All default tests forbid network access, even if a key exists on the host."""
    import socket
    from agents import set_tracing_disabled

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_AGENTS_DISABLE_TRACING", "1")
    set_tracing_disabled(True)
    attempts = []

    def deny_network(*args, **kwargs):
        attempts.append(True)
        raise AssertionError("Default pytest tests must not access the network")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    yield
    assert not attempts, "A test attempted network access, even if an application caught the error"


@pytest.fixture(scope="session")
def feature_dictionary():
    from maternal_risk_ai.data_access.feature_dictionary import FeatureDictionary
    return FeatureDictionary(DATA.parent / "dictionary_source.csv")


@pytest.fixture(scope="session")
def data_dir():
    return DATA


@pytest.fixture(scope="session")
def source_tables():
    result = {}
    for name in EVIDENCE_TABLES:
        with (DATA / f"{name}.csv").open(newline="") as handle:
            result[name] = list(csv.DictReader(handle))
    return result


@pytest.fixture(scope="session")
def repository():
    return CsvRepository(DATA, provenance_policy="flag")


@pytest.fixture
def isolated_tables(source_tables):
    """Keep one existing pregnancy and all its history, including delayed labs."""
    pregnancy_id = source_tables["predictions"][0]["pregnancy_id"]
    selected = {}
    for table in ("pregnancies", "prenatal_visits", "feature_snapshot", "predictions", "observations"):
        selected[table] = [dict(r) for r in source_tables[table] if r["pregnancy_id"] == pregnancy_id]
    snapshots = {r["feature_snapshot_id"] for r in selected["feature_snapshot"]}
    predictions = {r["prediction_id"] for r in selected["predictions"]}
    selected["shap_top5"] = [dict(r) for r in source_tables["shap_top5"] if r["prediction_id"] in predictions]
    selected["snapshot_observation_sources"] = [dict(r) for r in source_tables["snapshot_observation_sources"] if r["feature_snapshot_id"] in snapshots]
    return selected


@pytest.fixture
def write_tables(tmp_path, source_tables):
    def write(tables, **kwargs):
        for table, rows in tables.items():
            with (tmp_path / f"{table}.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(source_tables[table][0]))
                writer.writeheader()
                writer.writerows(rows)
        config = json.loads((DATA / "config_used.json").read_text())
        (tmp_path / "config_used.json").write_text(json.dumps(config))
        return CsvRepository(tmp_path, **kwargs)
    return write
