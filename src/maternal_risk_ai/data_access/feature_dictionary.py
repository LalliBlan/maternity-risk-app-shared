"""Read only feature definitions, never patient tables, labels, or outcome metadata."""
from pathlib import Path
from types import MappingProxyType

from maternal_risk_ai.data_access.repository import InvalidDataError
from maternal_risk_ai.guardrails.data_validation import SNAPSHOT_TYPES, METADATA_FIELDS, read_csv, require
from maternal_risk_ai.schemas.prediction import FrozenRecord


class FeatureDefinition(FrozenRecord):
    feature_name: str
    definition: str
    unit: str
    data_type: str


class FeatureDictionary:
    def __init__(self, path: str | Path) -> None:
        rows = read_csv(Path(path), (
            "2", "Table / entity", "Field / code", "Data type", "Unit", "Definition",
            "Domain / synthetic envelope", "Timing / availability", "Missingness",
            "Model role", "Derivation / leakage rule",
        ))
        definitions = {}
        for row in rows:
            if row["Table / entity"] not in {"pregnancies", "prenatal_visits", "observation codes", "feature_snapshot"}:
                continue
            name = row["Field / code"]
            if name in METADATA_FIELDS:
                continue
            require(name in SNAPSHOT_TYPES and name not in definitions, "Invalid or duplicate feature definition")
            require(bool(row["Definition"].strip()), "Missing feature definition")
            definitions[name] = FeatureDefinition(
                feature_name=name, definition=row["Definition"], unit=row["Unit"], data_type=row["Data type"],
            )
        self._definitions = MappingProxyType(definitions)

    def get(self, feature_name: str) -> FeatureDefinition:
        try:
            return self._definitions[feature_name]
        except KeyError:
            raise InvalidDataError("Feature definition unavailable") from None
