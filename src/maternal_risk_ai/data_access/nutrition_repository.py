"""Read-only, versioned nutrition references with explicit approval enforcement."""
from copy import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Callable

from pydantic import ValidationError

from maternal_risk_ai.data_access.repository import RepositoryError
from maternal_risk_ai.guardrails.data_validation import SNAPSHOT_TYPES, METADATA_FIELDS
from maternal_risk_ai.schemas.nutrition import ApprovalScope, NutritionKnowledgeBase, NutritionSource


class NutritionKnowledgeError(RepositoryError):
    """Invalid knowledge-base structure or source integrity; no clinical text in errors."""


def content_digest(source: NutritionSource) -> str:
    """Bind approval to the exact text, citations, restrictions, and applicability."""
    material = source.model_dump(mode="json", exclude={"approval"})
    return hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class NutritionRepository:
    def __init__(
        self, path: str | Path, *, source_root: str | Path,
        approval_scope: ApprovalScope = "clinical",
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if approval_scope not in {"clinical", "test_only"}:
            raise NutritionKnowledgeError("Unknown approval scope")
        self.source_policy = 'strict'
        self.source_root = Path(source_root).resolve()
        self.demo_manifest_path = self.source_root / 'data/knowledge/nutrition_demo_manifest.json'
        self.approval_scope = approval_scope
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        try:
            self._kb = NutritionKnowledgeBase.model_validate_json(Path(path).read_text(encoding="utf-8"))
            root = Path(source_root).resolve()
            for source in self._kb.sources:
                target = (root / source.source_path).resolve()
                if not target.is_relative_to(root / "docs") or target.suffix != ".docx":
                    raise NutritionKnowledgeError("Invalid nutrition source path")
                if hashlib.sha256(target.read_bytes()).hexdigest() != source.source_sha256:
                    raise NutritionKnowledgeError("Nutrition source checksum mismatch")
                for rec in source.recommendations:
                    if any(r.feature_name not in SNAPSHOT_TYPES or r.feature_name in METADATA_FIELDS
                           or "boolean" not in SNAPSHOT_TYPES[r.feature_name] for r in rec.feature_requirements):
                        raise NutritionKnowledgeError("Unknown applicability feature")
        except (OSError, ValidationError, ValueError) as exc:
            if isinstance(exc, NutritionKnowledgeError):
                raise
            raise NutritionKnowledgeError("Invalid nutrition knowledge base") from None

    def with_source_policy(self, settings):
        from maternal_risk_ai.config.settings import Settings
        config = Settings.model_validate(settings.model_dump())
        result = copy(self)
        result.source_policy = config.nutrition_source_policy
        return result

    def demo_permissions(self, source):
        from maternal_risk_ai.data_access.nutrition_demo import exercise_permissions
        return exercise_permissions(source, self.source_root, self.demo_manifest_path)

    @property
    def version(self) -> str:
        return self._kb.knowledge_base_version

    def select(self, diagnosis: str, source_version: str | None = None) -> tuple[NutritionSource | None, str | None]:
        matches = [s for s in self._kb.sources if s.diagnosis == diagnosis and (source_version is None or s.source_version == source_version)]
        if not matches:
            return None, "missing_reference"
        if len(matches) != 1:
            return None, "ambiguous_reference"
        source = matches[0]
        return source, self.approval_failure(source)

    def approval_failure(self, source: NutritionSource) -> str | None:
        if self.source_policy == 'demo':
            return None if self.demo_permissions(source) is not None else 'demo_evidence_unavailable'
        approval = source.approval
        if approval.status != "approved" or approval.scope != self.approval_scope:
            return "unapproved_reference"
        now = self._clock()
        if now.tzinfo is None:
            raise NutritionKnowledgeError("Approval clock must be timezone aware")
        if now < approval.approved_at:
            return "approval_not_yet_valid"
        if now >= approval.review_due_at:
            return "approval_expired"
        if approval.reviewed_content_sha256 != content_digest(source):
            return "approval_content_mismatch"
        permitted = set(approval.permitted_recommendation_ids)
        citation_ids = {c for rec in source.recommendations if rec.recommendation_id in permitted for c in rec.citation_ids}
        if any(c.verification_status != "verified" for c in source.citations if c.citation_id in citation_ids):
            return "unverified_citations"
        return None
