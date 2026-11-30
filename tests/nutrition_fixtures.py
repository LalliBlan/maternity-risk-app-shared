"""Artificial approvals ONLY in temporary test exports, never the shipped KB."""
from datetime import datetime, timezone
from pathlib import Path

from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository, content_digest
from maternal_risk_ai.schemas.nutrition import (
    ClinicalReviewer, NutritionApproval, NutritionKnowledgeBase, NutritionSource,
)

ROOT = Path(__file__).resolve().parents[1]
KB_PATH = ROOT / "data/knowledge/nutrition.json"
NOW = datetime(2026, 11, 19, tzinfo=timezone.utc)


def approve_for_test(source: NutritionSource) -> NutritionSource:
    """This is not evidence of clinical review or citation verification."""
    material = source.model_dump()
    material["recommendations"] = [r.model_dump() | {"applicable_contexts": ("predicted_risk", "already_diagnosed")} for r in source.recommendations]
    material["citations"] = [c.model_dump() | {"verification_status": "verified"} for c in source.citations]
    material["approval"] = NutritionApproval().model_dump()
    updated = NutritionSource.model_validate(material)
    approval = NutritionApproval(
        status="approved", scope="test_only",
        reviewers=tuple(ClinicalReviewer(reviewer_id=f"TEST_ONLY_{role}", role=role) for role in ("obstetric", "dietitian", "patient_safety", "governance")),
        approved_at=datetime(2026, 11, 18, tzinfo=timezone.utc),
        review_due_at=datetime(2026, 12, 18, tzinfo=timezone.utc),
        reviewed_content_sha256=content_digest(updated),
        permitted_recommendation_ids=tuple(r.recommendation_id for r in updated.recommendations),
        applicability_reviewed=True,
    )
    return NutritionSource.model_validate(updated.model_dump() | {"approval": approval.model_dump()})


def write_test_kb(path: Path, sources, *, scope="test_only", clock=lambda: NOW):
    kb = NutritionKnowledgeBase(schema_version=1, knowledge_base_version="TEST_ONLY_KB", ingestion_date=NOW.date(), sources=tuple(sources))
    path.write_text(kb.model_dump_json())
    return NutritionRepository(path, source_root=ROOT, approval_scope=scope, clock=clock)
