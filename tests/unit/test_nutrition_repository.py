"""Source provenance, approval gates, explicit routing and applicability."""
from datetime import datetime, timezone
import hashlib
import json
import runpy

import pytest

from nutrition_fixtures import KB_PATH, NOW, ROOT, approve_for_test, write_test_kb
from maternal_risk_ai.data_access.nutrition_repository import NutritionKnowledgeError, NutritionRepository, content_digest
from maternal_risk_ai.schemas.nutrition import NutritionKnowledgeBase, NutritionRequest, NutritionRoutingPolicy, NutritionSource
from maternal_risk_ai.services.nutrition_routing import route_nutrition


def sources():
    return NutritionKnowledgeBase.model_validate_json(KB_PATH.read_text()).sources


def test_import_is_reproducible_and_all_sources_unapproved():
    importer = runpy.run_path(str(ROOT / "scripts/import_nutrition_sources.py"))
    imported = importer["import_sources"](ROOT)
    assert imported == NutritionKnowledgeBase.model_validate_json(KB_PATH.read_text())
    assert len(imported.sources) == 4
    assert sum(len(s.recommendations) for s in imported.sources) == 17
    for source in imported.sources:
        assert source.approval.status == "unapproved"
        assert source.source_version == "v0.1"
        assert hashlib.sha256((ROOT / source.source_path).read_bytes()).hexdigest() == source.source_sha256
        assert all(not r.applicable_contexts for r in source.recommendations)
        assert all(c.verification_status == "unverified" for c in source.citations)


def test_missing_reference_and_test_scope_cannot_be_used_clinically(tmp_path):
    source = approve_for_test(sources()[0])
    kb = write_test_kb(tmp_path / "kb.json", [source], scope="clinical")
    assert kb.select(source.diagnosis)[1] == "unapproved_reference"
    assert kb.select("preeclampsia") == (None, "missing_reference")


@pytest.mark.parametrize("failure", ["expired", "future", "revoked", "content", "citation"])
def test_approval_checks(tmp_path, failure):
    source = approve_for_test(sources()[0])
    data = source.model_dump(mode="json")
    expected = {
        "expired": "approval_expired", "future": "approval_not_yet_valid", "revoked": "unapproved_reference",
        "content": "approval_content_mismatch", "citation": "unverified_citations",
    }[failure]
    if failure == "expired":
        data["approval"]["approved_at"] = "2026-10-01T00:00:00Z"
        data["approval"]["review_due_at"] = "2026-11-18T00:00:00Z"
    elif failure == "future": data["approval"]["approved_at"] = "2026-11-20T00:00:00Z"
    elif failure == "revoked": data["approval"]["status"] = "revoked"
    elif failure == "content": data["recommendations"][0]["text"] = "Altered text"
    else:
        data["citations"][0]["verification_status"] = "unverified"
        data["approval"]["reviewed_content_sha256"] = content_digest(NutritionSource.model_validate(data))
    source = NutritionSource.model_validate(data)
    kb = write_test_kb(tmp_path / "kb.json", [source])
    assert kb.select(source.diagnosis)[1] == expected


@pytest.mark.parametrize("corruption", ["hash", "citation", "duplicate", "approval", "path"])
def test_malformed_kb_is_rejected(tmp_path, corruption):
    data = json.loads(KB_PATH.read_text())
    if corruption == "hash": data["sources"][0]["source_sha256"] = "0" * 64
    elif corruption == "citation": data["sources"][0]["recommendations"][0]["citation_ids"] = ["missing-citation"]
    elif corruption == "duplicate": data["sources"].append(data["sources"][0])
    elif corruption == "approval": data["sources"][0]["approval"]["status"] = "approved"
    else: data["sources"][0]["source_path"] = "../../unapproved.docx"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(NutritionKnowledgeError):
        NutritionRepository(path, source_root=ROOT)


def test_ambiguous_versions_require_configuration(tmp_path, repository):
    source = approve_for_test(sources()[0])
    second = source.model_copy(update={"source_version": "v0.2", "approval": source.approval.model_copy(update={"status": "unapproved"})})
    kb = write_test_kb(tmp_path / "kb.json", [source, second])
    request = NutritionRequest(visit_id="PG00001_V05", selected_diagnosis="gdm")
    context = repository.get_explanation_context(request.visit_id)
    assert route_nutrition(request, context, kb, NutritionRoutingPolicy()).abstention_reason == "ambiguous_reference"
    policy = NutritionRoutingPolicy(source_versions=({"diagnosis": "gdm", "source_version": "v0.1"},))
    assert route_nutrition(request, context, kb, policy).abstention_reason is None


def test_highest_risk_policy_is_not_implemented(tmp_path, repository):
    kb = write_test_kb(tmp_path / "kb.json", [approve_for_test(s) for s in sources()])
    request = NutritionRequest(visit_id="PG00001_V05", selected_diagnosis="gdm")
    route = route_nutrition(request, repository.get_explanation_context(request.visit_id), kb, NutritionRoutingPolicy(mode="highest_risk_eligible"))
    assert route.abstention_reason == "routing_policy_not_enabled" and not route.recommendations


def test_applicability_and_permissions_are_explicit(tmp_path, repository):
    source = approve_for_test(sources()[0])
    data = source.model_dump()
    # Artificial test rule: only the first recommendation is permitted and it
    # requires a known true insulin flag. No clinical rule is added to shipped KB.
    data["recommendations"][0]["feature_requirements"] = [{
        "feature_name": "insulin_active", "expected_value": True,
        "restriction_id": source.review_conditions[2].restriction_id,
    }]
    data["approval"]["permitted_recommendation_ids"] = (source.recommendations[0].recommendation_id,)
    data["approval"]["reviewed_content_sha256"] = content_digest(NutritionSource.model_validate(data))
    kb = write_test_kb(tmp_path / "kb.json", [NutritionSource.model_validate(data)])
    request = NutritionRequest(visit_id="PG00001_V05", selected_diagnosis="gdm")
    route = route_nutrition(request, repository.get_explanation_context(request.visit_id), kb, NutritionRoutingPolicy())
    assert route.abstention_reason == "no_applicable_recommendation"
    assert any(w.startswith("applicability_condition_unmet_or_unknown:") for w in route.warnings)
    assert route.review_conditions == source.review_conditions


def test_diagnosed_status_requires_its_own_applicability(tmp_path, repository, source_tables):
    source = approve_for_test(sources()[0])
    data = source.model_dump()
    for r in data["recommendations"]: r["applicable_contexts"] = ("predicted_risk",)
    data["approval"]["reviewed_content_sha256"] = content_digest(NutritionSource.model_validate(data))
    kb = write_test_kb(tmp_path / "kb.json", [NutritionSource.model_validate(data)])
    row = next(r for r in source_tables["predictions"] if r["outcome_name"] == "gdm" and r["prediction_status"] == "already_diagnosed")
    request = NutritionRequest(visit_id=row["visit_id"], selected_diagnosis="gdm")
    route = route_nutrition(request, repository.get_explanation_context(request.visit_id), kb, NutritionRoutingPolicy())
    assert route.clinical_context == "already_diagnosed"
    assert route.abstention_reason == "no_applicable_recommendation"


def test_unknown_applicability_cannot_be_assumed_false(tmp_path, repository):
    source = approve_for_test(sources()[0])
    data = source.model_dump()
    data["recommendations"][0]["feature_requirements"] = [{
        "feature_name": "autoimmune_disease", "expected_value": False,
        "restriction_id": source.review_conditions[0].restriction_id,
    }]
    data["approval"]["permitted_recommendation_ids"] = (source.recommendations[0].recommendation_id,)
    data["approval"]["reviewed_content_sha256"] = content_digest(NutritionSource.model_validate(data))
    kb = write_test_kb(tmp_path / "unknown-condition.json", [NutritionSource.model_validate(data)])
    context = repository.get_explanation_context("PG00001_V05")
    # Deliberate isolated in-memory negative fixture; original data is unchanged.
    fields = tuple(f.model_copy(update={"value": None}) if f.name == "autoimmune_disease" else f for f in context.feature_values)
    context = context.model_copy(update={"feature_values": fields})
    route = route_nutrition(NutritionRequest(visit_id=context.visit_id, selected_diagnosis="gdm"), context, kb, NutritionRoutingPolicy())
    assert route.abstention_reason == "no_applicable_recommendation"
