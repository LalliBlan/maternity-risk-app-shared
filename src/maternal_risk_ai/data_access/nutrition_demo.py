"""Exercise permissions are separate from clinical approval and external verification."""
import re
from pathlib import Path
from typing import Literal
from zipfile import ZipFile
import xml.etree.ElementTree as ET
from pydantic import Field
from maternal_risk_ai.schemas.prediction import FrozenRecord

DEMO_WARNING = 'EXERCISE ONLY — not clinically validated. Sources are clinically unapproved; citations have not been independently verified. Not personalized clinical treatment.'

class ExerciseSource(FrozenRecord):
    document_id: str
    source_version: str
    content_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    recommendation_contexts: dict[str, tuple[Literal['predicted_risk', 'already_diagnosed'], ...]]

class ExerciseManifest(FrozenRecord):
    version: Literal['nutrition-exercise-v1']
    purpose: Literal['local_synthetic_exercise_only']
    sources: tuple[ExerciseSource, ...]


def exercise_permissions(source, root: Path, manifest_path: Path):
    """Verify original passage/citation links, not the external clinical claims.

    Hashes bind this limited exercise configuration to the exact imported source.
    Every restriction remains attached; no approval or verification status changes.
    """
    from maternal_risk_ai.data_access.nutrition_repository import content_digest
    try:
        manifest = ExerciseManifest.model_validate_json(manifest_path.read_text())
        matches = [s for s in manifest.sources if (s.document_id, s.source_version) == (source.document_id, source.source_version)]
        if len(matches) != 1 or source.approval.status != 'unapproved':
            return None
        entry = matches[0]
        if entry.content_sha256 != content_digest(source):
            return None
        with ZipFile(root / source.source_path) as archive:
            xml = ET.fromstring(archive.read('word/document.xml'))
        ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        paragraphs = {f'word/document.xml:p{i}': ''.join(t.text or '' for t in p.findall('.//w:t', ns))
            for i,p in enumerate(xml.findall('.//w:body//w:p', ns), 1)}
        citations = {c.citation_id: c for c in source.citations}
        recommendations = {r.recommendation_id: r for r in source.recommendations}
        if not entry.recommendation_contexts or not set(entry.recommendation_contexts) <= set(recommendations):
            return None
        for key, contexts in entry.recommendation_contexts.items():
            rec = recommendations[key]
            if not contexts or paragraphs.get(rec.source_locator) != rec.text:
                return None
            labels = tuple(label.strip() for group in re.findall(r'\[([^]]+)\]', rec.text) for label in group.split(','))
            if tuple(f'{source.document_id}:{label}' for label in labels) != rec.citation_ids:
                return None
            for citation_id in rec.citation_ids:
                citation = citations[citation_id]
                if paragraphs.get(citation.source_locator) != citation.bibliographic_text or citation.url not in citation.bibliographic_text:
                    return None
        if any(paragraphs.get(r.source_locator) != r.text for r in source.review_conditions):
            return None
        return entry.recommendation_contexts
    except Exception:
        return None
