"""Import existing DOCX text as UNAPPROVED records; never overwrite an export.

Run with the project's Python, an explicit project root and a new output path.
This is an ingestion utility, not an agent tool or a clinical approval workflow.
"""
import argparse
from datetime import date, datetime
import hashlib
from pathlib import Path
import re
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from maternal_risk_ai.schemas.nutrition import (
    Citation, NutritionApproval, NutritionKnowledgeBase, NutritionRecommendation, NutritionSource, ReviewCondition,
)

SOURCE_FILES = {
    "GDM_Nutrition_Reference.docx": "gdm",
    "PREECLAMPSIA_Nutrition_Reference.docx": "preeclampsia",
    "EMERGENCY_CESAREAN_Nutrition_Reference.docx": "emergency_cesarean",
    "LGA_MACROSOMIA_Nutrition_Reference.docx": "lga_macrosomia",
}
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def paragraphs(path: Path) -> list[tuple[str, str]]:
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    return [(f"word/document.xml:p{i}", "".join(t.text or "" for t in p.findall(".//w:t", NS)))
            for i, p in enumerate(root.findall(".//w:body//w:p", NS), 1)]


def import_sources(project_root: Path) -> NutritionKnowledgeBase:
    sources = []
    for filename, diagnosis in SOURCE_FILES.items():
        path = project_root / "docs" / filename
        rows = paragraphs(path)
        text = [t for _, t in rows]
        start = {n: next(i for i, t in enumerate(text) if t.startswith(f"{n}  ")) for n in range(1, 7)}
        document_id = text[text.index("Document ID") + 1]
        citations = []
        for locator, line in rows[start[5] + 1:start[6]]:
            label = re.match(r"\[([^]]+)\]", line)
            url = re.search(r"https://\S+", line)
            if not label or not url:
                raise ValueError("Source citation format requires manual review")
            citations.append(Citation(
                citation_id=f"{document_id}:{label[1]}", original_label=label[1],
                bibliographic_text=line, url=url[0], source_locator=locator,
            ))
        recommendations = []
        section = rows[start[2] + 1:start[3]]
        if len(section) % 2:
            raise ValueError("Unpaired recommendation/evidence characterization")
        for index in range(0, len(section), 2):
            locator, line = section[index]
            evidence = section[index + 1][1]
            if not evidence.startswith("Evidence characterization:"):
                raise ValueError("Missing evidence characterization")
            refs = re.findall(r"\[([^]]+)\]", line)
            labels = tuple(s.strip() for group in refs for s in group.split(","))
            recommendations.append(NutritionRecommendation(
                recommendation_id=f"{document_id}:R{index // 2 + 1:02d}",
                text=line, evidence_characterization=evidence, source_locator=locator,
                citation_ids=tuple(f"{document_id}:{label}" for label in labels),
                # Applicability is deliberately unset until qualified review.
                applicable_contexts=(), feature_requirements=(),
            ))
        restrictions = rows[start[3] + 1:start[4]] + [r for r in rows if r[1].startswith("Agent guardrails:")]
        sources.append(NutritionSource(
            document_id=document_id, diagnosis=diagnosis, title=text[1],
            source_version=text[2].split("|")[-1].strip(), source_path=f"docs/{filename}",
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            source_prepared_date=datetime.strptime(text[text.index("Prepared / evidence checked") + 1], "%B %d, %Y").date(),
            original_review_status=text[text.index("Evidence-review status") + 1],
            clinical_scope=text[start[1] + 1],
            review_notes=tuple(t for _, t in rows[start[4] + 1:start[5]] + rows[start[6] + 1:]),
            recommendations=tuple(recommendations), citations=tuple(citations),
            review_conditions=tuple(ReviewCondition(
                restriction_id=f"{document_id}:S{i}", text=t, source_locator=loc,
            ) for i, (loc, t) in enumerate(restrictions, 1)),
            approval=NutritionApproval(),
        ))
    return NutritionKnowledgeBase(
        schema_version=1, knowledge_base_version="nutrition-docx-import-v1",
        ingestion_date=date(2026, 11, 19), sources=tuple(sources),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kb = import_sources(args.project_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(kb.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
