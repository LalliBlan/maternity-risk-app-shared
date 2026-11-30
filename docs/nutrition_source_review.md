# Review of existing nutrition references

All four repository documents are version **v0.1**, prepared November 16, 2026,
and explicitly marked **DRAFT / NOT CLINICALLY APPROVED**. They describe themselves
as literature-grounded drafts pending obstetric and registered dietitian sign-off.
Their stated review workflow also includes patient-safety and local governance review.
No completed approval records were found. This inspection did not independently
verify publication content, dates, DOI resolution, or external links.

The following describes the documents' contents, not endorsed clinical recommendations.
None of these passages is served as guidance by the shipped agent.

| Source | Outcome and scope described in document | Available guidance | Cited source labels | Limitations requiring review |
| --- | --- | --- | --- | --- |
| [GDM reference](GDM_Nutrition_Reference.docx), NUTR-GDM-001 | GDM risk and post-diagnosis education; prevention and management must be distinguished | Nutrition assessment/RDN referral; carbohydrate quality and distribution; population nutrient reference intakes; fats/beverages; glucose monitoring and escalation | ADA, ADAtool, CDC | Restrictive diets/weight loss; population reference amounts are not individual targets; insulin/hypoglycemia and medication changes; nausea, food access, allergies, eating disorders and comorbidities |
| [Preeclampsia reference](PREECLAMPSIA_Nutrition_Reference.docx), NUTR-PREECLAMPSIA-001 | Risk-reduction education versus established disease requiring medical management | Calcium intake assessment; context-specific supplementation discussion; balanced prenatal diet; negative recommendations about salt restriction and antioxidant supplements | WHOcal, WHOpe, NIH | Established disease cannot be treated by diet alone; kidney disease/stones, current supplements and interactions need assessment; urgent symptoms require clinical care |
| [Emergency cesarean reference](EMERGENCY_CESAREAN_Nutrition_Reference.docx), NUTR-EMERGENCY_CESAREAN-001 | Supportive prenatal nutrition; no direct dietary prevention claim; elective and urgent surgery differ | Nutritional status/deficiencies; comorbidity management; elective-versus-urgent applicability; postpartum recovery-pathway support | ERAS, NIH, ADA, CDC | Do not extrapolate elective fasting/carbohydrate-drink protocols to emergencies; labor/anesthesia status, diabetes and bedside orders matter; do not delay urgent care |
| [LGA/macrosomia reference](LGA_MACROSOMIA_Nutrition_Reference.docx), NUTR-LGA_MACROSOMIA-001 | Predicted fetal-growth risk; LGA and macrosomia are distinct endpoints; nutrition evidence described as mainly indirect | Diabetes management when present; contextual weight-gain assessment; nutrient adequacy; model-risk interpretation boundaries | ACOG, ADA, CDC, NIH | Avoid dietary restriction to limit fetal growth; population weight ranges require BMI/plurality/trajectory context; no guaranteed prevention or changes to birth planning |

Evidence references are preserved verbatim in `data/knowledge/nutrition.json`, with
namespaced citation IDs such as `NUTR-GDM-001:ADA`. The documents cite:

- **ADA:** Diabetes in Pregnancy, Standards of Care 2026, DOI `10.2337/dc26-s015`.
- **ADAtool:** GDM Treatment clinician reference identified as September 2026.
- **CDC:** Weight Gain During Pregnancy, identified as May 15, 2024.
- **NIH:** Pregnancy health-professional supplements fact sheet; the documents explicitly leave the update date to verification.
- **WHOcal:** Calcium supplementation recommendation identified as 2018, with a claimed reiteration in a 2025 compilation.
- **WHOpe:** Prevention and treatment of preeclampsia/eclampsia recommendations identified as 2011.
- **ERAS:** Antenatal/preoperative cesarean recommendations, DOI `10.1016/j.ajog.2025.01.014`, described as online April 2025 / January 2026 issue.
- **ACOG:** Macrosomia Practice Bulletin 216, identified as January 2020 with a claimed 2026 reaffirmation.

These titles, dates and claims are **as stated in the local drafts**, not findings
from an independent literature review. Citation records start with
`verification_status="unverified"`. A citation's presence in a draft is not evidence
that it supports the specific recommendation, is current, or applies to the patient.

## Missing documentation and required clinical work

1. Completed named approvals, approval dates, review deadlines, and explicit permissions
   for individual recommendations are absent.
2. Applicability needs review at recommendation level: predicted risk versus diagnosed
   management, conditional diabetes guidance, preventive supplementation context, and
   postpartum versus prenatal content must not be treated as interchangeable.
3. The primary publications, dates, reaffirmation claims, links, and support for each
   passage require verification. The project has no independently assigned GRADE scores.
4. Local clinical protocols, escalation ownership, contraindication screening and
   prescription boundaries are not fully specified. Perioperative and postpartum
   material especially needs local pathway review.
5. The synthetic snapshots do not provide a complete dietary intake, supplement list,
   allergy assessment, eating-disorder assessment, renal-stone history, or current
   labor/anesthesia status. These gaps cannot be filled by an LLM.
6. Population numeric guidance appears in the drafts. It must not become an automatically
   personalized calorie, weight-gain, nutrient, supplement, or medication instruction.

## Extraction and provenance

The import preserves 17 recommendation passages (GDM 5; each other source 4), 14
document-local citation records, and 20 review-condition passages (four safety
limitations plus the document's agent guardrail paragraph per source). Text and
evidence-characterization statements are copied without clinical rewriting.

Each record retains document ID, diagnosis, original version/status, prepared date,
relative DOCX path, SHA-256 hash, and an OOXML paragraph locator such as
`word/document.xml:p15`. These are extraction locators, not inferred page numbers.
The importer can reproduce the export, refuses to overwrite an existing output, and
never creates approvals. The DOCX originals were not changed.

All initial `applicable_contexts` are empty. This is intentional: the import does not
convert prose into an unreviewed clinical applicability policy. A qualified review
must select permitted recommendation IDs, assign contexts, decide any executable
feature requirements, verify citations, and approve the exact resulting content.
