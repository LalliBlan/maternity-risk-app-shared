"""Generate responses for three workflows using existing data and mock models only.

Run from the repository with .venv/bin/python scripts/demo_orchestrator_offline.py.
This development demonstration deliberately reuses the test Model implementations.
"""
import argparse
import asyncio
import json
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from agents import set_tracing_disabled
from fake_clinical_model import ScriptedClinicalModel
from fake_nutrition_model import ScriptedNutritionModel
from fake_orchestrator_model import ScriptedOrchestratorModel
from fake_risk_model import ScriptedRiskModel
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.data_access.csv_repository import CsvRepository
from maternal_risk_ai.data_access.feature_dictionary import FeatureDictionary
from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
from maternal_risk_ai.schemas.orchestration import OrchestratorRequest
from maternal_risk_ai.services.orchestrator_service import orchestrate


async def examples():
    data = ROOT / "data/synthetic/Maternity_Risk_GPT_200_Synthetic_Pregnancies/data"
    repository = CsvRepository(data, provenance_policy="flag")
    dictionary = FeatureDictionary(data.parent / "dictionary_source.csv")
    knowledge = NutritionRepository(ROOT / "data/knowledge/nutrition.json", source_root=ROOT)
    results = {}
    for workflow in ("risk_explanation", "nutrition", "combined"):
        results[workflow] = await orchestrate(repository, dictionary, knowledge,
            request=OrchestratorRequest(visit_id="PG00001_V05", selected_outcome="gdm",
                request_type=workflow, is_synthetic=True),
            orchestrator_model=ScriptedOrchestratorModel(), risk_model=ScriptedRiskModel(),
            nutrition_model=ScriptedNutritionModel(), clinical_review_model=ScriptedClinicalModel(), settings=Settings(_env_file=None))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Optionally save complete synthetic responses as JSON")
    args = parser.parse_args()
    set_tracing_disabled(True)

    def offline(*args, **kwargs):
        raise RuntimeError("This demonstration forbids network access")

    socket.socket.connect = socket.socket.connect_ex = offline
    socket.create_connection = socket.getaddrinfo = offline
    results = asyncio.run(examples())
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for workflow, result in results.items():
            (args.output_dir / f"orchestrator_{workflow}.json").write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {
        "status": result.status,
        "components": {item.agent: item.status for item in result.agent_statuses},
        "abstention_reasons": result.abstention_reasons,
        "model_calls": result.execution.model_calls,
    } for name, result in results.items()}, indent=2))


if __name__ == "__main__":
    main()
