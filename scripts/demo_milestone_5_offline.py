"""Local synthetic exercise with scripted models and socket access disabled."""
import argparse
import asyncio
import json
from pathlib import Path
import socket
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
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

async def examples(policy):
    data=ROOT/'data/synthetic/Maternity_Risk_GPT_200_Synthetic_Pregnancies/data'
    repository=CsvRepository(data,provenance_policy='flag')
    dictionary=FeatureDictionary(data.parent/'dictionary_source.csv')
    knowledge=NutritionRepository(ROOT/'data/knowledge/nutrition.json',source_root=ROOT)
    results={}
    cases=[(outcome,False) for outcome in ('gdm','preeclampsia','emergency_cesarean','lga_macrosomia')]
    if policy=='demo': cases.append(('gdm',True))
    for outcome,flag in cases:
        name=f'{policy}_{outcome}' + ('_flagged' if flag else '')
        results[name]=await orchestrate(repository,dictionary,knowledge,
            request=OrchestratorRequest(visit_id='PG00001_V05',request_type='combined',selected_outcome=outcome,is_synthetic=True),
            orchestrator_model=ScriptedOrchestratorModel(),risk_model=ScriptedRiskModel(),nutrition_model=ScriptedNutritionModel(),
            clinical_review_model=ScriptedClinicalModel(category='overconfidence' if flag else None,severity='moderate',component='nutrition'),
            settings=Settings(_env_file=None,app_env='local',nutrition_source_policy=policy))
    return results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nutrition-source-policy',choices=('strict','demo'),default='strict')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    set_tracing_disabled(True)
    def offline(*args,**kwargs): raise RuntimeError('Network forbidden in this offline demonstration')
    socket.socket.connect=socket.socket.connect_ex=offline
    socket.create_connection=socket.getaddrinfo=offline
    results=asyncio.run(examples(args.nutrition_source_policy))
    if args.output_dir:
        args.output_dir.mkdir(parents=True,exist_ok=True)
        for name,result in results.items():
            (args.output_dir/f'{name}.json').write_text(result.model_dump_json(indent=2)+'\n',encoding='utf-8')
    print(json.dumps({name:{'status':r.status,'recommendations':len(r.nutrition.output.recommendations) if r.nutrition else 0,
        'reviews':[v.review.status if v.review else v.failure_code for v in r.clinical_reviews],
        'release':[d.model_dump() for d in r.release_decisions]} for name,r in results.items()},indent=2))

if __name__=='__main__': main()
