"""Compatibility wrapper for the original risk live entry point; all new controls apply."""
from pathlib import Path
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.schemas.agent_output import ProviderExplanation, ExecutionMetadata

async def run_live(*,enabled=False,data_dir:Path,visit_id:str,selected_outcome:str,
    prediction_run_id=None,settings:Settings|None=None) -> ProviderExplanation:
    from maternal_risk_ai.live_agents import run_live as controlled_run
    result=await controlled_run(enabled=enabled,mode='risk',data_dir=data_dir,visit_id=visit_id,
        selected_outcome=selected_outcome,prediction_run_id=prediction_run_id,settings=settings)
    if result.response.risk_explanation is not None:
        return result.response.risk_explanation
    return ProviderExplanation(status='execution_failure',explanation=None,
        authoritative_prediction=result.response.authoritative_prediction,warnings=(),
        message='Risk content withheld by controlled live execution or clinical review.',
        execution=ExecutionMetadata(failure_codes=result.response.execution.failure_codes))

def main():
    # Preserve the old module name while using the single controlled CLI.
    import sys
    from maternal_risk_ai.live_agents import main as controlled_main
    sys.argv.extend(['--mode','risk'])
    controlled_main()

if __name__=='__main__':
    main()
