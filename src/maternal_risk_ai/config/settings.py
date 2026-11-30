"""Local environment configuration; constructing Settings makes no network calls."""
from typing import Literal
from decimal import Decimal
from datetime import date
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from maternal_risk_ai.config.agent_models import AgentName, AgentModelOverride, ModelPrice, ReasoningEffort, Verbosity


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore",
        case_sensitive=False, env_ignore_empty=True,
    )

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings,
            dotenv_settings, file_secret_settings):
        # An explicitly supplied configuration snapshot must replace these maps,
        # including {}, rather than deep-merging a local .env back into a mocked
        # workflow or revalidated request. Ordinary environment loading is unchanged.
        explicit = set(init_settings()) & {'agent_model_overrides', 'live_model_prices'}
        def filtered(source):
            def read():
                return {key: value for key, value in source().items() if key not in explicit}
            return read
        return (init_settings, filtered(env_settings), filtered(dotenv_settings), filtered(file_secret_settings))

    app_env: str = "development"
    log_level: str = "INFO"
    openai_api_key: SecretStr | None = None
    openai_model: str | None = None
    agent_model_overrides: dict[AgentName, AgentModelOverride] = Field(default_factory=dict)
    live_model_prices: dict[str, ModelPrice] = Field(default_factory=dict)
    nutrition_source_policy: Literal['strict', 'demo'] = 'strict'
    clinical_review_max_turns: int = Field(default=3, ge=2, le=6)
    clinical_review_max_output_tokens: int = Field(default=6000, ge=256, le=12000)
    clinical_review_timeout_seconds: float = Field(default=45, gt=0, le=120)
    clinical_review_compact_evidence: bool = True
    # BaseSettings maps PRESENTATION_MODE_ENABLED case-insensitively.
    presentation_mode_enabled: bool = Field(default=False,
        description='Explicit local presentation controls and recording/replay; unavailable in production.')
    nutrition_review_policy: Literal['full_clinical_review', 'source_only_demo'] = 'full_clinical_review'
    presentation_max_cost_usd: Decimal = Field(default=Decimal('10'), gt=0, le=10, allow_inf_nan=False)

    @model_validator(mode='after')
    def demo_environment(self):
        if self.nutrition_review_policy == 'source_only_demo' and (
                not self.presentation_mode_enabled or self.nutrition_source_policy != 'demo'
                or self.app_env not in ('local', 'development', 'test')):
            raise ValueError('Source-only review requires local presentation mode and explicit nutrition demo policy')
        if self.nutrition_source_policy == 'demo' and self.app_env not in ('local', 'development', 'test'):
            raise ValueError('Nutrition demo requires an explicit local/development/test environment')
        return self
    risk_agent_max_turns: int = Field(default=3, ge=2, le=8)
    risk_agent_max_output_tokens: int = Field(default=4096, ge=256, le=8192)
    risk_agent_timeout_seconds: float = Field(default=60, gt=0, le=300)
    risk_agent_compact_evidence: bool = True
    nutrition_agent_max_turns: int = Field(default=3, ge=2, le=8)
    nutrition_agent_max_output_tokens: int = Field(default=6000, ge=256, le=12000)
    nutrition_agent_timeout_seconds: float = Field(default=60, gt=0, le=300)
    orchestrator_max_turns: int = Field(default=4, ge=1, le=12)
    orchestrator_max_tool_calls: int = Field(default=2, ge=1, le=8)
    orchestrator_max_total_tool_calls: int = Field(default=6, ge=1, le=24)
    orchestrator_max_output_tokens: int = Field(default=512, ge=64, le=4096)
    orchestrator_max_total_tokens: int = Field(default=24000, ge=1, le=200000)
    orchestrator_timeout_seconds: float = Field(default=120, gt=0, le=600)
    orchestrator_specialist_timeout_seconds: float = Field(default=60, gt=0, le=300)

    live_api_enabled: bool = False
    live_max_cost_usd: Decimal = Field(default=Decimal('0.50'), gt=0, le=10, allow_inf_nan=False)
    live_input_usd_per_million: Decimal | None = Field(default=None, gt=0, allow_inf_nan=False)
    live_output_usd_per_million: Decimal | None = Field(default=None, gt=0, allow_inf_nan=False)
    live_pricing_model: str | None = None
    live_pricing_as_of: date | None = None
    live_max_model_calls: int = Field(default=12, ge=1, le=24)
    live_max_input_tokens_per_call: int = Field(default=80000, ge=1024, le=200000)
    live_timeout_seconds: float = Field(default=180, gt=0, le=600)
    live_request_timeout_seconds: float = Field(default=45, gt=0, le=120)
    live_reasoning_effort: ReasoningEffort | None = None
    live_verbosity: Verbosity | None = None
    live_allowed_visit_ids: tuple[str, ...] = ('PG00001_V05',)
    # BaseSettings maps DEVELOPER_DIAGNOSTICS_ENABLED case-insensitively,
    # using the same naming convention as the other application settings.
    developer_diagnostics_enabled: bool = Field(default=False,
        description='Opt in to local developer diagnostics; never enabled in production.')
    diagnostics_retention_days: int = Field(default=7, ge=1, le=365)
    diagnostics_max_runs: int = Field(default=100, ge=1, le=10000)
