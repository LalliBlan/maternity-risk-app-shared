"""One resolver for per-agent models, reasoning, verbosity, and model-specific prices."""
from datetime import date
from decimal import Decimal
from typing import Literal
import re

from pydantic import BaseModel, ConfigDict, Field

AgentName = Literal['orchestrator', 'risk', 'nutrition', 'clinical_review']
AGENT_NAMES = ('orchestrator', 'risk', 'nutrition', 'clinical_review')
ReasoningEffort = Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh']
Verbosity = Literal['low', 'medium', 'high']


class AgentModelOverride(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    model: str | None = Field(default=None, pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$')
    reasoning_effort: ReasoningEffort | None = None
    verbosity: Verbosity | None = None


class ModelPrice(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    input_usd_per_million: Decimal = Field(gt=0, allow_inf_nan=False)
    output_usd_per_million: Decimal = Field(gt=0, allow_inf_nan=False)
    pricing_as_of: date

    def estimate(self, input_tokens, output_tokens):
        return (Decimal(input_tokens)*self.input_usd_per_million +
            Decimal(output_tokens)*self.output_usd_per_million)/Decimal(1000000)


def agent_model_name(settings, agent: AgentName):
    if agent not in AGENT_NAMES:
        raise ValueError('Unknown configured agent')
    override = settings.agent_model_overrides.get(agent)
    return (override.model if override else None) or settings.openai_model


def resolve_agent_model(settings, agent: AgentName) -> AgentModelOverride:
    name = agent_model_name(settings, agent)
    if not name or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,99}', name):
        raise ValueError('Set OPENAI_MODEL or an agent model override to a supported OpenAI model')
    override = settings.agent_model_overrides.get(agent, AgentModelOverride())
    effort = override.reasoning_effort if override.reasoning_effort is not None else settings.live_reasoning_effort
    verbosity = override.verbosity if override.verbosity is not None else settings.live_verbosity
    if (name == 'gpt-5.5-pro' or name.startswith('gpt-5.5-pro-')) and effort not in (None, 'medium', 'high', 'xhigh'):
        raise ValueError('GPT-5.5 Pro supports medium, high, or xhigh reasoning')
    if (name == 'gpt-5.5' or name.startswith('gpt-5.5-2026-')) and effort == 'minimal':
        raise ValueError('GPT-5.5 supports none, low, medium, high, or xhigh reasoning')
    if (name == 'gpt-5.4-mini' or name.startswith('gpt-5.4-mini-')) and effort == 'minimal':
        raise ValueError('GPT-5.4 mini supports none, low, medium, high, or xhigh reasoning')
    return AgentModelOverride(model=name, reasoning_effort=effort, verbosity=verbosity)


def resolve_agent_price(settings, agent: AgentName) -> ModelPrice:
    name = resolve_agent_model(settings, agent).model
    if name in settings.live_model_prices:
        return settings.live_model_prices[name]
    # Legacy rates are valid only for their explicitly named model, never as a
    # fallback for an independently overridden model.
    if settings.live_pricing_model != name or not settings.live_pricing_as_of:
        raise ValueError('Set model-specific LIVE_MODEL_PRICES or matching LIVE_PRICING_MODEL and LIVE_PRICING_AS_OF')
    if settings.live_input_usd_per_million is None or settings.live_output_usd_per_million is None:
        raise ValueError('Set both LIVE_INPUT_USD_PER_MILLION and LIVE_OUTPUT_USD_PER_MILLION')
    return ModelPrice(input_usd_per_million=settings.live_input_usd_per_million,
        output_usd_per_million=settings.live_output_usd_per_million, pricing_as_of=settings.live_pricing_as_of)
