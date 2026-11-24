"""USD prices per 1M tokens, re-checked on https://developers.openai.com/api/docs/pricing
on 2026-11-17 (standard tier, prompts under 272K tokens). Pilot prompts stay far below the
1,024-token caching minimum, so no cache-write charge applies."""

from pydantic import BaseModel, ConfigDict

from countersign_detector.ports import TokenUsage

GENERATION_MODEL = "gpt-6-luna"


class ModelPrice(BaseModel):
    model_config = ConfigDict(frozen=True)

    input: float
    cached_input: float
    output: float


OPENAI_PRICES: dict[str, ModelPrice] = {
    "gpt-6-luna": ModelPrice(input=0.10, cached_input=0.01, output=0.50),
}

_PER_TOKEN = 1 / 1_000_000


class UnpricedModelError(ValueError):
    def __init__(self, model: str) -> None:
        super().__init__(f"no price recorded for model {model!r}")


def cost_usd(usage: TokenUsage) -> float:
    price = OPENAI_PRICES.get(usage.model)
    if price is None:
        raise UnpricedModelError(usage.model)
    uncached = usage.input_tokens - usage.cached_input_tokens
    return (
        uncached * price.input
        + usage.cached_input_tokens * price.cached_input
        + usage.output_tokens * price.output
    ) * _PER_TOKEN
