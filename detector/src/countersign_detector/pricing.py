"""USD prices per 1M tokens, re-checked on https://developers.openai.com/api/docs/pricing
on 2026-11-17 (standard tier, prompts under 272K tokens). Pilot prompts stay far below the
1,024-token caching minimum, so no cache-write charge applies."""

from pydantic import BaseModel, ConfigDict

from countersign_detector.ports import NotePrompt, TokenUsage

GENERATION_MODEL = "gpt-6-luna"
MAX_NOTE_OUTPUT_TOKENS = 600
# The answer schema and message framing, which the prompt's own bytes do not cover.
_REQUEST_OVERHEAD_TOKENS = 200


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


def worst_case_cost_usd(prompt: NotePrompt, model: str) -> float:
    """The most one call can cost: a token is at least one byte, nothing is cached and the
    answer runs to its limit."""
    sent = len((prompt.instructions + prompt.input).encode())
    return cost_usd(
        TokenUsage(
            model=model,
            input_tokens=sent + _REQUEST_OVERHEAD_TOKENS,
            cached_input_tokens=0,
            output_tokens=MAX_NOTE_OUTPUT_TOKENS,
        )
    )
