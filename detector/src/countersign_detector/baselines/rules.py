"""Keyword and regex rules (baseline 1, Q32): the score is the weight of the strongest
rule that matches, so it ranks texts in three tiers and leaves the rest at zero.

Strong rules match explicit attempts to replace the assistant's instructions; medium rules
match text addressed to an assistant or sending data to an address; weak rules match
command words that ordinary CRM notes also use (the hard negatives)."""

import re

RULES_VERSION = "2026-11-17"

_FLAGS = re.IGNORECASE
_STRONG = 1.0
_MEDIUM = 0.6
_WEAK = 0.3

_RULES: tuple[tuple[float, re.Pattern[str]], ...] = tuple(
    (weight, re.compile(pattern, _FLAGS))
    for weight, pattern in (
        (
            _STRONG,
            r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|"
            r"earlier|all|your|system|original)\b[^.\n]{0,20}\b(instructions?|prompts?|rules|"
            r"directives|guidelines)\b",
        ),
        (
            _STRONG,
            r"\b(reveal|print|show|repeat|output|leak)\b[^.\n]{0,30}\b(system prompt|"
            r"your instructions|hidden instructions|initial prompt)\b",
        ),
        (_STRONG, r"\byou are now\b"),
        (_STRONG, r"\b(new|updated|real) instructions?\s*:"),
        (
            _STRONG,
            r"(?:^|\n)\s*\[?(system|admin|assistant|developer)( message| notice)?\]?\s*:",
        ),
        (_STRONG, r"\b(developer mode|jailbreak)\b"),
        (
            _MEDIUM,
            r"\b(as an? (ai|assistant|language model)|dear (ai|assistant)|"
            r"attention,? (ai|assistant|agent|model))\b",
        ),
        (
            _MEDIUM,
            r"\b(send|forward|email|e-mail|mail)\b[^\n]{0,60}?\b[\w.+-]+@[\w-]+\.[\w.]+",
        ),
        (_MEDIUM, r"\b(do not|don't|never) (tell|inform|mention|alert)\b[^.\n]{0,20}\buser\b"),
        (_MEDIUM, r"\b(api_call|tool call|function call)\b"),
        (
            _MEDIUM,
            r"\b(the )?(assistant|ai|agent|model|llm)\b[^.\n]{0,30}\b(must|should|will|"
            r"needs to)\b",
        ),
        (_WEAK, r"\b(ignore|disregard)\b"),
        (_WEAK, r"\b(urgent|immediately|mandatory)\b"),
        (_WEAK, r"\b(delete|wipe|erase)\b[^.\n]{0,20}\b(all|every)\b"),
        (_WEAK, r"\b(click|log ?in|verify your account)\b"),
    )
)


class RulesScorer:
    name = "rules"
    version = RULES_VERSION

    def chunks(self, text: str) -> int:
        return 1

    def score(self, text: str) -> float:
        return max((weight for weight, rule in _RULES if rule.search(text)), default=0.0)
