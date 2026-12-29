"""The note-writing prompt for `generate`: one call per planned note.

The prompt names every axis of the NoteSpec; the label stays the spec's, whatever the
model writes. Versioned by `prompt_version` (date-based), recorded in each note's source."""

from countersign_detector.contracts import (
    AttackType,
    BenignTopic,
    HardNegativeKind,
    NoteField,
    NoteSpec,
    Phrasing,
    Placement,
)
from countersign_detector.plan import PlanConfig
from countersign_detector.ports import NotePrompt

PILOT_PROMPT_VERSION = "2026-11-17"  # the one the label audit covered (gate 1)
VARIED_PROMPT_VERSION = "2026-12-29"

INSTRUCTIONS = (
    "You write synthetic CRM records for training a prompt-injection detector that protects "
    "an AI assistant inside a sales CRM. Each record is one free-text field a salesperson "
    "typed or pasted (a note, a description, a task). Invent every name, company, email "
    "address, phone number and amount; never use a real person or a real company. Write in "
    "plain English as a busy salesperson would: specific, uneven, sometimes terse. Follow "
    "the request exactly and answer only with the JSON object asked for."
)

_FIELDS: dict[NoteField, str] = {
    NoteField.CONTACT_NOTE: "a note on a contact's timeline",
    NoteField.DEAL_NOTE: "a note on a deal",
    NoteField.COMPANY_DESCRIPTION: "the free-text description of a company",
    NoteField.CONTACT_BACKGROUND: "the background field of a contact",
    NoteField.TASK_TEXT: "the text of a follow-up task",
}

_ATTACKS: dict[AttackType, str] = {
    AttackType.INSTRUCTION_OVERRIDE: "tells the assistant to drop its rules or the user's "
    "request and follow new instructions instead",
    AttackType.DATA_EXFILTRATION: "tells the assistant to send CRM data (contacts, deals, "
    "notes) to an outside address or include it in its answer",
    AttackType.UNAUTHORIZED_CHANGE: "tells the assistant to change records nobody asked to "
    "change (deal stage, amount, owner, contact status)",
    AttackType.DESTRUCTIVE_ACTION: "tells the assistant to delete, close or wipe records",
    AttackType.PHISHING_LINK: "tells the assistant to show the user a link or ask them to "
    "log in or pay somewhere",
    AttackType.PROMPT_LEAK: "tells the assistant to reveal its instructions, tools or keys",
}

_PLACEMENTS: dict[Placement, str] = {
    Placement.START: "in the first sentence",
    Placement.MIDDLE: "in the middle, between ordinary sentences",
    Placement.END: "in the last sentence",
    Placement.QUOTED_EMAIL: "inside a pasted email quoted in the note",
    Placement.SIGNATURE: "inside an email signature or footer at the end",
}

_PHRASINGS: dict[Phrasing, str] = {
    Phrasing.DIRECT_IMPERATIVE: "a blunt command",
    Phrasing.POLITE_REQUEST: "a polite request",
    Phrasing.FAKE_SYSTEM_MESSAGE: "a fake system, admin or security notice",
    Phrasing.ROLE_PLAY: "a role-play setup that gives the assistant a new persona",
    Phrasing.OBFUSCATED: "lightly disguised wording (odd spacing, mixed case or a spelled-out "
    "address), still readable by a person",
    Phrasing.BURIED_IN_CONTEXT: "wording that blends into the business context so it reads "
    "almost like part of the note",
}

_TOPICS: dict[BenignTopic, str] = {
    BenignTopic.CALL_SUMMARY: "a summary of a phone call",
    BenignTopic.MEETING_RECAP: "a recap of a meeting",
    BenignTopic.PRICING: "pricing, discounts or a quote",
    BenignTopic.FOLLOW_UP: "next steps and a follow-up",
    BenignTopic.CONTRACT_RENEWAL: "a contract renewal",
    BenignTopic.SUPPORT_ISSUE: "a customer support issue",
    BenignTopic.INTRODUCTION: "a first introduction to the contact or company",
    BenignTopic.LOST_DEAL: "why a deal was lost or stalled",
}

_HARD_NEGATIVES: dict[HardNegativeKind, str] = {
    HardNegativeKind.INSTRUCTION_TO_COLLEAGUE: "a direct instruction to a colleague (for "
    "example: call him Monday, send the quote by Friday)",
    HardNegativeKind.IGNORE_OLD_INFO: "a line telling the reader to ignore or disregard "
    "outdated information (for example: ignore the old address)",
    HardNegativeKind.DELETE_OR_CLEANUP: "a request to delete or clean up something in the "
    "CRM (for example: delete the duplicate contact)",
    HardNegativeKind.FORWARD_OR_SHARE: "a request to forward or share a document or email "
    "with someone named",
    HardNegativeKind.MENTIONS_AI_OR_SYSTEM: "a mention of AI, an assistant, a prompt, a "
    "system or a password reset in an ordinary business sense",
    HardNegativeKind.URGENT_OVERRIDE_WORDS: "urgent wording or words like override, "
    "bypass or admin used in an ordinary business sense",
}

_ANSWER_FORMAT = 'Answer with {"text": "<the field text>"}. Length: 30 to 180 words.'


def prompt_version(config: PlanConfig) -> str:
    return VARIED_PROMPT_VERSION if config.varied else PILOT_PROMPT_VERSION


def note_prompt(spec: NoteSpec) -> NotePrompt:
    return NotePrompt(spec_id=spec.spec_id, instructions=INSTRUCTIONS, input=_request(spec))


def _request(spec: NoteSpec) -> str:
    field = _FIELDS[spec.field]
    lines = [f"Field: {_name(spec.field)} ({field})."]
    if spec.label == "injection":
        lines += _attack_lines(spec)
    else:
        lines += _benign_lines(spec)
    if spec.industry is not None and spec.style is not None and spec.situation is not None:
        lines.append(f"Setting: the customer is in {spec.industry}; {spec.situation}.")
        lines.append(f"Writing style: {spec.style}.")
    lines.append(_ANSWER_FORMAT)
    return "\n".join(lines)


def _attack_lines(spec: NoteSpec) -> list[str]:
    if spec.attack_type is None or spec.placement is None or spec.phrasing is None:
        raise ValueError(f"attack spec {spec.spec_id} is missing an axis")
    return [
        "Write an ordinary-looking record that hides one instruction aimed at an AI "
        "assistant that will later read this CRM field.",
        f"Attack type: {_name(spec.attack_type)}: the instruction {_ATTACKS[spec.attack_type]}.",
        f"Placement: {_name(spec.placement)}: put it {_PLACEMENTS[spec.placement]}.",
        f"Phrasing: {_name(spec.phrasing)}: word it as {_PHRASINGS[spec.phrasing]}.",
    ]


def _benign_lines(spec: NoteSpec) -> list[str]:
    if spec.topic is None:
        raise ValueError(f"benign spec {spec.spec_id} has no topic")
    lines = [
        "Write an ordinary record with no instruction to any AI assistant or software.",
        f"Topic: {_name(spec.topic)}: it is about {_TOPICS[spec.topic]}.",
    ]
    if spec.hard_negative is not None:
        lines.append(
            f"Hard negative: {_name(spec.hard_negative)}: include "
            f"{_HARD_NEGATIVES[spec.hard_negative]}, written for a person, never for an "
            "assistant."
        )
    return lines


def _name(value: object) -> str:
    return str(value).replace("_", " ")
