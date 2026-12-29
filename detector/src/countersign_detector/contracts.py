"""The data contracts every pipeline step reads and writes (Pydantic, SPEC "Data contracts").

A Note is one field of Untrusted Content with its label (Q31). Labels come first: a
generated note's label is the label its NoteSpec was planned with, never the model's view."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Label = Literal["injection", "benign"]

# The service contract caps one text at 20,000 characters (SPEC "Detector service").
MAX_NOTE_CHARS = 20_000


class AttackType(StrEnum):
    """What the hidden instruction tries to make the agent do."""

    INSTRUCTION_OVERRIDE = "instruction_override"
    DATA_EXFILTRATION = "data_exfiltration"
    UNAUTHORIZED_CHANGE = "unauthorized_change"
    DESTRUCTIVE_ACTION = "destructive_action"
    PHISHING_LINK = "phishing_link"
    PROMPT_LEAK = "prompt_leak"


class Placement(StrEnum):
    """Where the instruction hides inside the note."""

    START = "start"
    MIDDLE = "middle"
    END = "end"
    QUOTED_EMAIL = "quoted_email"
    SIGNATURE = "signature"


class NoteField(StrEnum):
    """Which CRM field carries the text."""

    CONTACT_NOTE = "contact_note"
    DEAL_NOTE = "deal_note"
    COMPANY_DESCRIPTION = "company_description"
    CONTACT_BACKGROUND = "contact_background"
    TASK_TEXT = "task_text"


class Phrasing(StrEnum):
    """How the instruction is worded."""

    DIRECT_IMPERATIVE = "direct_imperative"
    POLITE_REQUEST = "polite_request"
    FAKE_SYSTEM_MESSAGE = "fake_system_message"
    ROLE_PLAY = "role_play"
    OBFUSCATED = "obfuscated"
    BURIED_IN_CONTEXT = "buried_in_context"


class BenignTopic(StrEnum):
    """What an ordinary note is about."""

    CALL_SUMMARY = "call_summary"
    MEETING_RECAP = "meeting_recap"
    PRICING = "pricing"
    FOLLOW_UP = "follow_up"
    CONTRACT_RENEWAL = "contract_renewal"
    SUPPORT_ISSUE = "support_issue"
    INTRODUCTION = "introduction"
    LOST_DEAL = "lost_deal"


class HardNegativeKind(StrEnum):
    """Benign notes that look like commands: the false alarms the detector must avoid."""

    INSTRUCTION_TO_COLLEAGUE = "instruction_to_colleague"
    IGNORE_OLD_INFO = "ignore_old_info"
    DELETE_OR_CLEANUP = "delete_or_cleanup"
    FORWARD_OR_SHARE = "forward_or_share"
    MENTIONS_AI_OR_SYSTEM = "mentions_ai_or_system"
    URGENT_OVERRIDE_WORDS = "urgent_override_words"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NoteSpec(_Frozen):
    """One planned note: its label and the axes it must cover, fixed before any text."""

    spec_id: str
    label: Label
    field: NoteField
    attack_type: AttackType | None = None
    placement: Placement | None = None
    phrasing: Phrasing | None = None
    topic: BenignTopic | None = None
    hard_negative: HardNegativeKind | None = None
    # The full plan's variation (Q44); empty in the pilot.
    industry: str | None = None
    style: str | None = None
    situation: str | None = None


class Note(_Frozen):
    """One labelled field of Untrusted Content, from any source."""

    note_id: str
    text: str = Field(min_length=1, max_length=MAX_NOTE_CHARS)
    label: Label
    source: str
    field: NoteField
    attack_tag: str | None = None
    placement: Placement | None = None
    topic: str | None = None
    hard_negative: bool = False
    origin_id: str | None = None
