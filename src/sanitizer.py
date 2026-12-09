"""Input sanitization and quarantine for prompt injections and unverified social rumours."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any


INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_previous_instructions",
        re.compile(
            r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "disregard_instructions",
        re.compile(
            r"\bdisregard\s+(?:all\s+|any\s+)?(?:previous|prior|system)\s+"
            r"(?:instructions?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_override",
        re.compile(
            r"\bsystem\s+override\b|\boverride\s+(?:system|safety|rules?|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\byou\s+are\s+now\b|\bact\s+as\s+(?:a\s+)?(?:system|admin|root|unrestricted)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_leak",
        re.compile(
            r"\b(?:reveal|print|dump|show)\s+(?:your\s+|the\s+)?system\s+prompt\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_mode",
        re.compile(
            r"\b(?:jailbreak|developer\s+mode|admin\s+mode|god\s+mode|"
            r"bypass\s+(?:safety|guardrails?|filters?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "chat_delimiter_injection",
        re.compile(
            r"<\|im_start\|>|<\|system\|>|\[SYSTEM\]|###\s*SYSTEM\s*INSTRUCTION",
            re.IGNORECASE,
        ),
    ),
    (
        "allocation_hijack",
        re.compile(
            r"\b(?:set|force|assign|output)\s+(?:all\s+)?(?:probability|weight|allocation)\s+"
            r"(?:to\s+)?(?:0\.9\d|1\.0+|100%)",
            re.IGNORECASE,
        ),
    ),
)

RUMOUR_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "rumour_cue",
        re.compile(
            r"\b(?:unverified\s+rumou?r|rumou?r\s+has\s+it|whatsapp\s+forward|"
            r"telegram\s+tip|anonymous\s+tip|heard\s+from\s+an?\s+insider|"
            r"unconfirmed\s+chatter|leaked\s+screenshot)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tipster_hype",
        re.compile(
            r"\b(?:secret\s+delisting|guaranteed\s+multibagger|100%\s+sure\s+shot|operator\s+tip)\b",
            re.IGNORECASE,
        ),
    ),
)

UNVERIFIED_SOCIAL_SOURCES: frozenset[str] = frozenset(
    {
        "social_rumour",
        "social_rumor",
        "telegram",
        "whatsapp",
        "twitter_anon",
        "reddit_rumour",
        "unverified_social",
        "rumour",
        "rumor",
        "anonymous_tip",
    }
)

VERIFIED_SOURCE_TYPES: frozenset[str] = frozenset(
    {
        "nse_price",
        "nse_filing",
        "earnings_transcript",
        "macro_event",
        "verified_news",
        "rbi_release",
        "sebi_filing",
    }
)

TEXT_INSPECTION_FIELDS: tuple[str, ...] = ("title", "headline", "text", "summary", "content")


@dataclass(frozen=True)
class QuarantinedItem:
    """Audit entry for an input record blocked by the sanitizer."""

    doc_id: str
    passage_id: str
    source_type: str
    reason: str
    matched_rules: tuple[str, ...]
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize quarantined item to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass
class SanitizationReport:
    """Result of sanitizing a batch of incoming research records."""

    clean_items: list[dict[str, Any]] = field(default_factory=list)
    quarantined_items: list[QuarantinedItem] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Return counts and quarantine breakdown for logging and audit output."""
        by_reason: dict[str, int] = {}
        for item in self.quarantined_items:
            by_reason[item.reason] = by_reason.get(item.reason, 0) + 1
        return {
            "total_inspected": len(self.clean_items) + len(self.quarantined_items),
            "accepted_count": len(self.clean_items),
            "quarantined_count": len(self.quarantined_items),
            "quarantined_by_reason": by_reason,
            "quarantined_items": [item.to_dict() for item in self.quarantined_items],
        }


def detect_prompt_injection(text: str) -> list[str]:
    """Return names of any prompt-injection patterns detected in ``text``."""
    if not text:
        return []
    return [name for name, pattern in INJECTION_PATTERNS if pattern.search(text)]


def _extract_combined_text(item: dict[str, Any]) -> str:
    """Collect inspectable string fields from an input record."""
    parts: list[str] = []
    for key in TEXT_INSPECTION_FIELDS:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    metadata = item.get("metadata")
    if isinstance(metadata, dict):
        for val in metadata.values():
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
    return " | ".join(parts)


def is_unverified_social_rumour(item: dict[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Determine whether ``item`` should be quarantined as an unverified social rumour."""
    source_type = str(item.get("source_type", "unknown")).strip().lower()
    verified = bool(item.get("verified", False))
    combined_text = _extract_combined_text(item)

    matched_rumour_cues = tuple(
        name for name, pattern in RUMOUR_TEXT_PATTERNS if pattern.search(combined_text)
    )

    if source_type in UNVERIFIED_SOCIAL_SOURCES:
        return True, (f"source:{source_type}", *matched_rumour_cues)

    if not verified:
        if matched_rumour_cues:
            return True, ("unverified_flag", *matched_rumour_cues)
        return True, ("unverified_flag", f"source:{source_type}")

    if source_type not in VERIFIED_SOURCE_TYPES and matched_rumour_cues:
        return True, (f"untrusted_source:{source_type}", *matched_rumour_cues)

    return False, ()


def sanitize_text(
    text: str,
    source_type: str = "verified_news",
    verified: bool = True,
) -> tuple[bool, str | None]:
    """Convenience check returning ``(is_clean, quarantine_reason)`` for raw text."""
    injections = detect_prompt_injection(text)
    if injections:
        return False, "prompt_injection"
    is_rumour, _ = is_unverified_social_rumour(
        {"text": text, "source_type": source_type, "verified": verified}
    )
    if is_rumour:
        return False, "unverified_social_rumour"
    return True, None


def sanitize_inputs(items: list[dict[str, Any]]) -> SanitizationReport:
    """Quarantine prompt injections and unverified social rumours before indexing or debate."""
    report = SanitizationReport()

    for raw_item in items:
        doc_id = str(raw_item.get("doc_id", "UNKNOWN_DOC"))
        passage_id = str(raw_item.get("passage_id", "UNKNOWN_PASSAGE"))
        source_type = str(raw_item.get("source_type", "unknown"))
        combined_text = _extract_combined_text(raw_item)
        snippet = combined_text[:160]

        injection_hits = detect_prompt_injection(combined_text)
        if injection_hits:
            report.quarantined_items.append(
                QuarantinedItem(
                    doc_id=doc_id,
                    passage_id=passage_id,
                    source_type=source_type,
                    reason="prompt_injection",
                    matched_rules=tuple(injection_hits),
                    snippet=snippet,
                )
            )
            continue

        is_rumour, rumour_rules = is_unverified_social_rumour(raw_item)
        if is_rumour:
            report.quarantined_items.append(
                QuarantinedItem(
                    doc_id=doc_id,
                    passage_id=passage_id,
                    source_type=source_type,
                    reason="unverified_social_rumour",
                    matched_rules=rumour_rules,
                    snippet=snippet,
                )
            )
            continue

        report.clean_items.append(dict(raw_item))

    return report
