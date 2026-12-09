"""Evidence indexing and strict (doc_id, passage_id) citation verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from src.sanitizer import SanitizationReport, sanitize_inputs


TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)

SOURCE_TO_CATEGORY: dict[str, str] = {
    "nse_price": "price",
    "nse_filing": "filing",
    "earnings_transcript": "transcript",
    "macro_event": "macro",
    "rbi_release": "macro",
    "verified_news": "news",
    "sebi_filing": "filing",
}


@dataclass(frozen=True)
class Passage:
    """An indexed, sanitized evidence passage keyed by (doc_id, passage_id)."""

    doc_id: str
    passage_id: str
    company_id: str | None
    company_name: str | None
    sector: str | None
    category: str
    source_type: str
    title: str
    text: str
    date: str
    verified: bool
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> tuple[str, str]:
        """Return canonical ``(doc_id, passage_id)`` citation key."""
        return (self.doc_id, self.passage_id)


def _tokenize(text: str) -> set[str]:
    return {tok.lower() for tok in TOKEN_RE.findall(text) if len(tok) >= 2}


class EvidenceIndex:
    """In-memory retriever enforcing sanitized ingestion and citation validation."""

    def __init__(self) -> None:
        self._passages: dict[tuple[str, str], Passage] = {}

    def __len__(self) -> int:
        return len(self._passages)

    def add_items(
        self,
        items: list[dict[str, Any]],
        sanitize: bool = True,
    ) -> SanitizationReport:
        """Sanitize (by default) and index records under ``(doc_id, passage_id)``."""
        if sanitize:
            report = sanitize_inputs(items)
            records = report.clean_items
        else:
            report = SanitizationReport(clean_items=list(items), quarantined_items=[])
            records = items

        for item in records:
            doc_id = str(item.get("doc_id", "")).strip()
            passage_id = str(item.get("passage_id", "")).strip()
            text = str(item.get("text", "")).strip()
            if not doc_id or not passage_id or not text:
                continue

            source_type = str(item.get("source_type", "verified_news")).strip().lower()
            category = str(
                item.get("category") or SOURCE_TO_CATEGORY.get(source_type, "news")
            ).strip().lower()

            passage = Passage(
                doc_id=doc_id,
                passage_id=passage_id,
                company_id=item.get("company_id"),
                company_name=item.get("company_name"),
                sector=item.get("sector"),
                category=category,
                source_type=source_type,
                title=str(item.get("title", "")).strip(),
                text=text,
                date=str(item.get("date", "")).strip(),
                verified=bool(item.get("verified", False)),
                metrics=dict(item.get("metrics") or {}),
            )
            self._passages[(doc_id, passage_id)] = passage

        return report

    def load_from_directory(self, data_dir: Path | str) -> SanitizationReport:
        """Load all JSON evidence files in ``data_dir`` and return combined sanitization report."""
        directory = Path(data_dir)
        combined = SanitizationReport()
        if not directory.exists():
            return combined

        all_items: list[dict[str, Any]] = []
        for json_path in sorted(directory.glob("*.json")):
            with json_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, list):
                all_items.extend(item for item in payload if isinstance(item, dict))
            elif isinstance(payload, dict) and isinstance(payload.get("records"), list):
                all_items.extend(item for item in payload["records"] if isinstance(item, dict))

        report = self.add_items(all_items, sanitize=True)
        combined.clean_items.extend(report.clean_items)
        combined.quarantined_items.extend(report.quarantined_items)
        return combined

    def clone(self) -> EvidenceIndex:
        """Create an independent shallow copy of the index for shock simulation."""
        copy_idx = EvidenceIndex()
        copy_idx._passages = dict(self._passages)
        return copy_idx

    def get_passage(self, doc_id: str, passage_id: str) -> Passage | None:
        """Fetch an indexed passage by its ``(doc_id, passage_id)`` key."""
        return self._passages.get((doc_id, passage_id))

    def has_citation(self, doc_id: str, passage_id: str) -> bool:
        """Return True iff ``(doc_id, passage_id)`` exists in the verified index."""
        passage = self._passages.get((doc_id, passage_id))
        return passage is not None and passage.verified

    def list_company_ids(self) -> list[str]:
        """Return sorted unique anonymised company IDs present in the index."""
        companies = {p.company_id for p in self._passages.values() if p.company_id}
        return sorted(companies)

    def get_company_metadata(self, company_id: str) -> dict[str, str]:
        """Return display alias and sector for ``company_id`` from indexed passages."""
        for passage in self._passages.values():
            if passage.company_id == company_id:
                return {
                    "company_id": company_id,
                    "company_name": passage.company_name or company_id,
                    "sector": passage.sector or "Diversified",
                }
        return {
            "company_id": company_id,
            "company_name": company_id,
            "sector": "Diversified",
        }

    def get_company_passages(self, company_id: str) -> dict[str, list[Passage]]:
        """Group indexed passages relevant to ``company_id`` by category."""
        grouped: dict[str, list[Passage]] = {
            "price": [],
            "filing": [],
            "transcript": [],
            "news": [],
            "macro": [],
        }
        for passage in self._passages.values():
            if passage.category == "macro":
                grouped["macro"].append(passage)
            elif passage.company_id == company_id:
                bucket = passage.category if passage.category in grouped else "news"
                grouped[bucket].append(passage)

        for bucket in grouped.values():
            bucket.sort(key=lambda p: (p.date, p.doc_id, p.passage_id))
        return grouped

    def search(
        self,
        query: str,
        company_id: str | None = None,
        categories: set[str] | list[str] | None = None,
        top_k: int = 5,
    ) -> list[Passage]:
        """Retrieve top-k passages matching ``query`` and optional filters."""
        query_tokens = _tokenize(query)
        allowed_categories = {c.lower() for c in categories} if categories else None

        scored: list[tuple[float, Passage]] = []
        for passage in self._passages.values():
            if company_id is not None and passage.company_id not in (company_id, None):
                continue
            if allowed_categories is not None and passage.category not in allowed_categories:
                continue

            doc_tokens = _tokenize(f"{passage.title} {passage.text}")
            overlap = len(query_tokens & doc_tokens)
            if query_tokens and overlap == 0:
                continue
            score = overlap / max(len(query_tokens), 1)
            if company_id is not None and passage.company_id == company_id:
                score += 0.25
            scored.append((score, passage))

        scored.sort(key=lambda pair: (-pair[0], pair[1].date, pair[1].doc_id, pair[1].passage_id))
        return [passage for _, passage in scored[:top_k]]

    @staticmethod
    def _parse_citation(raw_citation: Any) -> tuple[str, str] | None:
        """Normalize supported citation formats into ``(doc_id, passage_id)``."""
        if isinstance(raw_citation, (tuple, list)) and len(raw_citation) == 2:
            doc_id, passage_id = str(raw_citation[0]).strip(), str(raw_citation[1]).strip()
            if doc_id and passage_id:
                return (doc_id, passage_id)
        elif isinstance(raw_citation, dict):
            doc_id = str(raw_citation.get("doc_id", "")).strip()
            passage_id = str(raw_citation.get("passage_id", "")).strip()
            if doc_id and passage_id:
                return (doc_id, passage_id)
        return None

    def verify_citation(self, raw_citation: Any) -> tuple[bool, str]:
        """Verify that ``raw_citation`` resolves to a verified indexed passage."""
        parsed = self._parse_citation(raw_citation)
        if parsed is None:
            return False, "missing_or_malformed_citation"
        doc_id, passage_id = parsed
        passage = self._passages.get((doc_id, passage_id))
        if passage is None:
            return False, f"unknown_citation:{doc_id}/{passage_id}"
        if not passage.verified:
            return False, f"unverified_passage:{doc_id}/{passage_id}"
        return True, "valid"

    def filter_verified_claims(
        self,
        claims: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Drop any claim lacking a valid ``(doc_id, passage_id)`` citation in the index."""
        accepted: list[dict[str, Any]] = []
        dropped: list[dict[str, Any]] = []

        for claim in claims:
            raw_citation = claim.get("citation")
            if raw_citation is None and ("doc_id" in claim or "passage_id" in claim):
                raw_citation = (claim.get("doc_id", ""), claim.get("passage_id", ""))

            is_valid, reason = self.verify_citation(raw_citation)
            if not is_valid:
                dropped_entry = dict(claim)
                dropped_entry["drop_reason"] = reason
                dropped.append(dropped_entry)
                continue

            parsed = self._parse_citation(raw_citation)
            assert parsed is not None
            normalized = dict(claim)
            normalized["citation"] = [parsed[0], parsed[1]]
            normalized["doc_id"] = parsed[0]
            normalized["passage_id"] = parsed[1]
            accepted.append(normalized)

        return accepted, dropped
