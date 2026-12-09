"""O(1)-indexed evidence retriever with LRU memoization and (doc_id, passage_id) citation gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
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

TICKER_BUCKETS: tuple[str, ...] = ("price", "filing", "transcript", "news")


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


def _passage_sort_key(passage: Passage) -> tuple[str, str, str]:
    return (passage.date, passage.doc_id, passage.passage_id)


class EvidenceIndex:
    """In-memory retriever with O(1) dictionary indexes, LRU caching, and citation verification."""

    def __init__(self) -> None:
        self._passages: dict[tuple[str, str], Passage] = {}
        self.passages_by_ticker: dict[str, dict[str, list[Passage]]] = {}
        self.macro_passages: list[Passage] = []
        self.market_passages: list[Passage] = []
        self._company_metadata: dict[str, dict[str, str]] = {}
        self._token_index: dict[str, set[tuple[str, str]]] = {}
        self._version: int = 0
        self._init_caches()

    def _init_caches(self) -> None:
        self._cached_company_passages = lru_cache(maxsize=256)(
            self._build_company_passages
        )
        self._cached_search = lru_cache(maxsize=256)(self._compute_search)

    def clear_caches(self) -> None:
        """Invalidate memoized query caches after index updates."""
        self._cached_company_passages.cache_clear()
        self._cached_search.cache_clear()

    def __len__(self) -> int:
        return len(self._passages)

    def _index_passage(self, passage: Passage) -> None:
        """Insert or update ``passage`` across all O(1) lookup structures."""
        key = passage.citation
        already_present = key in self._passages
        self._passages[key] = passage

        if passage.category == "macro":
            if already_present:
                self.macro_passages = [p for p in self.macro_passages if p.citation != key]
            self.macro_passages.append(passage)
        elif passage.company_id:
            cid = passage.company_id
            if cid not in self.passages_by_ticker:
                self.passages_by_ticker[cid] = {bucket: [] for bucket in TICKER_BUCKETS}
            bucket = passage.category if passage.category in TICKER_BUCKETS else "news"
            if already_present:
                self.passages_by_ticker[cid][bucket] = [
                    p for p in self.passages_by_ticker[cid][bucket] if p.citation != key
                ]
            self.passages_by_ticker[cid][bucket].append(passage)

            if cid not in self._company_metadata or passage.company_name:
                self._company_metadata[cid] = {
                    "company_id": cid,
                    "company_name": passage.company_name or cid,
                    "sector": passage.sector or "Diversified",
                }

        if passage.category == "price" or passage.company_id is None:
            if already_present:
                self.market_passages = [p for p in self.market_passages if p.citation != key]
            self.market_passages.append(passage)

        for token in _tokenize(f"{passage.title} {passage.text}"):
            if token not in self._token_index:
                self._token_index[token] = set()
            self._token_index[token].add(key)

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

        touched_tickers: set[str] = set()
        touched_macro = False
        touched_market = False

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
            self._index_passage(passage)

            if passage.category == "macro":
                touched_macro = True
            elif passage.company_id:
                touched_tickers.add(passage.company_id)
            if passage.category == "price" or passage.company_id is None:
                touched_market = True

        if touched_macro:
            self.macro_passages.sort(key=_passage_sort_key)
        if touched_market:
            self.market_passages.sort(key=_passage_sort_key)
        for cid in touched_tickers:
            for bucket_list in self.passages_by_ticker[cid].values():
                bucket_list.sort(key=_passage_sort_key)

        if records:
            self._version += 1
            self.clear_caches()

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
        """Create an independent copy of the index for shock simulation."""
        copy_idx = EvidenceIndex()
        copy_idx._passages = dict(self._passages)
        copy_idx.passages_by_ticker = {
            cid: {bucket: list(plist) for bucket, plist in buckets.items()}
            for cid, buckets in self.passages_by_ticker.items()
        }
        copy_idx.macro_passages = list(self.macro_passages)
        copy_idx.market_passages = list(self.market_passages)
        copy_idx._company_metadata = {
            cid: dict(meta) for cid, meta in self._company_metadata.items()
        }
        copy_idx._token_index = {
            tok: set(keys) for tok, keys in self._token_index.items()
        }
        copy_idx._version = self._version
        return copy_idx

    def get_passage(self, doc_id: str, passage_id: str) -> Passage | None:
        """O(1) fetch of an indexed passage by its ``(doc_id, passage_id)`` key."""
        return self._passages.get((doc_id, passage_id))

    def has_citation(self, doc_id: str, passage_id: str) -> bool:
        """Return True iff ``(doc_id, passage_id)`` exists in the verified index."""
        passage = self._passages.get((doc_id, passage_id))
        return passage is not None and passage.verified

    def list_company_ids(self) -> list[str]:
        """Return sorted unique anonymised company IDs present in the index."""
        return sorted(self.passages_by_ticker.keys())

    def get_company_metadata(self, company_id: str) -> dict[str, str]:
        """O(1) lookup for display alias and sector of ``company_id``."""
        meta = self._company_metadata.get(company_id)
        if meta is not None:
            return dict(meta)
        return {
            "company_id": company_id,
            "company_name": company_id,
            "sector": "Diversified",
        }

    def _build_company_passages(
        self,
        company_id: str,
        version: int,
    ) -> dict[str, tuple[Passage, ...]]:
        """Assemble pre-partitioned immutable passage tuples for LRU caching."""
        del version  # Used as cache key salt on index mutations.
        buckets = self.passages_by_ticker.get(company_id)
        if buckets is None:
            return {
                "price": (),
                "filing": (),
                "transcript": (),
                "news": (),
                "macro": tuple(self.macro_passages),
            }
        return {
            "price": tuple(buckets["price"]),
            "filing": tuple(buckets["filing"]),
            "transcript": tuple(buckets["transcript"]),
            "news": tuple(buckets["news"]),
            "macro": tuple(self.macro_passages),
        }

    def get_company_passages(self, company_id: str) -> dict[str, list[Passage]]:
        """O(1) memoized lookup of passages relevant to ``company_id`` grouped by category."""
        cached = self._cached_company_passages(company_id, self._version)
        return {bucket: list(items) for bucket, items in cached.items()}

    def _compute_search(
        self,
        query: str,
        company_id: str | None,
        categories_key: tuple[str, ...] | None,
        top_k: int,
        version: int,
    ) -> tuple[Passage, ...]:
        del version
        query_tokens = _tokenize(query)
        allowed_categories = set(categories_key) if categories_key else None

        if query_tokens:
            candidate_keys: set[tuple[str, str]] = set()
            for tok in query_tokens:
                candidate_keys.update(self._token_index.get(tok, ()))
            candidates = (self._passages[k] for k in candidate_keys)
        elif company_id is not None:
            grouped = self._cached_company_passages(company_id, self._version)
            candidates = (p for bucket in grouped.values() for p in bucket)
        else:
            candidates = self._passages.values()

        scored: list[tuple[float, Passage]] = []
        for passage in candidates:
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
        return tuple(passage for _, passage in scored[:top_k])

    def search(
        self,
        query: str,
        company_id: str | None = None,
        categories: set[str] | list[str] | None = None,
        top_k: int = 5,
    ) -> list[Passage]:
        """Retrieve top-k passages matching ``query`` using inverted index + LRU cache."""
        categories_key = tuple(sorted(c.lower() for c in categories)) if categories else None
        return list(
            self._cached_search(query, company_id, categories_key, top_k, self._version)
        )

    def get_cache_metrics(self) -> dict[str, Any]:
        """Return LRU cache hit/miss statistics and O(1) index cardinality."""
        cp_info = self._cached_company_passages.cache_info()
        sr_info = self._cached_search.cache_info()
        total_hits = cp_info.hits + sr_info.hits
        total_misses = cp_info.misses + sr_info.misses
        total_lookups = total_hits + total_misses
        return {
            "company_lookup_cache": {
                "hits": cp_info.hits,
                "misses": cp_info.misses,
                "maxsize": cp_info.maxsize,
                "currsize": cp_info.currsize,
            },
            "search_cache": {
                "hits": sr_info.hits,
                "misses": sr_info.misses,
                "maxsize": sr_info.maxsize,
                "currsize": sr_info.currsize,
            },
            "total_hits": total_hits,
            "total_misses": total_misses,
            "hit_rate": round(total_hits / total_lookups, 4) if total_lookups else 0.0,
            "index_counts": {
                "total_passages": len(self._passages),
                "tickers_indexed": len(self.passages_by_ticker),
                "macro_passages": len(self.macro_passages),
                "market_passages": len(self.market_passages),
            },
        }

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
