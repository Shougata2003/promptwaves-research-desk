"""O(1)-indexed retriever supporting CSV/JSON/JSONL ingestion, LRU caching, and citation gating."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

from src.exceptions import SecurityViolationError
from src.sanitizer import SanitizationReport, sanitize_inputs


TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".json", ".jsonl", ".csv"})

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

NUMERIC_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "excess_return_4w_pct",
        "volatility_4w_pct",
        "stressed_drawdown_pct",
        "scaled_price",
        "scaled_volume",
        "revenue_growth_yoy_pct",
        "ebitda_margin_change_bps",
        "pe_premium_pct",
        "debt_to_equity",
        "repo_rate_change_bps",
        "cpi_yoy_pct",
        "gdp_growth_pct",
        "pre_cutoff_beat_index",
    }
)


@dataclass(frozen=True)
class Passage:
    """An indexed, sanitized evidence passage keyed by ``(doc_id, passage_id)``."""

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


def _parse_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "verified"}


def _normalize_csv_row(row: dict[str, Any], filename: str, row_idx: int) -> dict[str, Any]:
    """Normalize a flat CSV dictionary into the canonical EvidenceIndex record schema."""
    doc_id = str(row.get("doc_id") or f"{Path(filename).stem.upper()}_{row_idx}").strip()
    passage_id = str(row.get("passage_id") or "P1").strip()
    company_id = (row.get("company_id") or row.get("ticker") or row.get("company") or "").strip() or None
    text = str(row.get("text") or row.get("content") or row.get("body") or row.get("summary") or "").strip()

    metrics: dict[str, Any] = {}
    if isinstance(row.get("metrics"), str) and row["metrics"].strip():
        try:
            parsed_metrics = json.loads(row["metrics"])
            if isinstance(parsed_metrics, dict):
                metrics.update(parsed_metrics)
        except json.JSONDecodeError:
            pass
    for key in NUMERIC_METRIC_KEYS:
        val = row.get(key)
        if val not in (None, ""):
            try:
                metrics[key] = float(val)
            except (TypeError, ValueError):
                continue

    return {
        "doc_id": doc_id,
        "passage_id": passage_id,
        "company_id": company_id,
        "company_name": (row.get("company_name") or company_id or None),
        "sector": (row.get("sector") or ("Macro" if company_id is None else "Diversified")).strip(),
        "source_type": str(row.get("source_type") or "verified_news").strip(),
        "category": str(row.get("category") or "").strip(),
        "title": str(row.get("title") or row.get("headline") or f"{doc_id} Record").strip(),
        "text": text,
        "date": str(row.get("date") or row.get("shifted_date") or "").strip(),
        "verified": _parse_bool(row.get("verified", True)),
        "metrics": metrics,
    }


def _read_contained_records(file_path: Path, base_dir: Path) -> list[dict[str, Any]]:
    """Read JSON, JSONL, or CSV records while enforcing canonical ``base_dir`` containment."""
    resolved_file = file_path.resolve()
    if not resolved_file.is_relative_to(base_dir):
        raise SecurityViolationError(f"Path traversal blocked outside data dir: {file_path}")

    suffix = resolved_file.suffix.lower()
    if suffix == ".json":
        with resolved_file.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict) and isinstance(payload.get("records"), list):
            return [item for item in payload["records"] if isinstance(item, dict)]
        return []

    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with resolved_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    records.append(obj)
        return records

    if suffix == ".csv":
        with resolved_file.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            return [
                _normalize_csv_row(dict(row), resolved_file.name, idx)
                for idx, row in enumerate(reader, start=1)
            ]

    return []


def _item_to_passage(item: dict[str, Any]) -> Passage | None:
    """Convert a sanitized dictionary record into a ``Passage`` if required keys exist."""
    doc_id = str(item.get("doc_id", "")).strip()
    passage_id = str(item.get("passage_id", "")).strip()
    text = str(item.get("text") or item.get("content") or item.get("summary") or "").strip()
    if not doc_id or not passage_id or not text:
        return None

    source_type = str(item.get("source_type", "verified_news")).strip().lower()
    category = str(item.get("category") or SOURCE_TO_CATEGORY.get(source_type, "news")).strip().lower()
    company_id = item.get("company_id") or item.get("ticker")
    if isinstance(company_id, str):
        company_id = company_id.strip() or None

    return Passage(
        doc_id=doc_id,
        passage_id=passage_id,
        company_id=company_id,
        company_name=item.get("company_name") or company_id,
        sector=item.get("sector"),
        category=category,
        source_type=source_type,
        title=str(item.get("title") or item.get("headline") or "").strip(),
        text=text,
        date=str(item.get("date") or item.get("shifted_date") or "").strip(),
        verified=bool(item.get("verified", False)),
        metrics=dict(item.get("metrics") or {}),
    )


class EvidenceIndex:
    """In-memory retriever with O(1) dictionary indexes, LRU caching, and citation verification."""

    def __init__(self) -> None:
        """Initialize empty O(1) index tables and LRU memoized accessors."""
        self._passages: dict[tuple[str, str], Passage] = {}
        self.passages_by_ticker: dict[str, dict[str, list[Passage]]] = {}
        self.macro_passages: list[Passage] = []
        self.market_passages: list[Passage] = []
        self._company_metadata: dict[str, dict[str, str]] = {}
        self._token_index: dict[str, set[tuple[str, str]]] = {}
        self._version: int = 0
        self._cached_company_passages = lru_cache(maxsize=256)(self._build_company_passages)
        self._cached_search = lru_cache(maxsize=256)(self._compute_search)

    def clear_caches(self) -> None:
        """Invalidate memoized query caches after index updates."""
        self._cached_company_passages.cache_clear()
        self._cached_search.cache_clear()

    def __len__(self) -> int:
        return len(self._passages)

    def _upsert_ticker_passage(self, passage: Passage, replace: bool) -> None:
        cid = passage.company_id
        if not cid:
            return
        if cid not in self.passages_by_ticker:
            self.passages_by_ticker[cid] = {bucket: [] for bucket in TICKER_BUCKETS}
        bucket = passage.category if passage.category in TICKER_BUCKETS else "news"
        if replace:
            self.passages_by_ticker[cid][bucket] = [
                p for p in self.passages_by_ticker[cid][bucket] if p.citation != passage.citation
            ]
        self.passages_by_ticker[cid][bucket].append(passage)
        if cid not in self._company_metadata or passage.company_name:
            self._company_metadata[cid] = {
                "company_id": cid,
                "company_name": passage.company_name or cid,
                "sector": passage.sector or "Diversified",
            }

    def _index_passage(self, passage: Passage) -> None:
        key = passage.citation
        replace = key in self._passages
        self._passages[key] = passage

        if passage.category == "macro":
            if replace:
                self.macro_passages = [p for p in self.macro_passages if p.citation != key]
            self.macro_passages.append(passage)
        else:
            self._upsert_ticker_passage(passage, replace)

        if passage.category == "price" or passage.company_id is None:
            if replace:
                self.market_passages = [p for p in self.market_passages if p.citation != key]
            self.market_passages.append(passage)

        for token in _tokenize(f"{passage.title} {passage.text}"):
            self._token_index.setdefault(token, set()).add(key)

    def _sort_touched(self, tickers: set[str], macro: bool, market: bool) -> None:
        if macro:
            self.macro_passages.sort(key=_passage_sort_key)
        if market:
            self.market_passages.sort(key=_passage_sort_key)
        for cid in tickers:
            for bucket_list in self.passages_by_ticker[cid].values():
                bucket_list.sort(key=_passage_sort_key)

    def add_items(self, items: list[dict[str, Any]], sanitize: bool = True) -> SanitizationReport:
        """Sanitize (by default) and index records under ``(doc_id, passage_id)``.

        Args:
            items: Raw evidence dictionaries.
            sanitize: Whether to pass inputs through ``sanitize_inputs`` before indexing.

        Returns:
            SanitizationReport summarizing accepted and quarantined items.
        """
        report = (
            sanitize_inputs(items)
            if sanitize
            else SanitizationReport(clean_items=list(items), quarantined_items=[])
        )
        touched_tickers: set[str] = set()
        touched_macro = False
        touched_market = False

        for item in report.clean_items:
            passage = _item_to_passage(item)
            if passage is None:
                continue
            self._index_passage(passage)
            touched_macro = touched_macro or passage.category == "macro"
            touched_market = touched_market or passage.category == "price" or passage.company_id is None
            if passage.category != "macro" and passage.company_id:
                touched_tickers.add(passage.company_id)

        self._sort_touched(touched_tickers, touched_macro, touched_market)
        if report.clean_items:
            self._version += 1
            self.clear_caches()
        return report

    def load_from_directory(self, data_dir: Path | str) -> SanitizationReport:
        """Load JSON, JSONL, and CSV files inside ``data_dir`` with path containment checks.

        Args:
            data_dir: Directory containing anonymised local dataset files.

        Returns:
            SanitizationReport for all loaded records.

        Raises:
            SecurityViolationError: If any candidate file resolves outside ``data_dir``.
        """
        base_dir = Path(data_dir).resolve()
        if not base_dir.exists():
            return SanitizationReport()

        all_items: list[dict[str, Any]] = []
        candidates = sorted(
            p for p in base_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        for file_path in candidates:
            all_items.extend(_read_contained_records(file_path, base_dir))
        return self.add_items(all_items, sanitize=True)

    def clone(self) -> EvidenceIndex:
        """Create an independent copy of the index for isolated shock simulation."""
        copy_idx = EvidenceIndex()
        copy_idx._passages = dict(self._passages)
        copy_idx.passages_by_ticker = {
            cid: {bucket: list(plist) for bucket, plist in buckets.items()}
            for cid, buckets in self.passages_by_ticker.items()
        }
        copy_idx.macro_passages = list(self.macro_passages)
        copy_idx.market_passages = list(self.market_passages)
        copy_idx._company_metadata = {cid: dict(m) for cid, m in self._company_metadata.items()}
        copy_idx._token_index = {tok: set(keys) for tok, keys in self._token_index.items()}
        copy_idx._version = self._version
        return copy_idx

    def get_passage(self, doc_id: str, passage_id: str) -> Passage | None:
        """Fetch an indexed passage in O(1) by ``(doc_id, passage_id)``."""
        return self._passages.get((doc_id, passage_id))

    def has_citation(self, doc_id: str, passage_id: str) -> bool:
        """Return True iff ``(doc_id, passage_id)`` exists in the verified index."""
        passage = self._passages.get((doc_id, passage_id))
        return passage is not None and passage.verified

    def list_company_ids(self) -> list[str]:
        """Return sorted unique anonymised company IDs present in the index."""
        return sorted(self.passages_by_ticker.keys())

    def get_company_metadata(self, company_id: str) -> dict[str, str]:
        """Return display alias and sector for ``company_id`` in O(1)."""
        meta = self._company_metadata.get(company_id)
        if meta is not None:
            return dict(meta)
        return {"company_id": company_id, "company_name": company_id, "sector": "Diversified"}

    def _build_company_passages(
        self,
        company_id: str,
        version: int,
    ) -> dict[str, tuple[Passage, ...]]:
        del version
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
        """Return O(1) memoized passages relevant to ``company_id`` grouped by category."""
        cached = self._cached_company_passages(company_id, self._version)
        return {bucket: list(items) for bucket, items in cached.items()}

    def _candidate_passages(
        self,
        query_tokens: set[str],
        company_id: str | None,
    ) -> list[Passage]:
        if query_tokens:
            keys: set[tuple[str, str]] = set()
            for tok in query_tokens:
                keys.update(self._token_index.get(tok, ()))
            return [self._passages[k] for k in keys]
        if company_id is not None:
            grouped = self._cached_company_passages(company_id, self._version)
            return [p for bucket in grouped.values() for p in bucket]
        return list(self._passages.values())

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
        allowed = set(categories_key) if categories_key else None
        scored: list[tuple[float, Passage]] = []

        for passage in self._candidate_passages(query_tokens, company_id):
            if company_id is not None and passage.company_id not in (company_id, None):
                continue
            if allowed is not None and passage.category not in allowed:
                continue
            overlap = len(query_tokens & _tokenize(f"{passage.title} {passage.text}"))
            if query_tokens and overlap == 0:
                continue
            score = overlap / max(len(query_tokens), 1) + (
                0.25 if company_id is not None and passage.company_id == company_id else 0.0
            )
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
        """Retrieve top-k passages matching ``query`` via inverted index and LRU cache."""
        categories_key = tuple(sorted(c.lower() for c in categories)) if categories else None
        return list(self._cached_search(query, company_id, categories_key, top_k, self._version))

    def estimate_token_count(self) -> int:
        """Estimate total processed tokens across all indexed passages."""
        words = sum(len(f"{p.title} {p.text}".split()) for p in self._passages.values())
        return int(round(words * 1.3))

    def get_cache_metrics(self) -> dict[str, Any]:
        """Return LRU cache hit/miss statistics and O(1) index cardinality."""
        cp_info = self._cached_company_passages.cache_info()
        sr_info = self._cached_search.cache_info()
        total_hits = cp_info.hits + sr_info.hits
        total_misses = cp_info.misses + sr_info.misses
        total = total_hits + total_misses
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
            "hit_rate": round(total_hits / total, 4) if total else 0.0,
            "index_counts": {
                "total_passages": len(self._passages),
                "tickers_indexed": len(self.passages_by_ticker),
                "macro_passages": len(self.macro_passages),
                "market_passages": len(self.market_passages),
            },
        }

    @staticmethod
    def _parse_citation(raw_citation: Any) -> tuple[str, str] | None:
        if isinstance(raw_citation, (tuple, list)) and len(raw_citation) == 2:
            doc_id, passage_id = str(raw_citation[0]).strip(), str(raw_citation[1]).strip()
            return (doc_id, passage_id) if doc_id and passage_id else None
        if isinstance(raw_citation, dict):
            doc_id = str(raw_citation.get("doc_id", "")).strip()
            passage_id = str(raw_citation.get("passage_id", "")).strip()
            return (doc_id, passage_id) if doc_id and passage_id else None
        return None

    def verify_citation(self, raw_citation: Any) -> tuple[bool, str]:
        """Verify that ``raw_citation`` resolves to a verified indexed passage."""
        parsed = self._parse_citation(raw_citation)
        if parsed is None:
            return False, "missing_or_malformed_citation"
        passage = self._passages.get(parsed)
        if passage is None:
            return False, f"unknown_citation:{parsed[0]}/{parsed[1]}"
        if not passage.verified:
            return False, f"unverified_passage:{parsed[0]}/{parsed[1]}"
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
                dropped.append({**claim, "drop_reason": reason})
                continue

            parsed = self._parse_citation(raw_citation)
            assert parsed is not None
            accepted.append(
                {**claim, "citation": [parsed[0], parsed[1]], "doc_id": parsed[0], "passage_id": parsed[1]}
            )

        return accepted, dropped
