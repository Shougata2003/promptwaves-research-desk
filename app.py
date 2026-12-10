"""Hardened stdlib HTTP server for the accessible PromptWaves web UI and live shock API."""

from __future__ import annotations

import html
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import re
import threading
import time
import tracemalloc
from typing import Any
from urllib.parse import unquote

from main import bootstrap_sample_data, run_full_pipeline
from src.agents import (
    CompanyForecast,
    apply_live_market_shock,
    compute_pre_cutoff_brier_score,
    run_research_debate,
)
from src.config import ServerConfig
from src.exceptions import DataValidationError, SecurityViolationError
from src.explainer import explain_for_retail_investor
from src.portfolio import build_paper_portfolio
from src.retriever import EvidenceIndex


LOGGER = logging.getLogger("promptwaves.app")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SERVER_CONFIG = ServerConfig()
MAX_BODY_BYTES = DEFAULT_SERVER_CONFIG.max_body_bytes
_BPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*bps\b", re.IGNORECASE)

SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    (
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'",
    ),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "strict-origin-when-cross-origin"),
    ("Permissions-Policy", "geolocation=(), microphone=(), camera=()"),
)

CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


def sanitize_shock_value(value: Any) -> Any:
    """Recursively HTML-escape string inputs to neutralize XSS payloads."""
    if isinstance(value, str):
        return html.escape(value, quote=True)
    if isinstance(value, list):
        return [sanitize_shock_value(item) for item in value]
    if isinstance(value, dict):
        return {
            html.escape(str(k), quote=True): sanitize_shock_value(v)
            for k, v in value.items()
        }
    return value


def resolve_static_path(raw_path: str, web_root: Path) -> Path:
    """Resolve a static URL path strictly inside ``web_root``.

    Args:
        raw_path: Raw HTTP request path.
        web_root: Canonical root directory for static web assets.

    Returns:
        Canonical file path inside ``web_root``.

    Raises:
        SecurityViolationError: If traversal or escaping ``web_root`` is attempted.
    """
    clean_path = unquote(raw_path.split("?", 1)[0])
    if "\\" in clean_path or any(part == ".." for part in clean_path.split("/")):
        raise SecurityViolationError("Path traversal sequence rejected.")

    relative = "index.html" if clean_path in ("", "/") else clean_path.lstrip("/")
    resolved_root = web_root.resolve()
    candidate = (resolved_root / relative).resolve()
    if not candidate.is_relative_to(resolved_root):
        raise SecurityViolationError("Resolved path escapes web directory.")
    return candidate


def _infer_source_metadata(raw: dict[str, Any]) -> tuple[str, bool, str | None]:
    """Infer ``(source_type, verified, company_id)`` from UI or backend shock schemas."""
    company_id = raw.get("company_id") if "company_id" in raw else raw.get("ticker")
    if isinstance(company_id, str):
        company_id = company_id.strip() or None

    if "source_type" in raw:
        return str(raw["source_type"]), bool(raw.get("verified", False)), company_id

    source_name = str(raw.get("source") or "").strip().lower()
    if any(tag in source_name for tag in ("rbi", "official", "central_bank", "macro")):
        return "macro_event", bool(raw.get("verified", True)), None
    if any(tag in source_name for tag in ("exchange", "sebi", "nse", "filing")):
        return "verified_news", bool(raw.get("verified", True)), company_id
    return "social_rumour", bool(raw.get("verified", False)), company_id


def _normalize_shock_event(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize UI ``{item_id, ticker, source, text}`` or canonical shock payloads."""
    escaped = sanitize_shock_value(raw)
    source_type, verified, company_id = _infer_source_metadata(escaped)
    text = str(escaped.get("text") or "").strip()
    doc_id = str(escaped.get("doc_id") or escaped.get("item_id") or "LIVE_SHOCK_001").strip()
    passage_id = str(escaped.get("passage_id") or "P1").strip()
    title = str(escaped.get("title") or f"{escaped.get('source', source_type)}: {text[:72]}").strip()

    metrics = dict(escaped.get("metrics") or {})
    if source_type == "macro_event" and "repo_rate_change_bps" not in metrics:
        bps_match = _BPS_RE.search(text)
        if bps_match:
            metrics["repo_rate_change_bps"] = float(bps_match.group(1))

    return {
        "doc_id": doc_id,
        "passage_id": passage_id,
        "company_id": company_id,
        "source_type": source_type,
        "category": str(escaped.get("category") or ("macro" if source_type == "macro_event" else "news")),
        "date": str(escaped.get("date") or "2024-09-25"),
        "verified": verified,
        "title": title,
        "text": text,
        "metrics": metrics,
    }


def _extract_shock_events(body: Any) -> tuple[list[dict[str, Any]], str | None]:
    if isinstance(body, list):
        raw_events = [item for item in body if isinstance(item, dict)]
    elif isinstance(body, dict) and isinstance(body.get("events"), list):
        raw_events = [item for item in body["events"] if isinstance(item, dict)]
    elif isinstance(body, dict):
        raw_events = [body]
    else:
        raise DataValidationError("Request body must be a JSON object or list of event objects.")

    if not raw_events:
        raise DataValidationError("At least one shock event object is required.")

    target_ticker = raw_events[0].get("ticker") or raw_events[0].get("company_id")
    normalized = [_normalize_shock_event(event) for event in raw_events]
    return normalized, str(target_ticker).strip() if target_ticker else None


def _forecast_to_ui_entry(forecast: dict[str, Any]) -> dict[str, Any]:
    transcript: list[dict[str, Any]] = []
    for c in forecast.get("bull_claims", []):
        transcript.append(
            {
                "agent": c.get("agent", "BullAnalyst"),
                "stance": "BULLISH",
                "doc_id": c.get("doc_id"),
                "passage_id": c.get("passage_id"),
                "point": c.get("summary", ""),
            }
        )
    for c in forecast.get("bear_claims", []):
        transcript.append(
            {
                "agent": c.get("agent", "BearAnalyst"),
                "stance": "BEARISH",
                "doc_id": c.get("doc_id"),
                "passage_id": c.get("passage_id"),
                "point": c.get("summary", ""),
            }
        )
    for c in forecast.get("macro_claims", []):
        stance = "NEUTRAL_POSITIVE" if c.get("stance") == "macro_tailwind" else "MACRO_RISK"
        transcript.append(
            {
                "agent": c.get("agent", "MacroRiskAnalyst"),
                "stance": stance,
                "doc_id": c.get("doc_id"),
                "passage_id": c.get("passage_id"),
                "point": c.get("summary", ""),
            }
        )

    prob = float(forecast.get("calibrated_probability", 0.5))
    return {
        "ticker": forecast["company_id"],
        "sector": forecast["sector"],
        "direction": "OUTPERFORM_INDEX_4W" if prob >= 0.50 else "UNDERPERFORM_INDEX_4W",
        "probability_beat_index": prob,
        "debate_transcript": transcript,
    }


def _attach_ui_view_fields(
    payload: dict[str, Any],
    target_ticker: str | None = None,
) -> dict[str, Any]:
    """Add terminal UI keys alongside canonical backend keys without breaking existing clients."""
    post_forecasts = payload.get("post_shock_forecasts", [])
    ui_forecasts = [_forecast_to_ui_entry(f) for f in post_forecasts]
    payload["forecasts"] = ui_forecasts

    post_port = payload.get("post_shock_portfolio", {})
    payload["paper_portfolio"] = {
        "cash_weight": post_port.get("cash_weight", 1.0),
        "positions": [
            {
                "ticker": h["company_id"],
                "sector": h["sector"],
                "probability_beat_index": h["calibrated_probability"],
                "weight": h["weight"],
            }
            for h in post_port.get("holdings", [])
        ],
    }

    baseline_q = payload.get("baseline_sanitization", {}).get("quarantined_items", [])
    shock_info = payload.get("live_market_shock_verification", {})
    shock_q = shock_info.get("quarantined_events", [])
    payload["quarantined_feed_items"] = [
        {
            "item_id": q.get("doc_id", "FEED"),
            "source": q.get("source_type", "unknown"),
            "text": q.get("snippet", ""),
            "security_status": f"Quarantined: {q.get('reason', 'blocked')}",
        }
        for q in (shock_q + baseline_q)
    ]

    langs = payload.get("retail_explainer", {}).get("languages", {})
    payload["languages"] = {
        "en": [langs.get("en", {}).get("full_plain_language_brief", "")],
        "hi": [langs.get("hi", {}).get("full_plain_language_brief", "")],
    }

    accepted_ids = shock_info.get("accepted_doc_ids", [])
    payload["shock_accepted"] = bool(accepted_ids)
    if accepted_ids:
        payload["security_action"] = (
            f"Verified macro/news event accepted ({', '.join(accepted_ids)}); "
            "agent debate and forecasts updated."
        )
    elif shock_q:
        reasons = ", ".join(f"{q['doc_id']} ({q['reason']})" for q in shock_q)
        filings = shock_info.get("verified_filings_checked", [])
        filing_note = f" Checked filings: {filings[0]['citation']}." if filings else ""
        payload["security_action"] = f"Blocked & quarantined: {reasons}.{filing_note}"

    focus_ticker = target_ticker or "Company A17"
    updated_fc = next((f for f in ui_forecasts if f["ticker"] == focus_ticker), None)
    if updated_fc is None and ui_forecasts:
        updated_fc = ui_forecasts[0]
    if updated_fc is not None:
        payload["updated_forecast"] = updated_fc

    return payload


class ResearchDeskState:
    """Thread-safe holder for baseline index, forecasts, and latest API payload."""

    def __init__(
        self,
        data_dir: Path | str = BASE_DIR / DEFAULT_SERVER_CONFIG.data_dir,
        output_path: Path | str = BASE_DIR / DEFAULT_SERVER_CONFIG.output_path,
    ) -> None:
        """Load baseline evidence, run baseline debate, and cache initial JSON payload."""
        self.data_dir = Path(data_dir)
        self.output_path = Path(output_path)
        self._lock = threading.Lock()

        bootstrap_sample_data(self.data_dir)
        self.baseline_retriever = EvidenceIndex()
        self.baseline_retriever.load_from_directory(self.data_dir)
        self.baseline_forecasts: list[CompanyForecast] = run_research_debate(self.baseline_retriever)
        self.brier_metrics = compute_pre_cutoff_brier_score(
            self.baseline_forecasts, self.baseline_retriever
        )

        loaded = self._load_existing_payload()
        if loaded is not None and "rubric_metrics" in loaded:
            base_payload = loaded
        else:
            base_payload = run_full_pipeline(data_dir=self.data_dir, output_path=self.output_path)
        self.latest_payload: dict[str, Any] = _attach_ui_view_fields(base_payload)

    def _load_existing_payload(self) -> dict[str, Any] | None:
        if not self.output_path.exists():
            return None
        with self.output_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None

    def get_results(self) -> dict[str, Any]:
        """Return a shallow copy of the latest full research desk payload."""
        with self._lock:
            return dict(self.latest_payload)

    def apply_shock_payload(self, body: Any) -> dict[str, Any]:
        """Evaluate sanitized incoming shock event(s) against the baseline index."""
        events, target_ticker = _extract_shock_events(body)
        with self._lock:
            started = not tracemalloc.is_tracing()
            tracemalloc.start() if started else tracemalloc.reset_peak()
            t0 = time.perf_counter()

            shock_result = apply_live_market_shock(
                retriever=self.baseline_retriever,
                shock_events=events,
                baseline_forecasts=self.baseline_forecasts,
            )
            post_forecasts = shock_result["post_shock_forecasts"]
            post_portfolio = build_paper_portfolio(post_forecasts)
            explainer = explain_for_retail_investor(post_forecasts, post_portfolio, shock_result=shock_result)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            current_mem, peak_mem = tracemalloc.get_traced_memory()
            if started:
                tracemalloc.stop()

            post_retriever: EvidenceIndex = shock_result["updated_retriever"]
            peak_kb = round(peak_mem / 1024.0, 2)
            tokens = post_retriever.estimate_token_count()
            updated = dict(self.latest_payload)
            updated["indexed_passage_count_post_shock"] = len(post_retriever)
            updated["live_market_shock_verification"] = {
                "sanitization": shock_result["sanitization"],
                "accepted_doc_ids": [item["doc_id"] for item in shock_result["accepted_shocks"]],
                "quarantined_events": shock_result["quarantined_shocks"],
                "verified_filings_checked": shock_result["verified_filings_checked"],
                "probability_deltas": shock_result["probability_deltas"],
            }
            updated["post_shock_forecasts"] = [f.to_dict() for f in post_forecasts]
            updated["post_shock_portfolio"] = post_portfolio
            updated["retail_explainer"] = explainer
            updated["rubric_metrics"] = {
                "brier_score": self.brier_metrics["brier_score"],
                "brier_skill_score": self.brier_metrics["brier_skill_score"],
                "evaluated_companies": self.brier_metrics["evaluated_companies"],
                "estimated_sharpe_ratio": post_portfolio["estimated_sharpe_ratio"],
                "stressed_drawdown_estimate": post_portfolio["stressed_drawdown_estimate"],
                "latency_ms": elapsed_ms,
                "peak_memory_kb": peak_kb,
                "token_count_estimate": tokens,
                "estimated_run_cost_usd": 0.0,
            }
            updated["performance_metrics"] = {
                "execution_latency_ms": {"live_shock_request_ms": elapsed_ms, "total_pipeline_ms": elapsed_ms},
                "latency_ms": elapsed_ms,
                "memory_usage": {"current_memory_kb": round(current_mem / 1024.0, 2), "peak_memory_kb": peak_kb},
                "peak_memory_kb": peak_kb,
                "token_count_estimate": tokens,
                "estimated_run_cost_usd": 0.0,
                "cache_metrics": {
                    "baseline_retriever": self.baseline_retriever.get_cache_metrics(),
                    "post_shock_retriever": post_retriever.get_cache_metrics(),
                },
            }
            self.latest_payload = _attach_ui_view_fields(updated, target_ticker=target_ticker)
            return dict(self.latest_payload)


def _make_handler(
    state: ResearchDeskState,
    web_root: Path,
    max_body_bytes: int,
) -> type[BaseHTTPRequestHandler]:
    class ResearchDeskHandler(BaseHTTPRequestHandler):
        """HTTP handler enforcing security headers, body limits, and path containment."""

        def _write_response(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for header_name, header_val in SECURITY_HEADERS:
                self.send_header(header_name, header_val)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._write_response(status, "application/json; charset=utf-8", raw)

        def _parse_json_body(self) -> Any:
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                raise SecurityViolationError("Content-Type must be application/json.")
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise DataValidationError("Invalid Content-Length header.") from exc
            if content_length <= 0:
                raise DataValidationError("Request body must not be empty.")
            if content_length > max_body_bytes:
                raise OverflowError(f"Request body exceeds {max_body_bytes} byte limit.")
            raw_body = self.rfile.read(content_length)
            if len(raw_body) > max_body_bytes:
                raise OverflowError(f"Request body exceeds {max_body_bytes} byte limit.")
            return json.loads(raw_body.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            """Serve static web UI assets and GET /api/results safely."""
            try:
                clean_path = self.path.split("?", 1)[0]
                if clean_path == "/api/results":
                    self._send_json(HTTPStatus.OK, state.get_results())
                    return
                target = resolve_static_path(self.path, web_root)
                if not target.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Resource not found"})
                    return
                mime = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
                self._write_response(HTTPStatus.OK, mime, target.read_bytes())
            except SecurityViolationError:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden path"})
            except Exception:
                LOGGER.exception("Unhandled GET error for path=%s", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})

        def do_POST(self) -> None:  # noqa: N802
            """Handle POST /api/shock with strict Content-Type, size cap, and escaping."""
            clean_path = self.path.split("?", 1)[0]
            if clean_path != "/api/shock":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown route"})
                return
            try:
                parsed = self._parse_json_body()
                updated = state.apply_shock_payload(parsed)
                self._send_json(HTTPStatus.OK, updated)
            except OverflowError as exc:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
            except SecurityViolationError as exc:
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": str(exc)})
            except (UnicodeDecodeError, json.JSONDecodeError, DataValidationError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception:
                LOGGER.exception("Unhandled POST error for path=%s", self.path)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            LOGGER.debug("HTTP %s", format % args)

    return ResearchDeskHandler


def create_server(
    host: str | None = None,
    port: int | None = None,
    data_dir: Path | str = BASE_DIR / DEFAULT_SERVER_CONFIG.data_dir,
    output_path: Path | str = BASE_DIR / DEFAULT_SERVER_CONFIG.output_path,
    web_dir: Path | str = BASE_DIR / DEFAULT_SERVER_CONFIG.web_dir,
    server_config: ServerConfig | None = None,
) -> ThreadingHTTPServer:
    """Create a configured, hardened ``ThreadingHTTPServer`` instance."""
    cfg = server_config or ServerConfig()
    bind_host = cfg.host if host is None else host
    bind_port = cfg.port if port is None else port
    state = ResearchDeskState(data_dir=data_dir, output_path=output_path)
    handler = _make_handler(state, Path(web_dir), cfg.max_body_bytes)
    return ThreadingHTTPServer((bind_host, bind_port), handler)


def main() -> None:
    """Start the accessible local/cloud web server bound to ``0.0.0.0:$PORT``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = ServerConfig()
    server = create_server(server_config=cfg)
    host, port = server.server_address
    LOGGER.info("PromptWaves Accessible Research Desk listening at http://%s:%d", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Shutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
