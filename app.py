"""Hardened stdlib HTTP server for the accessible PromptWaves web UI and live shock API."""

from __future__ import annotations

import html
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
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


def _extract_shock_events(body: Any) -> list[dict[str, Any]]:
    if isinstance(body, list):
        events = [item for item in body if isinstance(item, dict)]
    elif isinstance(body, dict) and isinstance(body.get("events"), list):
        events = [item for item in body["events"] if isinstance(item, dict)]
    elif isinstance(body, dict):
        events = [body]
    else:
        raise DataValidationError("Request body must be a JSON object or list of event objects.")

    if not events:
        raise DataValidationError("At least one shock event object is required.")
    return [sanitize_shock_value(event) for event in events]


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
            self.latest_payload: dict[str, Any] = loaded
        else:
            self.latest_payload = run_full_pipeline(data_dir=self.data_dir, output_path=self.output_path)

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
        events = _extract_shock_events(body)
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
            self.latest_payload = updated
            return dict(updated)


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
