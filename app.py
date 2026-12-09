"""Zero-dependency HTTP server for the accessible PromptWaves web UI and live shock API."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import tracemalloc
from typing import Any

from main import bootstrap_sample_data, run_full_pipeline
from src.agents import CompanyForecast, apply_live_market_shock, run_research_debate
from src.explainer import explain_for_retail_investor
from src.portfolio import build_paper_portfolio
from src.retriever import EvidenceIndex


BASE_DIR = Path(__file__).resolve().parent
WEB_INDEX_PATH = BASE_DIR / "web" / "index.html"
MAX_BODY_BYTES = 1_048_576  # 1 MB request body limit


class ResearchDeskState:
    """Thread-safe holder for baseline index, forecasts, and latest API payload."""

    def __init__(
        self,
        data_dir: Path | str = BASE_DIR / "data",
        output_path: Path | str = BASE_DIR / "outputs" / "forecast_and_portfolio.json",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.output_path = Path(output_path)
        self._lock = threading.Lock()

        bootstrap_sample_data(self.data_dir)
        self.baseline_retriever = EvidenceIndex()
        self.baseline_retriever.load_from_directory(self.data_dir)
        self.baseline_forecasts: list[CompanyForecast] = run_research_debate(
            self.baseline_retriever
        )

        if self.output_path.exists():
            with self.output_path.open("r", encoding="utf-8") as handle:
                self.latest_payload: dict[str, Any] = json.load(handle)
        else:
            self.latest_payload = run_full_pipeline(
                data_dir=self.data_dir,
                output_path=self.output_path,
            )

    def get_results(self) -> dict[str, Any]:
        """Return the latest full research desk payload."""
        with self._lock:
            return dict(self.latest_payload)

    def apply_shock_payload(self, body: dict[str, Any] | list[dict[str, Any]]) -> dict[str, Any]:
        """Evaluate incoming shock event(s) against the sanitized baseline index."""
        if isinstance(body, list):
            events = [item for item in body if isinstance(item, dict)]
        elif isinstance(body, dict) and isinstance(body.get("events"), list):
            events = [item for item in body["events"] if isinstance(item, dict)]
        elif isinstance(body, dict):
            events = [body]
        else:
            raise ValueError("Request body must be a JSON object or list of event objects.")

        if not events:
            raise ValueError("At least one shock event is required.")

        with self._lock:
            started_tracing = not tracemalloc.is_tracing()
            if started_tracing:
                tracemalloc.start()
            else:
                tracemalloc.reset_peak()

            t0 = time.perf_counter()
            shock_result = apply_live_market_shock(
                retriever=self.baseline_retriever,
                shock_events=events,
                baseline_forecasts=self.baseline_forecasts,
            )
            post_forecasts = shock_result["post_shock_forecasts"]
            post_portfolio = build_paper_portfolio(post_forecasts)
            retail_explainer = explain_for_retail_investor(
                forecasts=post_forecasts,
                portfolio=post_portfolio,
                shock_result=shock_result,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            current_mem, peak_mem = tracemalloc.get_traced_memory()
            if started_tracing:
                tracemalloc.stop()

            post_retriever: EvidenceIndex = shock_result["updated_retriever"]
            updated = dict(self.latest_payload)
            updated["indexed_passage_count_post_shock"] = len(post_retriever)
            updated["live_market_shock_verification"] = {
                "sanitization": shock_result["sanitization"],
                "accepted_doc_ids": [item["doc_id"] for item in shock_result["accepted_shocks"]],
                "quarantined_events": shock_result["quarantined_shocks"],
                "probability_deltas": shock_result["probability_deltas"],
            }
            updated["post_shock_forecasts"] = [f.to_dict() for f in post_forecasts]
            updated["post_shock_portfolio"] = post_portfolio
            updated["retail_explainer"] = retail_explainer
            updated["performance_metrics"] = {
                "execution_latency_ms": {"live_shock_request_ms": elapsed_ms, "total_pipeline_ms": elapsed_ms},
                "memory_usage": {
                    "current_memory_kb": round(current_mem / 1024.0, 2),
                    "peak_memory_kb": round(peak_mem / 1024.0, 2),
                },
                "cache_metrics": {
                    "baseline_retriever": self.baseline_retriever.get_cache_metrics(),
                    "post_shock_retriever": post_retriever.get_cache_metrics(),
                },
            }
            self.latest_payload = updated
            return dict(updated)


def _make_handler(state: ResearchDeskState, web_path: Path) -> type[BaseHTTPRequestHandler]:
    class ResearchDeskHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                if not web_path.exists():
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": "web/index.html not found"},
                    )
                    return
                self._send_html(web_path.read_bytes())
                return

            if path == "/api/results":
                self._send_json(HTTPStatus.OK, state.get_results())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/api/shock":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return

            if content_length <= 0 or content_length > MAX_BODY_BYTES:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Request body missing or exceeds 1 MB limit"},
                )
                return

            raw_body = self.rfile.read(content_length)
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                updated = state.apply_shock_payload(parsed)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.OK, updated)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep server output concise and quiet during tests.
            return

    return ResearchDeskHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    data_dir: Path | str = BASE_DIR / "data",
    output_path: Path | str = BASE_DIR / "outputs" / "forecast_and_portfolio.json",
    web_path: Path | str = WEB_INDEX_PATH,
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` instance."""
    state = ResearchDeskState(data_dir=data_dir, output_path=output_path)
    handler = _make_handler(state, Path(web_path))
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    """Run the local accessible web server."""
    server = create_server(host="127.0.0.1", port=8000)
    host, port = server.server_address
    print(f"PromptWaves Accessible Research Desk running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
