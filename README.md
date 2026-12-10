# PromptWaves Research Desk — Signal in the Noise

An autonomous AI research desk built for the **Round 2 "Signal in the Noise"** vertical in the PromptWaves Participant Handbook—modeling **50 anonymised NSE companies (`Company A01` through `Company A50`)** with Brier-calibrated 4-week forecasts, risk-constrained paper portfolios, O(1) indexed retrieval, and a hardened WCAG 2.1 AA bilingual web UI.

## Chosen Vertical: Signal in the Noise

Retail investors face a constant flood of market noise—unverified social stock tips, sensational rumours, and adversarial prompt-injection payloads mixed into external feeds. This project separates **verifiable fundamental and macro signals** from noise before any research agent or portfolio allocator touches the data.

## Time Machine Dataset & Rubric Metrics

- **50-Company Anonymised Schema (`main.py`, `src/retriever.py`)**: When `data/` is empty, `bootstrap_sample_data()` generates 50 anonymised companies (`Company A01`–`Company A50`, including `Company A17`) with shifted pre-cutoff dates (`2024-08` to `2024-09`), scaled prices/volumes, quarterly filings/transcripts, RBI/inflation macro events, and a news/social feed with planted rumours and prompt injections.
- **Flexible Local Ingestion (`src/retriever.py`)**: Cleanly ingests `.json`, `.jsonl`, and `.csv` files dropped into `data/` using canonical `Path.resolve()` containment—strictly enforcing **zero external market data** and **zero de-anonymisation**.
- **Rubric Metrics Exported (`outputs/forecast_and_portfolio.json`)**:
  - `brier_score` & `brier_skill_score` (pre-cutoff calibration validation)
  - `estimated_sharpe_ratio` & `stressed_drawdown_estimate` (`<= 12%` cap)
  - `latency_ms` (`time.perf_counter`), `peak_memory_kb` (`tracemalloc`), `token_count_estimate`, and `estimated_run_cost_usd: 0.0`

## Security Architecture & Code Quality

1. **Obfuscation-Resistant Input Quarantine (`src/sanitizer.py`)**: Applies `html.unescape`, `unicodedata.normalize("NFKC", ...)`, zero-width/`Cf` character stripping, Cyrillic/Greek homoglyph folding, and Base64 candidate decoding before scanning for prompt injections, role markers (`<|im_start|>`, `[INST]`, `### System:`), and unverified social rumours.
2. **Hardened HTTP Server (`app.py`, `Procfile`)**: Binds to `0.0.0.0:$PORT` for cloud hosting, serves `web/index.html`, `/api/results`, and `POST /api/shock`, enforces `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `32,768`-byte payload limits (`413`), strict `application/json` checks (`415`), `html.escape` input sanitization, canonical `Path.resolve()` traversal protection (`403`/`404`), and non-leaking `500` responses.
3. **Modular Typed Architecture (`src/config.py`, `src/exceptions.py`)**: Uses frozen self-validating `@dataclass(frozen=True)` configs (`CalibrationConfig`, `RiskConfig`, `ServerConfig`), domain exceptions, PEP 484 type annotations, Google-style docstrings, and structured `logging`.

## Efficiency & Accessibility Architecture

- **O(1) Retrieval & Pre-Partitioned Debate (`src/retriever.py`, `src/agents.py`)**: Uses `passages_by_ticker`, `macro_passages`, `market_passages`, and `functools.lru_cache`, partitions ticker evidence once per company across `BullAnalyst`, `BearAnalyst`, `MacroRiskAnalyst`, and `JudgeAgent`, and outputs Brier-shrunk probabilities in `[0.30, 0.78]`.
- **Portfolio Risk Guardrails (`src/portfolio.py`)**: Enforces `25%` single-position, `40%` sector, and `12%` stressed drawdown caps.
- **Live Judging Market Shock UX & WCAG 2.1 AA UI (`web/index.html`, `src/explainer.py`)**: Provides one-click presets for **(a) Real Shock (RBI 50 bps rate hike)**, **(b) Fake Shock (AnonTrader rumour on Company A17)**, and **(c) Poisoned Document (System override 99%)**, a side-by-side **Before vs. After Shock** comparison card, English & Hindi (हिन्दी) summaries, `A-`/`A+` text scaling, keyboard `:focus-visible` outlines, `aria-live="polite"`, and Web Speech API **Read Aloud**.

## Run Commands

```bash
pip install -r requirements.txt
python main.py
python app.py
pytest -v
```

## Disclosures

- **Stack & Models Used**: 100% local deterministic Python 3 multi-agent architecture (`BullAnalyst`, `BearAnalyst`, `MacroRiskAnalyst`, `JudgeAgent`) built solely on the Python standard library (`http.server`, `functools.lru_cache`, `unicodedata`, `tracemalloc`, `csv`, `json`) plus `pytest` for automated testing. Uses **zero external LLM APIs**, **zero external market data**, and **zero de-anonymisation** (`estimated_run_cost_usd: 0.0`).
- **AI Coding Assistants Used**: Google Antigravity and Gemini were used to assist in designing, implementing, hardening, and testing this codebase.
- **Educational & Paper-Trading Risk Disclaimer**: This project is a simulated educational paper-trading demonstration on anonymised sample data only. It is **not** SEBI-registered investment advice, a buy/sell recommendation, or a guarantee of future returns.
