# PromptWaves Research Desk — Signal in the Noise

An autonomous AI research desk prototype built for the **"Signal in the Noise"** vertical, producing citation-grounded, Brier-calibrated 4-week stock forecasts, risk-constrained paper-trading portfolios, and a hardened WCAG 2.1 AA accessible bilingual web UI on anonymised NSE company data—with zero heavy external dependencies.

## Chosen Vertical: Signal in the Noise

Retail investors face a constant flood of market noise—unverified WhatsApp/Telegram stock tips, sensational headlines, and adversarial prompt-injection payloads mixed into external feeds. This project separates **verifiable fundamental and macro signals** from noise before any research agent or portfolio allocator touches the data.

## Security Architecture & Code Quality

1. **Obfuscation-Resistant Input Quarantine (`src/sanitizer.py`)**
   - Normalizes all text using `unicodedata.normalize("NFKC", text)`, strips zero-width/invisible format (`Cf`) characters, folds common Cyrillic/Greek homoglyphs, HTML-unescapes markers, and decodes Base64 candidate tokens before regex scanning.
   - Blocks prompt-injection patterns, role markers (`<|im_start|>`, `[INST]`, `### System:`), and unverified social rumours/tipster hype before data reaches the retriever or debate agents.

2. **Hardened HTTP Server (`app.py`)**
   - Attaches strict security headers to every HTTP response: `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Permissions-Policy: geolocation=(), microphone=(), camera=()`.
   - Enforces a `32,768`-byte (`ServerConfig.max_body_bytes`) POST payload limit (`413 Payload Too Large`), strict `application/json` `Content-Type` validation (`415 Unsupported Media Type`), recursive `html.escape` XSS sanitization on `/api/shock` inputs, canonical `Path.resolve()` path-traversal containment (`403 Forbidden`), and sanitized `500` error responses without leaking stack traces.

3. **Modular, Typed Architecture (`src/config.py`, `src/exceptions.py`, `src/retriever.py`)**
   - Uses frozen, self-validating `@dataclass(frozen=True)` configuration objects (`RiskConfig`, `CalibrationConfig`, `ServerConfig`) and a clean domain exception hierarchy (`SecurityViolationError`, `CitationValidationError`, `PortfolioConstraintError`, `DataValidationError`).
   - Enforces canonical `Path.resolve()` containment when loading JSON files from `data/` and uses structured Python `logging` instead of raw `print()` calls.
   - Uses PEP 484 type annotations (`from __future__ import annotations`), Google-style docstrings, and small single-responsibility helper functions.

## Efficiency & Accessibility Architecture

- **O(1) Indexed Retrieval & LRU Caching (`src/retriever.py`, `src/agents.py`)**: Maintains O(1) lookup structures (`passages_by_ticker`, `macro_passages`, `market_passages`, `_company_metadata`, inverted `_token_index`) with `functools.lru_cache` memoization, pre-partitions ticker evidence once per company across `BullAnalyst`, `BearAnalyst`, `MacroRiskAnalyst`, and `JudgeAgent`, and logs `time.perf_counter()` latency, `tracemalloc` peak memory, and cache hit metrics to `outputs/forecast_and_portfolio.json`.
- **Brier Calibration & Portfolio Caps (`src/agents.py`, `src/portfolio.py`)**: Outputs Brier-shrunk 4-week probabilities clamped to `[0.30, 0.78]` and enforces `25%` single-position, `40%` sector, and `12%` stressed drawdown limits.
- **WCAG 2.1 AA Bilingual Web UI (`src/explainer.py`, `web/index.html`)**: Generates plain-language English & Hindi (हिन्दी) summaries with explicit educational/non-advice disclaimers, semantic HTML5 landmarks (`<header>`, `<nav>`, `<main>`, `<section>`, `<article>`, `<footer>`), `:focus-visible` keyboard indicators, `aria-live="polite"` status announcements, `A-`/`A+` font-size scaling, Web Speech API (`speechSynthesis`) **Read Aloud**, and an interactive Live Market Shock tester.

## Run Commands

Install test dependency (`pytest>=8.0.0`):

```bash
pip install -r requirements.txt
```

Run the CLI pipeline:

```bash
python main.py
```

Start the hardened accessible local web server (`http://127.0.0.1:8000`):

```bash
python app.py
```

Run the test suite:

```bash
pytest -v
```

## Assumptions Made

- **Anonymised sample data**: All company identifiers (`NSE_CORP_A` through `NSE_CORP_F`), prices, filings, and news in the bootstrapped `data/` directory are synthetic, schema-compatible anonymised representations designed for offline reproducibility and `< 10 MB` repository size.
- **Deterministic heuristic scoring**: Analyst scoring uses deterministic metric + keyword extraction over retrieved passages rather than live external LLM API calls, ensuring reproducible tests, zero API key requirements, and full auditability.
- **Conservative stressed drawdown**: Portfolio stressed drawdown is computed conservatively as the weighted sum of individual stressed drawdowns (`sum(w_i * dd_i)`), assuming adverse co-movement across equities and `0%` drawdown on the cash reserve.
- **Educational paper trading only**: Outputs represent simulated paper allocations (`INR 100,000` notional capital) and do not constitute SEBI-registered financial advice.

## AI Coding Assistance Disclosure

AI coding assistance (Google Antigravity) was used to design, implement, harden, and verify the modular Python backend, accessible HTML5 interface, sample data generator, pytest suite, and documentation in this repository.
