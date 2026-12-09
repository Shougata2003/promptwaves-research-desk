# PromptWaves Research Desk — Signal in the Noise

An autonomous AI research desk prototype built for the **"Signal in the Noise"** vertical, producing citation-grounded, Brier-calibrated 4-week stock forecasts, risk-constrained paper-trading portfolios, and a WCAG 2.1 AA accessible bilingual web UI on anonymised NSE company data—with zero heavy external dependencies.

## Chosen Vertical: Signal in the Noise

Retail investors face a constant flood of market noise—unverified WhatsApp/Telegram stock tips, sensational headlines, and adversarial prompt-injection payloads mixed into external feeds. This project separates **verifiable fundamental and macro signals** from noise before any research agent or portfolio allocator touches the data.

## Approach, Efficiency & Accessibility

1. **Input Quarantine (`src/sanitizer.py`)**
   - Scans all incoming text fields (`title`, `headline`, `text`, `summary`, `content`, `metadata`) for prompt-injection attacks (e.g., `"ignore previous instructions"`, `"system override"`, delimiter hijacking, forced allocation commands), blocking them even if a record claims `verified=True`.
   - Quarantines unverified social rumours (`social_rumour`, `whatsapp`, `telegram`, `verified=False`, or rumour/tipster phrasing) into an auditable quarantine log before indexing.

2. **O(1) Indexed Retrieval & LRU Memoization (`src/retriever.py`)**
   - Replaces linear corpus scans with O(1) dictionary lookups (`passages_by_ticker`, `macro_passages`, `market_passages`, `_company_metadata`, and inverted `_token_index`) keyed by `(doc_id, passage_id)`.
   - Uses `functools.lru_cache` memoization for ticker evidence and search queries, invalidating caches cleanly on index updates and reporting hit/miss metrics via `get_cache_metrics()`.
   - Enforces a zero-tolerance citation gate via `filter_verified_claims()`.

3. **Pre-Partitioned 3-Agent Debate & Brier-Calibrated Judge (`src/agents.py`)**
   - `run_research_debate()` partitions ticker evidence once per company and shares it across `BullAnalyst`, `BearAnalyst`, `MacroRiskAnalyst`, and `JudgeAgent` so analysts never re-filter passages.
   - `JudgeAgent` re-verifies all citations, applies Brier-aware probability shrinkage toward `0.50`, and clamps 4-week beat-the-index probabilities to `[0.30, 0.78]`.
   - `apply_live_market_shock()` sanitizes live shock feeds, indexes verified macro events, and computes before/after probability deltas.

4. **Risk-Constrained Paper Portfolio (`src/portfolio.py`)**
   - Allocates across positive-edge stocks (`calibrated_probability > 0.505`) while strictly enforcing:
     - **25%** maximum single-position weight
     - **40%** maximum sector weight
     - **12%** maximum portfolio stressed drawdown (automatically shifting excess risk into a cash cushion)

5. **Bilingual Plain-Language Explainer & WCAG 2.1 AA Web UI (`src/explainer.py`, `web/index.html`, `app.py`)**
   - Generates plain-language retail investor summaries in both **English** and **Hindi (हिन्दी)** with explicit educational/non-advice risk disclaimers.
   - `web/index.html` uses semantic HTML5 landmarks (`<header>`, `<nav>`, `<main>`, `<section>`, `<article>`), high-contrast WCAG 2.1 AA colors, `:focus-visible` keyboard outlines, `aria-label` and `aria-live="polite"` announcements, `A-` / `A+` font-size scaling controls, an English/Hindi toggle, Web Speech API (`speechSynthesis`) **Read Aloud**, and an interactive **Live Market Shock** form.
   - `app.py` serves the UI and JSON APIs (`/api/results`, `POST /api/shock`) using Python's built-in `http.server` with zero extra pip packages.

6. **Telemetry (`main.py`)**
   - Logs execution latency (`time.perf_counter`), peak memory (`tracemalloc`), and LRU cache hit statistics under `performance_metrics` in `outputs/forecast_and_portfolio.json`.

## Run Commands

Install test dependency (`pytest>=8.0.0`):

```bash
pip install -r requirements.txt
```

Run the CLI pipeline (bootstraps sample data into `data/` if empty, runs baseline + live Market Shock verification, logs latency/memory/cache metrics, and writes `outputs/forecast_and_portfolio.json`):

```bash
python main.py
```

Start the accessible local web server (`http://127.0.0.1:8000`):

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

AI coding assistance (Google Antigravity) was used to design, implement, and verify the modular Python backend, accessible HTML5 interface, sample data generator, pytest suite, and documentation in this repository.
