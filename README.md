# PromptWaves Research Desk — Signal in the Noise

An autonomous AI research desk prototype built for the **"Signal in the Noise"** vertical, producing citation-grounded, Brier-calibrated 4-week stock forecasts and risk-constrained paper-trading portfolios on anonymised NSE company data.

## Chosen Vertical: Signal in the Noise

Retail investors face a constant flood of market noise—unverified WhatsApp/Telegram stock tips, sensational headlines, and adversarial prompt-injection payloads mixed into external feeds. This project separates **verifiable fundamental and macro signals** from noise before any research agent or portfolio allocator touches the data.

## Approach & Architecture

1. **Input Quarantine (`src/sanitizer.py`)**
   - Scans all incoming text fields (`title`, `headline`, `text`, `summary`, `content`, `metadata`) for prompt-injection attacks (e.g., `"ignore previous instructions"`, `"system override"`, delimiter hijacking, forced allocation commands), blocking them even if a record claims `verified=True`.
   - Quarantines unverified social rumours (`social_rumour`, `whatsapp`, `telegram`, `verified=False`, or rumour/tipster phrasing) into an auditable quarantine log before indexing.

2. **Grounded Retrieval & Citation Gate (`src/retriever.py`)**
   - Indexes anonymised NSE prices, filings/earnings transcripts, macro events, and verified news strictly under `(doc_id, passage_id)` keys.
   - `filter_verified_claims()` enforces a zero-tolerance citation gate: any analyst claim missing a valid `(doc_id, passage_id)` in the live verified index is automatically dropped.

3. **3-Agent Debate & Brier-Calibrated Judge (`src/agents.py`)**
   - `BullAnalyst`, `BearAnalyst`, and `MacroRiskAnalyst` independently extract evidence-backed claims with exact `(doc_id, passage_id)` citations.
   - `JudgeAgent` re-verifies all citations, aggregates net evidence and debate disagreement, applies Brier-aware probability shrinkage toward `0.50`, and clamps 4-week beat-the-index probabilities to `[0.30, 0.78]`.
   - `apply_live_market_shock()` filters incoming live shock feeds through the sanitizer, indexes verified macro events, re-runs the debate, and outputs before/after probability deltas.

4. **Risk-Constrained Paper Portfolio (`src/portfolio.py`)**
   - Allocates across positive-edge stocks (`calibrated_probability > 0.505`) while strictly enforcing:
     - **25%** maximum single-position weight
     - **40%** maximum sector weight
     - **12%** maximum portfolio stressed drawdown (automatically shifting excess risk into a cash cushion)

5. **Plain-Language Retail Explainer (`src/explainer.py`)**
   - Translates probabilities, citations, sector/drawdown guardrails, and shock test results into plain English for first-time retail investors with explicit educational/non-advice disclaimers.

## Run Commands

Install dependencies (or use an active Python environment with `pytest>=8.0.0`):

```bash
pip install -r requirements.txt
```

Run the full pipeline (bootstraps sample data into `data/` if empty, runs baseline + live Market Shock verification, and writes `outputs/forecast_and_portfolio.json`):

```bash
python main.py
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

AI coding assistance (Google Antigravity) was used to scaffold, implement, and verify the modular Python source files, sample data generator, pytest suite, and documentation in this repository.
