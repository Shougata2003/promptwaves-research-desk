"""Multi-agent debate (Bull, Bear, MacroRisk, Judge) with pre-partitioned evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from src.retriever import EvidenceIndex, Passage


PROB_FLOOR = 0.30
PROB_CEIL = 0.78

RATE_SENSITIVE_SECTORS: frozenset[str] = frozenset(
    {"financials", "auto", "real estate", "infra", "infrastructure", "banking"}
)
DEFENSIVE_SECTORS: frozenset[str] = frozenset({"it", "pharma", "fmcg", "consumer"})

BULL_TEXT_CUES: tuple[str, ...] = (
    "growth",
    "beat",
    "expansion",
    "margin",
    "order book",
    "surplus",
    "debt reduction",
    "outperform",
    "demand",
    "upgrade",
)
BEAR_TEXT_CUES: tuple[str, ...] = (
    "compression",
    "slowdown",
    "stretch",
    "overvalued",
    "headwind",
    "attrition",
    "delay",
    "loss",
    "concentration",
    "drawdown",
    "debt",
)
MACRO_RISK_CUES: tuple[str, ...] = (
    "rate hike",
    "hike",
    "tightening",
    "inflation",
    "hawkish",
    "crude",
    "deficit",
    "volatility",
    "tariffs",
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _keyword_hits(text: str, cues: tuple[str, ...]) -> int:
    lowered = text.lower()
    return sum(1 for cue in cues if cue in lowered)


def _build_claim(
    agent_name: str,
    company_id: str,
    stance: str,
    summary: str,
    strength: float,
    passage: Passage,
    index_num: int,
) -> dict[str, Any]:
    return {
        "claim_id": f"{company_id}_{stance}_{index_num}",
        "agent": agent_name,
        "company_id": company_id,
        "stance": stance,
        "summary": summary,
        "strength": round(float(strength), 4),
        "citation": [passage.doc_id, passage.passage_id],
        "doc_id": passage.doc_id,
        "passage_id": passage.passage_id,
    }


class BullAnalyst:
    """Identifies bullish fundamental and momentum catalysts backed by indexed citations."""

    name = "BullAnalyst"

    def analyze(
        self,
        company_id: str,
        retriever: EvidenceIndex,
        company_passages: dict[str, list[Passage]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return ``(verified_claims, dropped_claims)`` for ``company_id``."""
        grouped = (
            company_passages
            if company_passages is not None
            else retriever.get_company_passages(company_id)
        )
        raw_claims: list[dict[str, Any]] = []
        idx = 1

        for passage in grouped["price"]:
            excess_4w = float(passage.metrics.get("excess_return_4w_pct", 0.0))
            if excess_4w > 0.0:
                strength = _clamp(0.45 + excess_4w / 10.0, 0.45, 1.35)
                raw_claims.append(
                    _build_claim(
                        self.name,
                        company_id,
                        "bull",
                        f"4-week price performance beat the index by +{excess_4w:.1f}%.",
                        strength,
                        passage,
                        idx,
                    )
                )
                idx += 1

        for passage in grouped["filing"] + grouped["transcript"] + grouped["news"]:
            rev_growth = float(passage.metrics.get("revenue_growth_yoy_pct", 0.0))
            margin_bps = float(passage.metrics.get("ebitda_margin_change_bps", 0.0))
            text_hits = _keyword_hits(f"{passage.title} {passage.text}", BULL_TEXT_CUES)

            if rev_growth >= 10.0 or margin_bps >= 40.0 or text_hits >= 2:
                strength = _clamp(
                    0.40
                    + max(0.0, rev_growth) / 30.0
                    + max(0.0, margin_bps) / 250.0
                    + 0.12 * min(text_hits, 3),
                    0.45,
                    1.40,
                )
                raw_claims.append(
                    _build_claim(
                        self.name,
                        company_id,
                        "bull",
                        f"{passage.title}: {passage.text}",
                        strength,
                        passage,
                        idx,
                    )
                )
                idx += 1

        return retriever.filter_verified_claims(raw_claims)


class BearAnalyst:
    """Identifies valuation, operational, and downside risks backed by indexed citations."""

    name = "BearAnalyst"

    def analyze(
        self,
        company_id: str,
        retriever: EvidenceIndex,
        company_passages: dict[str, list[Passage]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return ``(verified_claims, dropped_claims)`` for ``company_id``."""
        grouped = (
            company_passages
            if company_passages is not None
            else retriever.get_company_passages(company_id)
        )
        raw_claims: list[dict[str, Any]] = []
        idx = 1

        for passage in grouped["price"]:
            excess_4w = float(passage.metrics.get("excess_return_4w_pct", 0.0))
            vol_4w = float(passage.metrics.get("volatility_4w_pct", 0.0))
            if excess_4w < 0.0 or vol_4w >= 5.0:
                strength = _clamp(
                    0.40 + max(0.0, -excess_4w) / 10.0 + max(0.0, vol_4w - 4.0) / 8.0,
                    0.40,
                    1.35,
                )
                raw_claims.append(
                    _build_claim(
                        self.name,
                        company_id,
                        "bear",
                        f"Price/volatility caution: 4W excess return {excess_4w:+.1f}%, "
                        f"4W volatility {vol_4w:.1f}%.",
                        strength,
                        passage,
                        idx,
                    )
                )
                idx += 1

        for passage in grouped["filing"] + grouped["transcript"] + grouped["news"]:
            pe_premium = float(passage.metrics.get("pe_premium_pct", 0.0))
            margin_bps = float(passage.metrics.get("ebitda_margin_change_bps", 0.0))
            debt_to_eq = float(passage.metrics.get("debt_to_equity", 0.0))
            text_hits = _keyword_hits(f"{passage.title} {passage.text}", BEAR_TEXT_CUES)

            if pe_premium >= 20.0 or margin_bps <= -40.0 or debt_to_eq >= 0.9 or text_hits >= 2:
                strength = _clamp(
                    0.38
                    + max(0.0, pe_premium) / 90.0
                    + max(0.0, -margin_bps) / 220.0
                    + max(0.0, debt_to_eq - 0.5) * 0.35
                    + 0.12 * min(text_hits, 3),
                    0.40,
                    1.40,
                )
                raw_claims.append(
                    _build_claim(
                        self.name,
                        company_id,
                        "bear",
                        f"{passage.title}: {passage.text}",
                        strength,
                        passage,
                        idx,
                    )
                )
                idx += 1

        return retriever.filter_verified_claims(raw_claims)


class MacroRiskAnalyst:
    """Evaluates verified macro events and sector-level sensitivity with citations."""

    name = "MacroRiskAnalyst"

    def analyze(
        self,
        company_id: str,
        retriever: EvidenceIndex,
        company_passages: dict[str, list[Passage]] | None = None,
        company_meta: dict[str, str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return ``(verified_claims, dropped_claims)`` for ``company_id``."""
        meta = (
            company_meta
            if company_meta is not None
            else retriever.get_company_metadata(company_id)
        )
        sector = meta["sector"].lower()
        grouped = (
            company_passages
            if company_passages is not None
            else retriever.get_company_passages(company_id)
        )

        avg_debt_to_eq = 0.0
        debt_samples = [
            float(p.metrics["debt_to_equity"])
            for p in grouped["filing"] + grouped["transcript"]
            if "debt_to_equity" in p.metrics
        ]
        if debt_samples:
            avg_debt_to_eq = sum(debt_samples) / len(debt_samples)

        raw_claims: list[dict[str, Any]] = []
        idx = 1

        for passage in grouped["macro"]:
            rate_bps = float(passage.metrics.get("repo_rate_change_bps", 0.0))
            cpi_yoy = float(passage.metrics.get("cpi_yoy_pct", 0.0))
            risk_hits = _keyword_hits(f"{passage.title} {passage.text}", MACRO_RISK_CUES)

            if rate_bps > 0 or cpi_yoy >= 5.5 or risk_hits >= 1:
                sector_mult = (
                    1.35
                    if sector in RATE_SENSITIVE_SECTORS
                    else (0.60 if sector in DEFENSIVE_SECTORS else 0.95)
                )
                leverage_addon = 0.25 * max(0.0, avg_debt_to_eq - 0.4)
                base_pressure = (
                    max(0.0, rate_bps) / 45.0
                    + max(0.0, cpi_yoy - 5.0) / 4.0
                    + 0.14 * min(risk_hits, 3)
                )
                strength = _clamp(base_pressure * sector_mult + leverage_addon, 0.20, 1.50)
                raw_claims.append(
                    _build_claim(
                        self.name,
                        company_id,
                        "macro_risk",
                        f"{passage.title} (sector sensitivity={sector_mult:.2f}x): "
                        f"{passage.text}",
                        strength,
                        passage,
                        idx,
                    )
                )
                idx += 1
            elif float(passage.metrics.get("gdp_growth_pct", 0.0)) >= 6.5:
                raw_claims.append(
                    _build_claim(
                        self.name,
                        company_id,
                        "macro_tailwind",
                        f"{passage.title}: {passage.text}",
                        0.30,
                        passage,
                        idx,
                    )
                )
                idx += 1

        return retriever.filter_verified_claims(raw_claims)


@dataclass(frozen=True)
class CompanyForecast:
    """Brier-calibrated 4-week outperformance forecast produced by ``JudgeAgent``."""

    company_id: str
    company_name: str
    sector: str
    horizon_weeks: int
    raw_probability: float
    calibrated_probability: float
    calibration_shrinkage: float
    expected_excess_return_4w: float
    stressed_drawdown: float
    bull_score: float
    bear_score: float
    macro_risk_score: float
    bull_claims: list[dict[str, Any]]
    bear_claims: list[dict[str, Any]]
    macro_claims: list[dict[str, Any]]
    dropped_uncited_claims: int
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize forecast to a JSON-compatible dictionary."""
        return asdict(self)


class JudgeAgent:
    """Synthesizes verified analyst debate into a Brier-calibrated probability in [0.30, 0.78]."""

    def evaluate(
        self,
        company_id: str,
        retriever: EvidenceIndex,
        bull_claims: list[dict[str, Any]],
        bear_claims: list[dict[str, Any]],
        macro_claims: list[dict[str, Any]],
        pre_dropped_count: int = 0,
        company_passages: dict[str, list[Passage]] | None = None,
        company_meta: dict[str, str] | None = None,
    ) -> CompanyForecast:
        """Verify all citations again and output a calibrated 4-week probability."""
        verified_bull, dropped_bull = retriever.filter_verified_claims(bull_claims)
        verified_bear, dropped_bear = retriever.filter_verified_claims(bear_claims)
        verified_macro, dropped_macro = retriever.filter_verified_claims(macro_claims)

        total_dropped = (
            pre_dropped_count + len(dropped_bull) + len(dropped_bear) + len(dropped_macro)
        )

        bull_score = sum(float(c.get("strength", 0.0)) for c in verified_bull)
        bear_score = sum(float(c.get("strength", 0.0)) for c in verified_bear)

        macro_risk_score = sum(
            float(c.get("strength", 0.0))
            for c in verified_macro
            if c.get("stance") != "macro_tailwind"
        )
        macro_tailwind_score = sum(
            float(c.get("strength", 0.0))
            for c in verified_macro
            if c.get("stance") == "macro_tailwind"
        )

        net_score = (bull_score + 0.50 * macro_tailwind_score) - (
            bear_score + 0.80 * macro_risk_score
        )
        raw_prob = 1.0 / (1.0 + math.exp(-0.75 * net_score))

        evidence_total = bull_score + bear_score + macro_risk_score
        disagreement = (
            min(bull_score, bear_score + macro_risk_score) / max(evidence_total, 1e-6)
        )
        shrinkage = round(_clamp(0.72 - 0.30 * disagreement, 0.45, 0.72), 4)
        shrunk_prob = 0.50 + shrinkage * (raw_prob - 0.50)
        calibrated_prob = round(_clamp(shrunk_prob, PROB_FLOOR, PROB_CEIL), 4)

        meta = (
            company_meta
            if company_meta is not None
            else retriever.get_company_metadata(company_id)
        )
        grouped = (
            company_passages
            if company_passages is not None
            else retriever.get_company_passages(company_id)
        )

        base_dd = 0.14
        vol_4w = 4.0
        if grouped["price"]:
            latest_price = grouped["price"][-1]
            base_dd = float(latest_price.metrics.get("stressed_drawdown_pct", 14.0)) / 100.0
            vol_4w = float(latest_price.metrics.get("volatility_4w_pct", 4.0))

        macro_dd_addon = min(0.06, 0.015 * macro_risk_score)
        stressed_drawdown = round(_clamp(base_dd + macro_dd_addon, 0.08, 0.35), 4)
        expected_excess_return = round((calibrated_prob - 0.50) * (vol_4w * 2.2), 2)

        top_citations = [
            f"({c['doc_id']}, {c['passage_id']})"
            for c in (verified_bull[:2] + verified_bear[:1] + verified_macro[:1])
        ]
        citation_str = ", ".join(top_citations) if top_citations else "no verified citations"
        rationale = (
            f"{meta['company_name']} ({meta['sector']}): Bull={bull_score:.2f}, "
            f"Bear={bear_score:.2f}, MacroRisk={macro_risk_score:.2f}. "
            f"Brier-shrunk probability={calibrated_prob:.2%} (range 30%-78%) "
            f"grounded in {citation_str}."
        )

        return CompanyForecast(
            company_id=company_id,
            company_name=meta["company_name"],
            sector=meta["sector"],
            horizon_weeks=4,
            raw_probability=round(raw_prob, 4),
            calibrated_probability=calibrated_prob,
            calibration_shrinkage=shrinkage,
            expected_excess_return_4w=expected_excess_return,
            stressed_drawdown=stressed_drawdown,
            bull_score=round(bull_score, 4),
            bear_score=round(bear_score, 4),
            macro_risk_score=round(macro_risk_score, 4),
            bull_claims=verified_bull,
            bear_claims=verified_bear,
            macro_claims=verified_macro,
            dropped_uncited_claims=total_dropped,
            rationale=rationale,
        )


def run_research_debate(retriever: EvidenceIndex) -> list[CompanyForecast]:
    """Run the 3-agent debate using pre-partitioned O(1) ticker evidence."""
    bull = BullAnalyst()
    bear = BearAnalyst()
    macro = MacroRiskAnalyst()
    judge = JudgeAgent()

    forecasts: list[CompanyForecast] = []
    for company_id in retriever.list_company_ids():
        # Pre-partition once per ticker so analysts never re-scan or re-filter passages.
        company_passages = retriever.get_company_passages(company_id)
        company_meta = retriever.get_company_metadata(company_id)

        bull_claims, bull_dropped = bull.analyze(
            company_id, retriever, company_passages=company_passages
        )
        bear_claims, bear_dropped = bear.analyze(
            company_id, retriever, company_passages=company_passages
        )
        macro_claims, macro_dropped = macro.analyze(
            company_id,
            retriever,
            company_passages=company_passages,
            company_meta=company_meta,
        )

        pre_dropped = len(bull_dropped) + len(bear_dropped) + len(macro_dropped)
        verdict = judge.evaluate(
            company_id=company_id,
            retriever=retriever,
            bull_claims=bull_claims,
            bear_claims=bear_claims,
            macro_claims=macro_claims,
            pre_dropped_count=pre_dropped,
            company_passages=company_passages,
            company_meta=company_meta,
        )
        forecasts.append(verdict)

    forecasts.sort(key=lambda item: -item.calibrated_probability)
    return forecasts


def apply_live_market_shock(
    retriever: EvidenceIndex,
    shock_events: list[dict[str, Any]],
    baseline_forecasts: list[CompanyForecast] | None = None,
) -> dict[str, Any]:
    """Sanitize incoming live shock events, index valid ones, and re-evaluate forecasts."""
    baseline = (
        baseline_forecasts
        if baseline_forecasts is not None
        else run_research_debate(retriever)
    )
    baseline_map = {f.company_id: f for f in baseline}

    shock_retriever = retriever.clone()
    sanitization_report = shock_retriever.add_items(shock_events, sanitize=True)
    post_forecasts = run_research_debate(shock_retriever)

    probability_deltas: list[dict[str, Any]] = []
    for after in post_forecasts:
        before = baseline_map.get(after.company_id)
        before_prob = before.calibrated_probability if before else 0.50
        delta = round(after.calibrated_probability - before_prob, 4)
        probability_deltas.append(
            {
                "company_id": after.company_id,
                "company_name": after.company_name,
                "sector": after.sector,
                "before_probability": before_prob,
                "after_probability": after.calibrated_probability,
                "probability_delta": delta,
                "before_stressed_drawdown": before.stressed_drawdown if before else None,
                "after_stressed_drawdown": after.stressed_drawdown,
            }
        )

    return {
        "sanitization": sanitization_report.summary(),
        "accepted_shocks": sanitization_report.clean_items,
        "quarantined_shocks": [q.to_dict() for q in sanitization_report.quarantined_items],
        "post_shock_forecasts": post_forecasts,
        "probability_deltas": probability_deltas,
        "updated_retriever": shock_retriever,
    }
