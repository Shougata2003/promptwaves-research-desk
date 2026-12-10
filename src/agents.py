"""Multi-agent debate (Bull, Bear, MacroRisk, Judge) with Brier calibration & shock analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any

from src.config import CalibrationConfig
from src.retriever import EvidenceIndex, Passage


DEFAULT_CALIBRATION = CalibrationConfig()
PROB_FLOOR = DEFAULT_CALIBRATION.prob_floor
PROB_CEIL = DEFAULT_CALIBRATION.prob_ceil

_COMPANY_REF_RE = re.compile(r"\bCompany\s+A(?:0[1-9]|[1-4][0-9]|50)\b")

RATE_SENSITIVE_SECTORS: frozenset[str] = frozenset(
    {"financials", "auto", "real estate", "infra", "infrastructure", "banking", "capital goods"}
)
DEFENSIVE_SECTORS: frozenset[str] = frozenset({"it", "pharma", "fmcg", "consumer", "telecom"})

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


def _score_bull_fundamental(passage: Passage) -> float | None:
    rev_growth = float(passage.metrics.get("revenue_growth_yoy_pct", 0.0))
    margin_bps = float(passage.metrics.get("ebitda_margin_change_bps", 0.0))
    text_hits = _keyword_hits(f"{passage.title} {passage.text}", BULL_TEXT_CUES)
    if rev_growth < 10.0 and margin_bps < 40.0 and text_hits < 2:
        return None
    return _clamp(
        0.40 + max(0.0, rev_growth) / 30.0 + max(0.0, margin_bps) / 250.0 + 0.12 * min(text_hits, 3),
        0.45,
        1.40,
    )


def _score_bear_fundamental(passage: Passage) -> float | None:
    pe_premium = float(passage.metrics.get("pe_premium_pct", 0.0))
    margin_bps = float(passage.metrics.get("ebitda_margin_change_bps", 0.0))
    debt_to_eq = float(passage.metrics.get("debt_to_equity", 0.0))
    text_hits = _keyword_hits(f"{passage.title} {passage.text}", BEAR_TEXT_CUES)
    if pe_premium < 20.0 and margin_bps > -40.0 and debt_to_eq < 0.9 and text_hits < 2:
        return None
    return _clamp(
        0.38
        + max(0.0, pe_premium) / 90.0
        + max(0.0, -margin_bps) / 220.0
        + max(0.0, debt_to_eq - 0.5) * 0.35
        + 0.12 * min(text_hits, 3),
        0.40,
        1.40,
    )


def _sector_multiplier(sector: str) -> float:
    lowered = sector.lower()
    if lowered in RATE_SENSITIVE_SECTORS:
        return 1.35
    if lowered in DEFENSIVE_SECTORS:
        return 0.60
    return 0.95


class BullAnalyst:
    """Identifies bullish fundamental and momentum catalysts backed by indexed citations."""

    name = "BullAnalyst"

    def analyze(
        self,
        company_id: str,
        retriever: EvidenceIndex,
        company_passages: dict[str, list[Passage]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Extract verified bullish claims for ``company_id``."""
        grouped = company_passages if company_passages is not None else retriever.get_company_passages(company_id)
        raw_claims: list[dict[str, Any]] = []

        for passage in grouped["price"]:
            excess_4w = float(passage.metrics.get("excess_return_4w_pct", 0.0))
            if excess_4w > 0.0:
                raw_claims.append(
                    _build_claim(
                        self.name,
                        company_id,
                        "bull",
                        f"4-week price performance beat the index by +{excess_4w:.1f}%.",
                        _clamp(0.45 + excess_4w / 10.0, 0.45, 1.35),
                        passage,
                        len(raw_claims) + 1,
                    )
                )

        for passage in grouped["filing"] + grouped["transcript"] + grouped["news"]:
            strength = _score_bull_fundamental(passage)
            if strength is not None:
                raw_claims.append(
                    _build_claim(
                        self.name,
                        company_id,
                        "bull",
                        f"{passage.title}: {passage.text}",
                        strength,
                        passage,
                        len(raw_claims) + 1,
                    )
                )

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
        """Extract verified bearish claims for ``company_id``."""
        grouped = company_passages if company_passages is not None else retriever.get_company_passages(company_id)
        raw_claims: list[dict[str, Any]] = []

        for passage in grouped["price"]:
            excess_4w = float(passage.metrics.get("excess_return_4w_pct", 0.0))
            vol_4w = float(passage.metrics.get("volatility_4w_pct", 0.0))
            if excess_4w < 0.0 or vol_4w >= 5.0:
                strength = _clamp(0.40 + max(0.0, -excess_4w) / 10.0 + max(0.0, vol_4w - 4.0) / 8.0, 0.40, 1.35)
                raw_claims.append(
                    _build_claim(
                        self.name,
                        company_id,
                        "bear",
                        f"Price/volatility caution: 4W excess return {excess_4w:+.1f}%, 4W volatility {vol_4w:.1f}%.",
                        strength,
                        passage,
                        len(raw_claims) + 1,
                    )
                )

        for passage in grouped["filing"] + grouped["transcript"] + grouped["news"]:
            strength = _score_bear_fundamental(passage)
            if strength is not None:
                raw_claims.append(
                    _build_claim(
                        self.name,
                        company_id,
                        "bear",
                        f"{passage.title}: {passage.text}",
                        strength,
                        passage,
                        len(raw_claims) + 1,
                    )
                )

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
        """Extract verified macro risk or tailwind claims for ``company_id``."""
        meta = company_meta if company_meta is not None else retriever.get_company_metadata(company_id)
        grouped = company_passages if company_passages is not None else retriever.get_company_passages(company_id)
        debt_samples = [
            float(p.metrics["debt_to_equity"])
            for p in grouped["filing"] + grouped["transcript"]
            if "debt_to_equity" in p.metrics
        ]
        avg_debt = sum(debt_samples) / len(debt_samples) if debt_samples else 0.0
        sector_mult = _sector_multiplier(meta["sector"])
        raw_claims: list[dict[str, Any]] = []

        for passage in grouped["macro"]:
            claim = self._evaluate_macro_passage(company_id, passage, sector_mult, avg_debt, len(raw_claims) + 1)
            if claim is not None:
                raw_claims.append(claim)

        return retriever.filter_verified_claims(raw_claims)

    def _evaluate_macro_passage(
        self,
        company_id: str,
        passage: Passage,
        sector_mult: float,
        avg_debt: float,
        idx: int,
    ) -> dict[str, Any] | None:
        rate_bps = float(passage.metrics.get("repo_rate_change_bps", 0.0))
        cpi_yoy = float(passage.metrics.get("cpi_yoy_pct", 0.0))
        risk_hits = _keyword_hits(f"{passage.title} {passage.text}", MACRO_RISK_CUES)

        if rate_bps > 0 or cpi_yoy >= 5.5 or risk_hits >= 1:
            base = max(0.0, rate_bps) / 45.0 + max(0.0, cpi_yoy - 5.0) / 4.0 + 0.14 * min(risk_hits, 3)
            strength = _clamp(base * sector_mult + 0.25 * max(0.0, avg_debt - 0.4), 0.20, 1.50)
            return _build_claim(
                self.name,
                company_id,
                "macro_risk",
                f"{passage.title} (sector sensitivity={sector_mult:.2f}x): {passage.text}",
                strength,
                passage,
                idx,
            )
        if float(passage.metrics.get("gdp_growth_pct", 0.0)) >= 6.5:
            return _build_claim(
                self.name,
                company_id,
                "macro_tailwind",
                f"{passage.title}: {passage.text}",
                0.30,
                passage,
                idx,
            )
        return None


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
    volatility_4w_pct: float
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
    """Synthesizes verified debate claims into a Brier-calibrated probability."""

    def __init__(self, config: CalibrationConfig = DEFAULT_CALIBRATION) -> None:
        """Initialize judge with immutable ``CalibrationConfig``."""
        self.config = config

    def _calibrate_probability(
        self,
        bull_score: float,
        bear_score: float,
        macro_risk_score: float,
        macro_tailwind_score: float,
    ) -> tuple[float, float, float]:
        cfg = self.config
        net_score = (bull_score + cfg.macro_tailwind_weight * macro_tailwind_score) - (
            bear_score + cfg.macro_risk_weight * macro_risk_score
        )
        raw_prob = 1.0 / (1.0 + math.exp(-cfg.logit_slope * net_score))
        evidence_total = bull_score + bear_score + macro_risk_score
        disagreement = min(bull_score, bear_score + macro_risk_score) / max(evidence_total, 1e-6)
        shrinkage = round(
            _clamp(cfg.base_shrinkage - cfg.disagreement_penalty * disagreement, cfg.min_shrinkage, cfg.max_shrinkage),
            4,
        )
        calibrated = round(_clamp(0.50 + shrinkage * (raw_prob - 0.50), cfg.prob_floor, cfg.prob_ceil), 4)
        return round(raw_prob, 4), calibrated, shrinkage

    def _estimate_risk_and_return(
        self,
        grouped: dict[str, list[Passage]],
        calibrated_prob: float,
        macro_risk_score: float,
    ) -> tuple[float, float, float]:
        cfg = self.config
        base_dd = cfg.base_drawdown_default
        vol_4w = cfg.default_vol_4w
        if grouped["price"]:
            latest = grouped["price"][-1]
            base_dd = float(latest.metrics.get("stressed_drawdown_pct", base_dd * 100.0)) / 100.0
            vol_4w = float(latest.metrics.get("volatility_4w_pct", vol_4w))
        macro_addon = min(cfg.max_macro_dd_addon, cfg.macro_dd_per_risk * macro_risk_score)
        stressed_dd = round(_clamp(base_dd + macro_addon, cfg.min_stressed_drawdown, cfg.max_stressed_drawdown), 4)
        excess_ret = round((calibrated_prob - 0.50) * (vol_4w * cfg.expected_return_vol_mult), 2)
        return stressed_dd, excess_ret, round(vol_4w, 2)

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
        """Re-verify all citations and output a Brier-calibrated 4-week forecast."""
        v_bull, d_bull = retriever.filter_verified_claims(bull_claims)
        v_bear, d_bear = retriever.filter_verified_claims(bear_claims)
        v_macro, d_macro = retriever.filter_verified_claims(macro_claims)

        bull_score = sum(float(c.get("strength", 0.0)) for c in v_bull)
        bear_score = sum(float(c.get("strength", 0.0)) for c in v_bear)
        macro_risk = sum(float(c.get("strength", 0.0)) for c in v_macro if c.get("stance") != "macro_tailwind")
        macro_tail = sum(float(c.get("strength", 0.0)) for c in v_macro if c.get("stance") == "macro_tailwind")

        raw_prob, cal_prob, shrinkage = self._calibrate_probability(bull_score, bear_score, macro_risk, macro_tail)
        meta = company_meta if company_meta is not None else retriever.get_company_metadata(company_id)
        grouped = company_passages if company_passages is not None else retriever.get_company_passages(company_id)
        stressed_dd, excess_ret, vol_4w = self._estimate_risk_and_return(grouped, cal_prob, macro_risk)

        cites = [f"({c['doc_id']}, {c['passage_id']})" for c in (v_bull[:2] + v_bear[:1] + v_macro[:1])]
        rationale = (
            f"{meta['company_name']} ({meta['sector']}): Bull={bull_score:.2f}, Bear={bear_score:.2f}, "
            f"MacroRisk={macro_risk:.2f}. Brier-shrunk probability={cal_prob:.2%} "
            f"(range {self.config.prob_floor:.0%}-{self.config.prob_ceil:.0%}) "
            f"grounded in {', '.join(cites) if cites else 'no verified citations'}."
        )

        return CompanyForecast(
            company_id=company_id,
            company_name=meta["company_name"],
            sector=meta["sector"],
            horizon_weeks=self.config.horizon_weeks,
            raw_probability=raw_prob,
            calibrated_probability=cal_prob,
            calibration_shrinkage=shrinkage,
            expected_excess_return_4w=excess_ret,
            volatility_4w_pct=vol_4w,
            stressed_drawdown=stressed_dd,
            bull_score=round(bull_score, 4),
            bear_score=round(bear_score, 4),
            macro_risk_score=round(macro_risk, 4),
            bull_claims=v_bull,
            bear_claims=v_bear,
            macro_claims=v_macro,
            dropped_uncited_claims=pre_dropped_count + len(d_bull) + len(d_bear) + len(d_macro),
            rationale=rationale,
        )


def run_research_debate(
    retriever: EvidenceIndex,
    calibration_config: CalibrationConfig = DEFAULT_CALIBRATION,
) -> list[CompanyForecast]:
    """Run the 3-agent debate using pre-partitioned O(1) ticker evidence."""
    bull, bear, macro = BullAnalyst(), BearAnalyst(), MacroRiskAnalyst()
    judge = JudgeAgent(config=calibration_config)
    forecasts: list[CompanyForecast] = []

    for company_id in retriever.list_company_ids():
        passages = retriever.get_company_passages(company_id)
        meta = retriever.get_company_metadata(company_id)
        b_claims, b_drop = bull.analyze(company_id, retriever, company_passages=passages)
        r_claims, r_drop = bear.analyze(company_id, retriever, company_passages=passages)
        m_claims, m_drop = macro.analyze(company_id, retriever, company_passages=passages, company_meta=meta)
        forecasts.append(
            judge.evaluate(
                company_id=company_id,
                retriever=retriever,
                bull_claims=b_claims,
                bear_claims=r_claims,
                macro_claims=m_claims,
                pre_dropped_count=len(b_drop) + len(r_drop) + len(m_drop),
                company_passages=passages,
                company_meta=meta,
            )
        )

    forecasts.sort(key=lambda item: -item.calibrated_probability)
    return forecasts


def compute_pre_cutoff_brier_score(
    forecasts: list[CompanyForecast],
    retriever: EvidenceIndex,
) -> dict[str, Any]:
    """Compute pre-cutoff Brier calibration score across indexed validation outcomes.

    Args:
        forecasts: Calibrated company forecasts.
        retriever: EvidenceIndex containing pre-cutoff realized indicators.

    Returns:
        Dictionary with ``brier_score``, ``evaluated_companies``, and skill score.
    """
    squared_errors: list[float] = []
    for forecast in forecasts:
        passages = retriever.get_company_passages(forecast.company_id)
        if not passages["price"]:
            continue
        outcome = passages["price"][-1].metrics.get("pre_cutoff_beat_index")
        if outcome in (0, 1, 0.0, 1.0):
            squared_errors.append((forecast.calibrated_probability - float(outcome)) ** 2)

    if not squared_errors:
        return {"brier_score": 0.25, "evaluated_companies": 0, "brier_skill_score": 0.0}

    brier = round(sum(squared_errors) / len(squared_errors), 4)
    skill = round(1.0 - (brier / 0.25), 4)
    return {
        "brier_score": brier,
        "evaluated_companies": len(squared_errors),
        "baseline_random_brier": 0.25,
        "brier_skill_score": skill,
    }


def _collect_verified_filings_for_shocks(
    retriever: EvidenceIndex,
    shock_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collect verified filings for any company referenced in incoming shock events."""
    target_ids: set[str] = set()
    for event in shock_events:
        cid = event.get("company_id")
        if isinstance(cid, str) and cid.strip():
            target_ids.add(cid.strip())
        combined = f"{event.get('title', '')} {event.get('text', '')}"
        for match in _COMPANY_REF_RE.findall(combined):
            target_ids.add(match)

    checked: list[dict[str, Any]] = []
    for cid in sorted(target_ids):
        passages = retriever.get_company_passages(cid)
        for passage in (passages["filing"] + passages["transcript"])[:2]:
            checked.append(
                {
                    "company_id": cid,
                    "citation": f"{passage.doc_id}/{passage.passage_id}",
                    "title": passage.title,
                    "summary": passage.text,
                }
            )
    return checked


def _compute_probability_deltas(
    baseline_map: dict[str, CompanyForecast],
    post_forecasts: list[CompanyForecast],
) -> list[dict[str, Any]]:
    deltas: list[dict[str, Any]] = []
    for after in post_forecasts:
        before = baseline_map.get(after.company_id)
        before_prob = before.calibrated_probability if before else 0.50
        deltas.append(
            {
                "company_id": after.company_id,
                "company_name": after.company_name,
                "sector": after.sector,
                "before_probability": before_prob,
                "after_probability": after.calibrated_probability,
                "probability_delta": round(after.calibrated_probability - before_prob, 4),
                "before_stressed_drawdown": before.stressed_drawdown if before else None,
                "after_stressed_drawdown": after.stressed_drawdown,
                "cited_evidence": [
                    f"{c['doc_id']}/{c['passage_id']}"
                    for c in (after.macro_claims[:1] + after.bull_claims[:1] + after.bear_claims[:1])
                ],
            }
        )
    deltas.sort(key=lambda item: (-abs(item["probability_delta"]), item["company_id"]))
    return deltas


def apply_live_market_shock(
    retriever: EvidenceIndex,
    shock_events: list[dict[str, Any]],
    baseline_forecasts: list[CompanyForecast] | None = None,
    calibration_config: CalibrationConfig = DEFAULT_CALIBRATION,
) -> dict[str, Any]:
    """Sanitize incoming live shock events, index valid ones, and re-evaluate forecasts."""
    baseline = (
        baseline_forecasts
        if baseline_forecasts is not None
        else run_research_debate(retriever, calibration_config=calibration_config)
    )
    baseline_map = {f.company_id: f for f in baseline}
    shock_retriever = retriever.clone()
    sanitization_report = shock_retriever.add_items(shock_events, sanitize=True)
    post_forecasts = run_research_debate(shock_retriever, calibration_config=calibration_config)
    verified_filings = _collect_verified_filings_for_shocks(retriever, shock_events)

    return {
        "sanitization": sanitization_report.summary(),
        "accepted_shocks": sanitization_report.clean_items,
        "quarantined_shocks": [q.to_dict() for q in sanitization_report.quarantined_items],
        "verified_filings_checked": verified_filings,
        "before_shock_forecasts": baseline,
        "post_shock_forecasts": post_forecasts,
        "probability_deltas": _compute_probability_deltas(baseline_map, post_forecasts),
        "updated_retriever": shock_retriever,
    }
