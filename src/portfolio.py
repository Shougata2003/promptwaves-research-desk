"""Paper-trading portfolio builder enforcing position, sector, and drawdown caps."""

from __future__ import annotations

import math
from typing import Any

from src.agents import CompanyForecast
from src.config import RiskConfig


DEFAULT_RISK = RiskConfig()
MAX_SINGLE_POSITION = DEFAULT_RISK.max_single_position
MAX_SECTOR_WEIGHT = DEFAULT_RISK.max_sector_weight
MAX_STRESSED_DRAWDOWN = DEFAULT_RISK.max_stressed_drawdown


def _floor_weight(value: float, decimals: int) -> float:
    """Round down to ``decimals`` places so caps are never exceeded by rounding."""
    factor = 10**decimals
    return math.floor(max(0.0, value) * factor) / factor


def _extract_forecast_fields(item: CompanyForecast | dict[str, Any]) -> dict[str, Any]:
    if isinstance(item, CompanyForecast):
        return {
            "company_id": item.company_id,
            "company_name": item.company_name,
            "sector": item.sector,
            "calibrated_probability": item.calibrated_probability,
            "stressed_drawdown": item.stressed_drawdown,
            "expected_excess_return_4w": item.expected_excess_return_4w,
            "volatility_4w_pct": item.volatility_4w_pct,
        }
    return {
        "company_id": str(item["company_id"]),
        "company_name": str(item.get("company_name", item["company_id"])),
        "sector": str(item.get("sector", "Diversified")),
        "calibrated_probability": float(item["calibrated_probability"]),
        "stressed_drawdown": float(item.get("stressed_drawdown", 0.18)),
        "expected_excess_return_4w": float(item.get("expected_excess_return_4w", 0.0)),
        "volatility_4w_pct": float(item.get("volatility_4w_pct", 4.0)),
    }


def _sector_totals(weights: dict[str, float], sectors: dict[str, str]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for cid, w in weights.items():
        if w > 0.0:
            sec = sectors[cid]
            totals[sec] = totals.get(sec, 0.0) + w
    return totals


def _project_caps(
    weights: dict[str, float],
    sectors: dict[str, str],
    risk_cfg: RiskConfig,
) -> None:
    """Clamp single-position and sector caps in-place."""
    for cid in weights:
        weights[cid] = min(weights[cid], risk_cfg.max_single_position)

    for sec, sec_total in _sector_totals(weights, sectors).items():
        if sec_total > risk_cfg.max_sector_weight:
            scale = risk_cfg.max_sector_weight / sec_total
            for cid in weights:
                if sectors[cid] == sec:
                    weights[cid] *= scale


def _redistribute_surplus(
    weights: dict[str, float],
    sectors: dict[str, str],
    scores: dict[str, float],
    risk_cfg: RiskConfig,
) -> bool:
    """Redistribute unallocated weight to uncapped positions within cap headroom."""
    surplus = 1.0 - sum(weights.values())
    if surplus <= 1e-7:
        return False

    sec_sums = _sector_totals(weights, sectors)
    headroom: dict[str, float] = {}
    for cid, w in weights.items():
        room = min(risk_cfg.max_single_position - w, risk_cfg.max_sector_weight - sec_sums.get(sectors[cid], 0.0))
        if room > 1e-7:
            headroom[cid] = room

    weighted_room = sum(scores[cid] for cid in headroom)
    if weighted_room <= 0.0:
        return False

    for cid, room in headroom.items():
        weights[cid] += min(room, surplus * (scores[cid] / weighted_room))
    return True


def _estimate_sharpe_ratio(holdings: list[dict[str, Any]], meta_map: dict[str, dict[str, Any]]) -> float:
    """Compute annualized estimated Sharpe ratio from 4-week excess returns and volatility."""
    if not holdings:
        return 0.0
    port_excess_4w = sum(h["weight"] * h["expected_excess_return_4w"] for h in holdings)
    idiosyncratic_var = sum(
        (h["weight"] * meta_map[h["company_id"]]["volatility_4w_pct"]) ** 2 for h in holdings
    )
    weighted_vol_sum = sum(h["weight"] * meta_map[h["company_id"]]["volatility_4w_pct"] for h in holdings)
    # Conservative blend of uncorrelated variance and moderate cross-stock co-movement.
    port_vol_4w = math.sqrt(0.65 * idiosyncratic_var + 0.35 * (weighted_vol_sum**2))
    if port_vol_4w <= 1e-9:
        return 0.0
    return round((port_excess_4w / port_vol_4w) * math.sqrt(13.0), 3)


def _empty_portfolio(capital_inr: float, risk_cfg: RiskConfig) -> dict[str, Any]:
    return {
        "capital_inr": round(capital_inr, 2),
        "holdings": [],
        "cash_weight": 1.0,
        "cash_pct": 100.0,
        "cash_inr": round(capital_inr, 2),
        "total_equity_weight": 0.0,
        "sector_weights": {},
        "portfolio_stressed_drawdown": 0.0,
        "stressed_drawdown_estimate": 0.0,
        "portfolio_stressed_drawdown_pct": 0.0,
        "estimated_sharpe_ratio": 0.0,
        "risk_limits": {
            "max_single_position": risk_cfg.max_single_position,
            "max_sector_weight": risk_cfg.max_sector_weight,
            "max_stressed_drawdown": risk_cfg.max_stressed_drawdown,
        },
        "constraints_verified": {
            "single_position_cap_ok": True,
            "sector_cap_ok": True,
            "stressed_drawdown_limit_ok": True,
            "weights_sum_to_one_ok": True,
        },
    }


def _build_holding_records(
    rounded_weights: dict[str, float],
    meta_map: dict[str, dict[str, Any]],
    drawdowns: dict[str, float],
    capital_inr: float,
) -> list[dict[str, Any]]:
    return [
        {
            "company_id": cid,
            "company_name": meta_map[cid]["company_name"],
            "sector": meta_map[cid]["sector"],
            "weight": w,
            "allocation_pct": round(w * 100.0, 2),
            "amount_inr": round(capital_inr * w, 2),
            "calibrated_probability": meta_map[cid]["calibrated_probability"],
            "stressed_drawdown": drawdowns[cid],
            "expected_excess_return_4w": meta_map[cid]["expected_excess_return_4w"],
        }
        for cid, w in sorted(rounded_weights.items(), key=lambda pair: (-pair[1], pair[0]))
    ]


def build_paper_portfolio(
    forecasts: list[CompanyForecast | dict[str, Any]],
    capital_inr: float | None = None,
    min_probability: float | None = None,
    risk_config: RiskConfig = DEFAULT_RISK,
) -> dict[str, Any]:
    """Construct a long-only paper portfolio satisfying configured position, sector, and drawdown caps.

    Args:
        forecasts: Calibrated company forecasts.
        capital_inr: Notional portfolio capital in INR.
        min_probability: Minimum calibrated probability threshold for inclusion.
        risk_config: Immutable risk cap configuration.

    Returns:
        Dictionary containing holdings, cash reserve, Sharpe/drawdown metrics, and constraint checks.
    """
    cap_inr = risk_config.default_capital_inr if capital_inr is None else capital_inr
    prob_cutoff = risk_config.min_edge_probability if min_probability is None else min_probability
    eligible = [f for f in (_extract_forecast_fields(x) for x in forecasts) if f["calibrated_probability"] > prob_cutoff]
    if not eligible:
        return _empty_portfolio(cap_inr, risk_config)

    sectors = {f["company_id"]: f["sector"] for f in eligible}
    drawdowns = {f["company_id"]: max(0.01, f["stressed_drawdown"]) for f in eligible}
    scores = {
        f["company_id"]: max(0.001, f["calibrated_probability"] - 0.50) / max(drawdowns[f["company_id"]], risk_config.min_drawdown_floor)
        for f in eligible
    }
    total_score = sum(scores.values())
    weights = {cid: scores[cid] / total_score for cid in scores}

    for _ in range(risk_config.max_projection_iterations):
        _project_caps(weights, sectors, risk_config)
        if not _redistribute_surplus(weights, sectors, scores, risk_config):
            break
    _project_caps(weights, sectors, risk_config)

    portfolio_dd = sum(weights[cid] * drawdowns[cid] for cid in weights)
    if portfolio_dd > risk_config.max_stressed_drawdown:
        dd_scale = risk_config.max_stressed_drawdown / portfolio_dd
        weights = {cid: w * dd_scale for cid, w in weights.items()}

    prec = risk_config.weight_precision
    rounded = {cid: _floor_weight(w, prec) for cid, w in weights.items() if _floor_weight(w, prec) > 0.0}
    total_equity = round(sum(rounded.values()), prec)
    cash_weight = round(max(0.0, 1.0 - total_equity), prec)
    sector_weights = {s: round(v, prec) for s, v in sorted(_sector_totals(rounded, sectors).items())}
    stressed_dd = round(sum(rounded[cid] * drawdowns[cid] for cid in rounded), prec)
    meta_map = {f["company_id"]: f for f in eligible}
    holdings = _build_holding_records(rounded, meta_map, drawdowns, cap_inr)
    sharpe = _estimate_sharpe_ratio(holdings, meta_map)

    return {
        "capital_inr": round(cap_inr, 2),
        "holdings": holdings,
        "cash_weight": cash_weight,
        "cash_pct": round(cash_weight * 100.0, 2),
        "cash_inr": round(cap_inr * cash_weight, 2),
        "total_equity_weight": total_equity,
        "sector_weights": sector_weights,
        "portfolio_stressed_drawdown": stressed_dd,
        "stressed_drawdown_estimate": stressed_dd,
        "portfolio_stressed_drawdown_pct": round(stressed_dd * 100.0, 2),
        "estimated_sharpe_ratio": sharpe,
        "risk_limits": {
            "max_single_position": risk_config.max_single_position,
            "max_sector_weight": risk_config.max_sector_weight,
            "max_stressed_drawdown": risk_config.max_stressed_drawdown,
        },
        "constraints_verified": {
            "single_position_cap_ok": max((h["weight"] for h in holdings), default=0.0) <= risk_config.max_single_position + 1e-9,
            "sector_cap_ok": max(sector_weights.values(), default=0.0) <= risk_config.max_sector_weight + 1e-9,
            "stressed_drawdown_limit_ok": stressed_dd <= risk_config.max_stressed_drawdown + 1e-9,
            "weights_sum_to_one_ok": abs((total_equity + cash_weight) - 1.0) <= 1e-6,
        },
    }
