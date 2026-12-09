"""Paper-trading portfolio builder enforcing strict position, sector, and drawdown caps."""

from __future__ import annotations

import math
from typing import Any

from src.agents import CompanyForecast


MAX_SINGLE_POSITION = 0.25
MAX_SECTOR_WEIGHT = 0.40
MAX_STRESSED_DRAWDOWN = 0.12
WEIGHT_PRECISION = 4


def _floor_weight(value: float, decimals: int = WEIGHT_PRECISION) -> float:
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
        }
    return {
        "company_id": str(item["company_id"]),
        "company_name": str(item.get("company_name", item["company_id"])),
        "sector": str(item.get("sector", "Diversified")),
        "calibrated_probability": float(item["calibrated_probability"]),
        "stressed_drawdown": float(item.get("stressed_drawdown", 0.18)),
        "expected_excess_return_4w": float(item.get("expected_excess_return_4w", 0.0)),
    }


def _compute_sector_weights(
    weights: dict[str, float],
    sectors: dict[str, str],
) -> dict[str, float]:
    sector_totals: dict[str, float] = {}
    for cid, w in weights.items():
        if w <= 0.0:
            continue
        sec = sectors[cid]
        sector_totals[sec] = sector_totals.get(sec, 0.0) + w
    return {sec: round(val, WEIGHT_PRECISION) for sec, val in sorted(sector_totals.items())}


def build_paper_portfolio(
    forecasts: list[CompanyForecast | dict[str, Any]],
    capital_inr: float = 100_000.0,
    min_probability: float = 0.505,
) -> dict[str, Any]:
    """Construct a long-only paper portfolio satisfying 25%/40%/12% risk limits."""
    parsed = [_extract_forecast_fields(f) for f in forecasts]
    eligible = [f for f in parsed if f["calibrated_probability"] > min_probability]

    if not eligible:
        return {
            "capital_inr": round(capital_inr, 2),
            "holdings": [],
            "cash_weight": 1.0,
            "cash_inr": round(capital_inr, 2),
            "total_equity_weight": 0.0,
            "sector_weights": {},
            "portfolio_stressed_drawdown": 0.0,
            "risk_limits": {
                "max_single_position": MAX_SINGLE_POSITION,
                "max_sector_weight": MAX_SECTOR_WEIGHT,
                "max_stressed_drawdown": MAX_STRESSED_DRAWDOWN,
            },
            "constraints_verified": {
                "single_position_cap_ok": True,
                "sector_cap_ok": True,
                "stressed_drawdown_limit_ok": True,
                "weights_sum_to_one_ok": True,
            },
        }

    sectors = {f["company_id"]: f["sector"] for f in eligible}
    drawdowns = {f["company_id"]: max(0.01, f["stressed_drawdown"]) for f in eligible}
    scores = {
        f["company_id"]: max(0.001, f["calibrated_probability"] - 0.50) / drawdowns[f["company_id"]]
        for f in eligible
    }

    total_score = sum(scores.values())
    weights = {cid: scores[cid] / total_score for cid in scores}

    # Iteratively project onto single-position (25%) and sector (40%) caps while
    # redistributing surplus weight to eligible positions with remaining headroom.
    for _ in range(30):
        for cid in list(weights):
            if weights[cid] > MAX_SINGLE_POSITION:
                weights[cid] = MAX_SINGLE_POSITION

        sec_sums: dict[str, float] = {}
        for cid, w in weights.items():
            sec = sectors[cid]
            sec_sums[sec] = sec_sums.get(sec, 0.0) + w

        for sec, sec_total in sec_sums.items():
            if sec_total > MAX_SECTOR_WEIGHT:
                scale = MAX_SECTOR_WEIGHT / sec_total
                for cid in weights:
                    if sectors[cid] == sec:
                        weights[cid] *= scale

        current_total = sum(weights.values())
        surplus = 1.0 - current_total
        if surplus <= 1e-7:
            break

        # Recompute sector totals and find available headroom per asset.
        sec_sums = {}
        for cid, w in weights.items():
            sec = sectors[cid]
            sec_sums[sec] = sec_sums.get(sec, 0.0) + w

        headroom: dict[str, float] = {}
        for cid, w in weights.items():
            pos_room = MAX_SINGLE_POSITION - w
            sec_room = MAX_SECTOR_WEIGHT - sec_sums[sectors[cid]]
            room = max(0.0, min(pos_room, sec_room))
            if room > 1e-7:
                headroom[cid] = room

        if not headroom:
            break

        weighted_room = sum(scores[cid] for cid in headroom)
        if weighted_room <= 0.0:
            break

        for cid, room in headroom.items():
            add_w = min(room, surplus * (scores[cid] / weighted_room))
            weights[cid] += add_w

    # Final strict projection on position & sector caps before drawdown scaling.
    for cid in weights:
        weights[cid] = min(weights[cid], MAX_SINGLE_POSITION)

    sec_sums = {}
    for cid, w in weights.items():
        sec = sectors[cid]
        sec_sums[sec] = sec_sums.get(sec, 0.0) + w
    for sec, sec_total in sec_sums.items():
        if sec_total > MAX_SECTOR_WEIGHT:
            scale = MAX_SECTOR_WEIGHT / sec_total
            for cid in weights:
                if sectors[cid] == sec:
                    weights[cid] *= scale

    # Enforce 12% portfolio stressed drawdown limit by scaling equity into cash reserve.
    portfolio_dd = sum(weights[cid] * drawdowns[cid] for cid in weights)
    if portfolio_dd > MAX_STRESSED_DRAWDOWN:
        dd_scale = MAX_STRESSED_DRAWDOWN / portfolio_dd
        for cid in weights:
            weights[cid] *= dd_scale

    # Floor weights to 4 decimal places so rounding never breaches any hard cap.
    rounded_weights = {
        cid: _floor_weight(w) for cid, w in weights.items() if _floor_weight(w) > 0.0
    }

    total_equity_weight = round(sum(rounded_weights.values()), WEIGHT_PRECISION)
    cash_weight = round(max(0.0, 1.0 - total_equity_weight), WEIGHT_PRECISION)
    sector_weights = _compute_sector_weights(rounded_weights, sectors)
    portfolio_stressed_dd = round(
        sum(rounded_weights[cid] * drawdowns[cid] for cid in rounded_weights),
        WEIGHT_PRECISION,
    )

    meta_map = {f["company_id"]: f for f in eligible}
    holdings = [
        {
            "company_id": cid,
            "company_name": meta_map[cid]["company_name"],
            "sector": sectors[cid],
            "weight": w,
            "allocation_pct": round(w * 100.0, 2),
            "amount_inr": round(capital_inr * w, 2),
            "calibrated_probability": meta_map[cid]["calibrated_probability"],
            "stressed_drawdown": drawdowns[cid],
            "expected_excess_return_4w": meta_map[cid]["expected_excess_return_4w"],
        }
        for cid, w in sorted(rounded_weights.items(), key=lambda pair: (-pair[1], pair[0]))
    ]

    max_pos = max((h["weight"] for h in holdings), default=0.0)
    max_sec = max(sector_weights.values(), default=0.0)

    constraints_verified = {
        "single_position_cap_ok": max_pos <= MAX_SINGLE_POSITION + 1e-9,
        "sector_cap_ok": max_sec <= MAX_SECTOR_WEIGHT + 1e-9,
        "stressed_drawdown_limit_ok": portfolio_stressed_dd <= MAX_STRESSED_DRAWDOWN + 1e-9,
        "weights_sum_to_one_ok": abs((total_equity_weight + cash_weight) - 1.0) <= 1e-6,
    }

    return {
        "capital_inr": round(capital_inr, 2),
        "holdings": holdings,
        "cash_weight": cash_weight,
        "cash_pct": round(cash_weight * 100.0, 2),
        "cash_inr": round(capital_inr * cash_weight, 2),
        "total_equity_weight": total_equity_weight,
        "sector_weights": sector_weights,
        "portfolio_stressed_drawdown": portfolio_stressed_dd,
        "portfolio_stressed_drawdown_pct": round(portfolio_stressed_dd * 100.0, 2),
        "risk_limits": {
            "max_single_position": MAX_SINGLE_POSITION,
            "max_sector_weight": MAX_SECTOR_WEIGHT,
            "max_stressed_drawdown": MAX_STRESSED_DRAWDOWN,
        },
        "constraints_verified": constraints_verified,
    }
