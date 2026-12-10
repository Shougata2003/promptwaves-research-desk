"""Immutable, validated configuration dataclasses for calibration, risk, and HTTP server."""

from __future__ import annotations

from dataclasses import dataclass, field
import os

from src.exceptions import DataValidationError, PortfolioConstraintError


def _default_port_from_env() -> int:
    raw = os.environ.get("PORT", "8000").strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise DataValidationError(f"Invalid PORT environment variable: {raw}") from exc


@dataclass(frozen=True)
class CalibrationConfig:
    """Configuration governing Brier-shrunk probability calibration and risk addons.

    Attributes:
        prob_floor: Lower probability bound for 4-week outperformance forecasts.
        prob_ceil: Upper probability bound for 4-week outperformance forecasts.
        horizon_weeks: Forecast horizon in weeks.
        logit_slope: Steepness factor applied to net evidence score.
        base_shrinkage: Maximum shrinkage factor toward neutral 0.50 base rate.
        disagreement_penalty: Shrinkage reduction factor per unit of debate disagreement.
        min_shrinkage: Minimum allowable calibration shrinkage.
        max_shrinkage: Maximum allowable calibration shrinkage.
        macro_risk_weight: Weight of macro risk score relative to bull evidence.
        macro_tailwind_weight: Weight of positive macro tailwinds.
        base_drawdown_default: Fallback stressed drawdown fraction when price metrics omit it.
        default_vol_4w: Fallback 4-week volatility percentage.
        macro_dd_per_risk: Stressed drawdown addon per unit of macro risk score.
        max_macro_dd_addon: Cap on macro stressed drawdown addon.
        min_stressed_drawdown: Minimum per-stock stressed drawdown fraction.
        max_stressed_drawdown: Maximum per-stock stressed drawdown fraction.
        expected_return_vol_mult: Multiplier mapping edge and volatility to excess return.
    """

    prob_floor: float = 0.30
    prob_ceil: float = 0.78
    horizon_weeks: int = 4
    logit_slope: float = 0.75
    base_shrinkage: float = 0.72
    disagreement_penalty: float = 0.30
    min_shrinkage: float = 0.45
    max_shrinkage: float = 0.72
    macro_risk_weight: float = 0.80
    macro_tailwind_weight: float = 0.50
    base_drawdown_default: float = 0.14
    default_vol_4w: float = 4.0
    macro_dd_per_risk: float = 0.015
    max_macro_dd_addon: float = 0.06
    min_stressed_drawdown: float = 0.08
    max_stressed_drawdown: float = 0.35
    expected_return_vol_mult: float = 2.2

    def __post_init__(self) -> None:
        """Validate probability and calibration bounds."""
        if not (0.0 < self.prob_floor < self.prob_ceil < 1.0):
            raise DataValidationError(
                "CalibrationConfig requires 0 < prob_floor < prob_ceil < 1."
            )
        if self.horizon_weeks <= 0:
            raise DataValidationError("CalibrationConfig horizon_weeks must be positive.")
        if not (0.0 < self.min_shrinkage <= self.max_shrinkage <= 1.0):
            raise DataValidationError(
                "CalibrationConfig requires 0 < min_shrinkage <= max_shrinkage <= 1."
            )


@dataclass(frozen=True)
class RiskConfig:
    """Configuration governing paper-portfolio position, sector, and drawdown caps.

    Attributes:
        max_single_position: Maximum weight allowed in any single stock.
        max_sector_weight: Maximum combined weight allowed in any single sector.
        max_stressed_drawdown: Maximum portfolio stressed drawdown limit.
        weight_precision: Decimal places for floored portfolio weights.
        default_capital_inr: Default notional paper-trading capital in INR.
        min_edge_probability: Minimum calibrated probability required for inclusion.
        min_drawdown_floor: Minimum denominator for risk-adjusted conviction scoring.
        max_projection_iterations: Maximum water-filling cap projection passes.
    """

    max_single_position: float = 0.25
    max_sector_weight: float = 0.40
    max_stressed_drawdown: float = 0.12
    weight_precision: int = 4
    default_capital_inr: float = 100_000.0
    min_edge_probability: float = 0.505
    min_drawdown_floor: float = 0.08
    max_projection_iterations: int = 30

    def __post_init__(self) -> None:
        """Validate portfolio risk limits."""
        if not (0.0 < self.max_single_position <= 1.0):
            raise PortfolioConstraintError("max_single_position must be in (0, 1].")
        if not (self.max_single_position <= self.max_sector_weight <= 1.0):
            raise PortfolioConstraintError(
                "max_sector_weight must be between max_single_position and 1.0."
            )
        if not (0.0 < self.max_stressed_drawdown <= 1.0):
            raise PortfolioConstraintError("max_stressed_drawdown must be in (0, 1].")
        if self.default_capital_inr <= 0.0:
            raise PortfolioConstraintError("default_capital_inr must be positive.")


@dataclass(frozen=True)
class ServerConfig:
    """Configuration for the hardened stdlib HTTP server.

    Attributes:
        host: Interface address to bind (defaults to ``0.0.0.0`` for cloud hosting).
        port: TCP port (reads ``PORT`` environment variable, defaulting to ``8000``).
        max_body_bytes: Maximum accepted POST payload size in bytes.
        data_dir: Relative or absolute path to data directory.
        output_path: Path to forecast and portfolio JSON output.
        web_dir: Path to static web UI root directory.
    """

    host: str = "0.0.0.0"
    port: int = field(default_factory=_default_port_from_env)
    max_body_bytes: int = 32_768
    data_dir: str = "data"
    output_path: str = "outputs/forecast_and_portfolio.json"
    web_dir: str = "web"

    def __post_init__(self) -> None:
        """Validate server operational parameters."""
        if not (0 <= self.port <= 65_535):
            raise DataValidationError("ServerConfig port must be between 0 and 65535.")
        if self.max_body_bytes <= 0:
            raise DataValidationError("ServerConfig max_body_bytes must be positive.")
