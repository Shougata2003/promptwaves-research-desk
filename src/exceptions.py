"""Domain-specific exception hierarchy for the PromptWaves research desk."""

from __future__ import annotations


class PromptWavesError(Exception):
    """Base exception for all PromptWaves domain and runtime errors."""


class SecurityViolationError(PromptWavesError):
    """Raised when an input, path, or HTTP request violates security boundaries."""


class CitationValidationError(PromptWavesError):
    """Raised when a research claim lacks a valid indexed citation."""


class PortfolioConstraintError(PromptWavesError):
    """Raised when portfolio risk configuration or allocation limits are violated."""


class DataValidationError(PromptWavesError):
    """Raised when configuration values or ingested data fail schema validation."""
