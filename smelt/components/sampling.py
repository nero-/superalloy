"""Forge-ABI declared sampling defaults and parameter bounds contract."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParameterBounds:
    """Inclusive `[minimum, maximum]` clamp range for a floating-point sampling parameter."""

    minimum: float
    maximum: float

    def validate(self, name: str) -> None:
        if self.minimum > self.maximum:
            raise ValueError(f"{name} bounds invalid: {self.minimum} > {self.maximum}")

    def contains(self, value: float) -> bool:
        return self.minimum <= value <= self.maximum


@dataclass(frozen=True, slots=True)
class DefaultSamplingParameters:
    """Model-card sampling defaults declared in `PreparedContract` (never from generation_config.json)."""

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    temperature_bounds: ParameterBounds | None = None

    def validate(self) -> None:
        # Forge stochastic GPU sampling strictly requires temperature > 0 (HTTP 400 on 0).
        if self.temperature <= 0.0:
            raise ValueError("temperature must be strictly > 0.0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0]")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not (0.0 <= self.min_p <= 1.0):
            raise ValueError("min_p must be in [0.0, 1.0]")
        if self.repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty must be > 0.0")
        if self.temperature_bounds is not None:
            self.temperature_bounds.validate("temperature")
            if self.temperature_bounds.minimum <= 0.0:
                raise ValueError("temperature_bounds.minimum must be > 0.0")
            if not self.temperature_bounds.contains(self.temperature):
                raise ValueError("default temperature falls outside temperature_bounds")
