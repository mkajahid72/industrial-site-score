"""Criteria configuration: directions, constraints and weighting method."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .errors import ConfigError
from .weights import parse_pairwise

__all__ = ["Config", "ConfigError", "Criterion", "WEIGHT_METHODS", "load_config", "parse_config"]

WEIGHT_METHODS = ("direct", "ahp", "entropy", "equal")
_DIRECTIONS = {"benefit": "benefit", "max": "benefit", "cost": "cost", "min": "cost"}


@dataclass(frozen=True)
class Criterion:
    """One evaluation criterion.

    Attributes:
        name: Column name in the sites CSV.
        direction: ``"benefit"`` (higher is better) or ``"cost"`` (lower is better).
        weight: Direct weight (used by the ``direct`` weighting method).
        min: Hard constraint; sites with a value below it are screened out.
        max: Hard constraint; sites with a value above it are screened out.
        label: Optional description for reports.
    """

    name: str
    direction: str
    weight: float | None = None
    min: float | None = None
    max: float | None = None
    label: str | None = None


@dataclass
class Config:
    """Parsed configuration."""

    criteria: list[Criterion]
    weight_method: str
    pairwise: np.ndarray | None = None
    site_column: str | None = None
    note: str | None = None

    @property
    def names(self) -> list[str]:
        """Criterion names in order."""
        return [c.name for c in self.criteria]

    @property
    def benefit_mask(self) -> np.ndarray:
        """Boolean array, ``True`` where the criterion is a benefit."""
        return np.array([c.direction == "benefit" for c in self.criteria])


def _optional_number(value: Any, what: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{what} must be a number or null, got {value!r}")
    return float(value)


def parse_config(data: Any, source: str = "config") -> Config:
    """Validate decoded JSON and build a :class:`Config`.

    The weighting method is taken from ``weights.method``.  When it is
    omitted, ``ahp`` is used if a pairwise matrix is present, otherwise
    ``direct`` if any criterion has a weight, otherwise ``equal``.
    """
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: expected a JSON object")
    raw_criteria = data.get("criteria")
    if not isinstance(raw_criteria, list) or not raw_criteria:
        raise ConfigError(f"{source}: 'criteria' must be a non-empty list")
    criteria: list[Criterion] = []
    for index, item in enumerate(raw_criteria, start=1):
        where = f"{source}: criteria[{index}]"
        if not isinstance(item, dict):
            raise ConfigError(f"{where} must be an object")
        name = str(item.get("name", "") or "").strip()
        if not name:
            raise ConfigError(f"{where}: 'name' is required")
        where = f"{source}: criterion '{name}'"
        unknown = sorted(set(item) - {"name", "direction", "weight", "min", "max", "label"})
        if unknown:
            raise ConfigError(f"{where}: unknown key(s) {', '.join(unknown)}")
        direction = _DIRECTIONS.get(str(item.get("direction", "")).strip().lower())
        if direction is None:
            raise ConfigError(
                f"{where}: 'direction' must be \"benefit\" (higher is better) or \"cost\" (lower is better), "
                f"got {item.get('direction')!r}"
            )
        weight = _optional_number(item.get("weight"), f"{where}: weight")
        if weight is not None and weight < 0:
            raise ConfigError(f"{where}: weight must be >= 0, got {weight:g}")
        low = _optional_number(item.get("min"), f"{where}: min")
        high = _optional_number(item.get("max"), f"{where}: max")
        if low is not None and high is not None and low > high:
            raise ConfigError(f"{where}: min ({low:g}) is greater than max ({high:g})")
        if any(c.name == name for c in criteria):
            raise ConfigError(f"{source}: criterion '{name}' is defined more than once")
        label = item.get("label")
        criteria.append(Criterion(name, direction, weight, low, high, str(label) if label else None))

    weights_block = data.get("weights") or {}
    if not isinstance(weights_block, dict):
        raise ConfigError(f"{source}: 'weights' must be an object")
    unknown = sorted(set(weights_block) - {"method", "pairwise_matrix"})
    if unknown:
        raise ConfigError(f"{source}: unknown key(s) in 'weights': {', '.join(unknown)}")
    pairwise = None
    if weights_block.get("pairwise_matrix") is not None:
        try:
            pairwise = parse_pairwise(weights_block["pairwise_matrix"], len(criteria))
        except ConfigError as exc:
            raise ConfigError(f"{source}: {exc}") from None
    method = weights_block.get("method")
    if method is None:
        if pairwise is not None:
            method = "ahp"
        elif any(c.weight is not None for c in criteria):
            method = "direct"
        else:
            method = "equal"
    method = str(method).strip().lower()
    if method not in WEIGHT_METHODS:
        raise ConfigError(f"{source}: weights.method must be one of {', '.join(WEIGHT_METHODS)}, got {method!r}")
    site_column = data.get("site_column")
    return Config(
        criteria=criteria,
        weight_method=method,
        pairwise=pairwise,
        site_column=str(site_column) if site_column else None,
        note=str(data["_note"]) if data.get("_note") else None,
    )


def load_config(path: str | Path) -> Config:
    """Load and validate a criteria configuration from a JSON file."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: invalid JSON ({exc})") from None
    return parse_config(data, source=str(path))
