"""Loading the candidate-site table from CSV."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .errors import ConfigError


@dataclass
class SiteTable:
    """Candidate sites and their criterion values.

    Attributes:
        sites: Site names, one per row.
        criteria: Criterion names, one per column.
        values: Array of shape ``(len(sites), len(criteria))``.
    """

    sites: list[str]
    criteria: list[str]
    values: np.ndarray

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=float)
        if self.values.ndim != 2 or self.values.shape != (len(self.sites), len(self.criteria)):
            raise ConfigError("site table: values must have one row per site and one column per criterion")
        if not np.all(np.isfinite(self.values)):
            raise ConfigError("site table: all criterion values must be finite numbers")
        if len(set(self.sites)) != len(self.sites):
            raise ConfigError("site table: site names must be unique")


def load_sites(path: str | Path, criteria: Sequence[str], site_column: str | None = None) -> SiteTable:
    """Read candidate sites from a CSV file.

    Args:
        path: CSV file with a header row, one row per site.
        criteria: Names of the criterion columns to read (other columns are ignored).
        site_column: Name of the column holding site names; defaults to a
            column called ``site`` if present, otherwise the first column.

    Blank lines and lines starting with ``#`` are ignored.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"file not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header: list[str] | None = None
        rows: list[tuple[int, list[str]]] = []
        for line_no, raw in enumerate(reader, start=1):
            if not raw or all(not cell.strip() for cell in raw) or raw[0].lstrip().startswith("#"):
                continue
            if header is None:
                header = [cell.strip() for cell in raw]
            else:
                rows.append((line_no, raw))
    if header is None:
        raise ConfigError(f"{path}: file is empty")
    if len(set(header)) != len(header):
        raise ConfigError(f"{path}: column names must be unique")
    if site_column is None:
        site_column = "site" if "site" in header else header[0]
    if site_column not in header:
        raise ConfigError(f"{path}: site column '{site_column}' not found. Columns: {', '.join(header)}")
    missing = [c for c in criteria if c not in header]
    if missing:
        raise ConfigError(
            f"{path}: criterion column(s) not found: {', '.join(missing)}. Columns: {', '.join(header)}"
        )
    if site_column in criteria:
        raise ConfigError(f"{path}: '{site_column}' is used both as the site column and as a criterion")
    if not rows:
        raise ConfigError(f"{path}: no site rows found")
    site_index = header.index(site_column)
    columns = [header.index(c) for c in criteria]
    sites: list[str] = []
    values: list[list[float]] = []
    for line_no, raw in rows:
        if len(raw) < len(header):
            raise ConfigError(f"{path}:{line_no}: expected {len(header)} columns, found {len(raw)}")
        name = raw[site_index].strip()
        if not name:
            raise ConfigError(f"{path}:{line_no}: site name is empty")
        if name in sites:
            raise ConfigError(f"{path}:{line_no}: duplicate site name '{name}'")
        row: list[float] = []
        for criterion, column in zip(criteria, columns):
            cell = raw[column].strip()
            try:
                number = float(cell.replace(",", ""))
            except ValueError:
                raise ConfigError(
                    f"{path}:{line_no}: value for '{criterion}' at site '{name}' must be a number, got {cell!r}"
                ) from None
            if not math.isfinite(number):
                raise ConfigError(f"{path}:{line_no}: value for '{criterion}' at site '{name}' must be finite")
            row.append(number)
        sites.append(name)
        values.append(row)
    return SiteTable(sites, list(criteria), np.array(values, dtype=float))
