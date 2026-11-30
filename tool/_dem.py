"""Decode the first elevation band from an open rasterio dataset."""

import math
from typing import Any

import numpy as np


class ElevationUnitError(ValueError):
    """The band declares a unit that cannot be interpreted as elevation."""


def _unit_to_metres(raw: str | None) -> float:
    unit = " ".join((raw or "").lower().replace("_", " ").replace("-", " ").split())
    if unit in {"", "m", "metre", "metres", "meter", "meters"}:
        return 1.0
    if unit in {"ft", "foot", "feet", "international foot", "international feet"}:
        return 0.3048
    if unit in {"us survey foot", "us survey feet", "us survey ft", "us ft", "ftus", "ft us", "foot us"}:
        return 1200 / 3937
    if unit in {"cm", "centimetre", "centimetres", "centimeter", "centimeters"}:
        return 0.01
    if unit in {"mm", "millimetre", "millimetres", "millimeter", "millimeters"}:
        return 0.001
    if unit in {"km", "kilometre", "kilometres", "kilometer", "kilometers"}:
        return 1000
    raise ElevationUnitError(f"不支持的地形高程单位 {raw!r}")


def read_elevations(dataset: Any) -> np.ndarray:
    """Apply the band's valid-data mask before converting stored values to elevations."""
    band = dataset.read(1, masked=True, out_dtype="float64")
    values = band.filled(np.nan)
    values *= dataset.scales[0]
    values += dataset.offsets[0]
    values *= _unit_to_metres(dataset.units[0])
    return values


def sample_elevation(values: np.ndarray, col: float, row: float, nodata: float | None) -> float | None:
    """Bilinear sampling at pixel-corner coordinates, with nearest sampling at the rim."""
    rows, cols = values.shape
    if not (0 <= col <= cols and 0 <= row <= rows):
        return None
    x, y = col - 0.5, row - 0.5
    c, r = math.floor(x), math.floor(y)
    if c < 0 or r < 0 or c + 1 >= cols or r + 1 >= rows:
        cells = [(min(int(row), rows - 1), min(int(col), cols - 1), 1.0)]
    else:
        dx, dy = x - c, y - r
        cells = [(r, c, (1 - dx) * (1 - dy)), (r, c + 1, dx * (1 - dy)),
                 (r + 1, c, (1 - dx) * dy), (r + 1, c + 1, dx * dy)]
    total = 0.0
    for r, c, weight in cells:
        if weight == 0:
            continue
        value = float(values[r, c])
        if not math.isfinite(value) or (nodata is not None and math.isclose(value, nodata, rel_tol=0, abs_tol=1e-6)):
            return None
        total += weight * value
    return total
