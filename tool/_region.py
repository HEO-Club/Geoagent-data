"""Offline routing for mainland map services, using WGS84 longitude and latitude."""

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _mainland_boundary():
    from shapely.geometry import shape
    from shapely.prepared import prep

    # Natural Earth v5.1.2, ne_10m_admin_0_countries, ADM0_A3=CHN (public domain).
    # Simplified with topology preserved at 0.001 degrees for provider selection.
    path = Path(__file__).with_name("mainland_china.geojson")
    return prep(shape(json.loads(path.read_text(encoding="utf-8"))))


def is_mainland_china(lon: float, lat: float) -> bool:
    """Choose service coverage, including Hainan and excluding Hong Kong and Macao."""
    if not (73 <= lon <= 136 and 15 <= lat <= 54):
        return False
    from shapely.geometry import Point

    return _mainland_boundary().covers(Point(lon, lat))
