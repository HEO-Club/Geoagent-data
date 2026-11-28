"""Select a public Dresel endpoint for a fully covered WGS84 bounding box."""

import json
import math
from functools import lru_cache
from pathlib import Path

DRESEL_ENDPOINTS = {
    "europe": "https://ovp.dresel.systems/api/interpreter",
    "north-america": "https://ovp.dresel.systems/api-na/interpreter",
    "central-america": "https://ovp.dresel.systems/api-ca/interpreter",
    "south-america": "https://ovp.dresel.systems/api-sa/interpreter",
    "asia": "https://ovp.dresel.systems/api-as/interpreter",
    "africa": "https://ovp.dresel.systems/api-af/interpreter",
    "australia-oceania": "https://ovp.dresel.systems/api-oc/interpreter",
}


def circle_bounds(lat: float, lon: float, radius_m: int) -> tuple[float, float, float, float] | None:
    """Return west, south, east, north for a circle that fits in one WGS84 box."""
    angle = max(radius_m, 1) / 6_371_000
    latitude = math.radians(lat)
    south, north = latitude - angle, latitude + angle
    if south <= -math.pi / 2 or north >= math.pi / 2:
        return None
    longitude_delta = math.degrees(math.asin(min(1.0, math.sin(angle) / math.cos(latitude))))
    west, east = lon - longitude_delta, lon + longitude_delta
    if west < -180 or east > 180:
        return None
    return west, math.degrees(south), east, math.degrees(north)


@lru_cache(maxsize=1)
def _extract_coverage():
    from shapely.geometry import shape
    from shapely.prepared import prep

    path = Path(__file__).with_name("overpass_regions.geojson")
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    return {feature["properties"]["region"]: prep(shape(feature["geometry"])) for feature in features}


def dresel_endpoint_for_bbox(west: float, south: float, east: float, north: float) -> str | None:
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        return None

    from shapely.geometry import box

    window = box(west, south, east, north)
    matches = [region for region, coverage in _extract_coverage().items() if coverage.covers(window)]
    return DRESEL_ENDPOINTS[matches[0]] if len(matches) == 1 else None
