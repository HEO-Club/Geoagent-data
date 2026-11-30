"""GeoJSON geometry for a way with known coordinates and OSM tags."""

from typing import Any


def way_geometry(points: list[list[float]], tags: Any, nodes: Any = None) -> dict[str, Any]:
    closed = len(points) >= 4 and points[0] == points[-1]
    if closed and isinstance(nodes, list) and nodes:
        closed = nodes[0] == nodes[-1]
    if closed and isinstance(tags, dict) and _has_area_tags(tags):
        if len({tuple(point) for point in points[:-1]}) >= 3:
            return {"type": "Polygon", "coordinates": [points]}
    return {"type": "LineString", "coordinates": points}


def _has_area_tags(tags: dict[str, Any]) -> bool:
    if tags.get("area") in ("yes", "no"):
        return tags["area"] == "yes"
    if any(tags.get(key) not in (None, "", "no") for key in ("building", "building:part", "landuse", "area:highway")):
        return True
    return (
        tags.get("natural") in ("water", "wood", "wetland", "scrub", "heath", "grassland", "beach")
        or tags.get("amenity") in ("parking", "school", "hospital", "university")
        or tags.get("leisure") in ("park", "garden", "pitch", "playground")
        or tags.get("waterway") == "riverbank"
    )
