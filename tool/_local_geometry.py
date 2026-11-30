"""Local metric geometry on WGS84, including either side of longitude 180°."""

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from pyproj import Geod, Transformer
from pyproj.exceptions import ProjError
from shapely import get_coordinates
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform

from tool._crs import gcj02_to_wgs84, is_gcj02, is_wgs84

_GEOD = Geod(ellps="WGS84")
# Bound the chord approximation of a straight geographic edge after projection.
_EDGE_STEP_DEGREES = 0.02
_MAX_ADDED_VERTICES = 16_384


class CoordinateTransformError(ValueError):
    """An input point cannot be mapped to a geographic location."""


@lru_cache(maxsize=64)
def _to_geographic(crs: str) -> Transformer:
    return Transformer.from_crs(crs, "EPSG:4326", always_xy=True)


def wgs84_xy(x: float, y: float, crs: str) -> tuple[float, float]:
    """Convert one x,y pair from its declared CRS for geodesic calculations."""
    lon, lat = float(x), float(y)
    if is_gcj02(crs):
        lon, lat = gcj02_to_wgs84(lon, lat)
    elif not is_wgs84(crs):
        try:
            lon, lat = _to_geographic(crs).transform(lon, lat, errcheck=True)
        except ProjError as exc:
            raise CoordinateTransformError(f"无法将坐标从 {crs} 转为 WGS84") from exc
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise CoordinateTransformError(f"{crs} 坐标无法映射到有效经纬度")
    return lon, lat


def longitude_arc_center(longitudes: ArrayLike) -> float:
    """Middle of the arc left after cutting at the largest gap between vertices."""
    angles = np.sort(np.asarray(longitudes) % 360)
    gaps = np.diff(angles, append=angles[0] + 360)
    gap_index = int(gaps.argmax())
    arc_start = angles[(gap_index + 1) % len(angles)]
    return float((arc_start + (360 - gaps[gap_index]) / 2 + 180) % 360 - 180)


def projection_center(left: BaseGeometry, right: BaseGeometry) -> tuple[float, float]:
    lon = (left.centroid.x + right.centroid.x) / 2
    if max(left.bounds[2], right.bounds[2]) - min(left.bounds[0], right.bounds[0]) > 180:
        vertices = np.concatenate((get_coordinates(left)[:, 0], get_coordinates(right)[:, 0]))
        lon = longitude_arc_center(vertices)
    return float(lon), (left.centroid.y + right.centroid.y) / 2


def local_projector(lon: float, lat: float) -> Transformer:
    return Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m",
                                always_xy=True)


def unwrap_longitudes(geometry: BaseGeometry, center: float) -> BaseGeometry:
    """Keep each connected line or ring continuous in the frame around center."""
    def unwrap(x, y, z=None):
        lon = np.unwrap(np.atleast_1d(x).astype(float), period=360)
        lon += 360 * np.floor((center - np.mean(lon)) / 360 + 0.5)
        return (lon, y) if z is None else (lon, y, z)

    return transform(unwrap, geometry)


def geometry_distance_m(left: BaseGeometry, right: BaseGeometry) -> float:
    if left.geom_type == right.geom_type == "Point":
        return float(_GEOD.inv(left.x, left.y, right.x, right.y)[2])
    lon, lat = projection_center(left, right)
    if max(left.bounds[2], right.bounds[2]) - min(left.bounds[0], right.bounds[0]) > 180:
        left = unwrap_longitudes(left, lon)
        right = unwrap_longitudes(right, lon)
    # A shared point in geographic coordinates remains shared under projection.
    if left.intersects(right):
        return 0.0
    project = local_projector(lon, lat).transform

    def projected_edges(geometry: BaseGeometry) -> BaseGeometry:
        # Keep the extra vertices bounded even for long multipart inputs.
        step = max(_EDGE_STEP_DEGREES, geometry.length / _MAX_ADDED_VERTICES)
        return transform(project, geometry.segmentize(step))

    return float(projected_edges(left).distance(projected_edges(right)))
