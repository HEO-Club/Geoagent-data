"""terrain_analysis.terrain 本地 Horn DEM 测试；禁止真实付费 API 与网络。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pyproj import Geod, Transformer

from tool import execute
from tool.contract import Observation, RuntimeContext
from tool.terrain_analysis._terrain import BBox, DemGrid
from tool.visibility_analysis._sightline import GridTerrainSampler

_WEST = 0.0
_SOUTH = 0.0
_EAST = 0.001
_NORTH = 0.0005
_ROWS = 11
_COLS = 21
_FLAT_M = 100.0
_METERS_PER_DEG = 111_320.0
_WIDTH_M = (_EAST - _WEST) * _METERS_PER_DEG


@pytest.mark.parametrize("grid_type", [DemGrid, GridTerrainSampler])
def test_only_contributing_neighbors_must_have_elevation(grid_type):
    grid = grid_type(values=np.array([[10, np.nan], [20, np.nan]]), transform=(1, 0, 0, 0, 1, 0))
    assert grid.sample(.5, .5) == 10
    assert grid.sample(.5, 1) == 15
    assert grid.sample(.500001, 1) is None


@pytest.mark.parametrize("unit,factor", [("ft", .3048), ("US survey foot", 1200 / 3937), ("m", 1)])
def test_geotiff_elevation_units_follow_scale_and_offset(tmp_path, unit, factor):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_bounds
    from tool.terrain_analysis._terrain import _load_geotiff
    from tool.visibility_analysis._sightline import _load_geotiff as load_sightline

    path = tmp_path / "scaled.tif"
    with rasterio.open(path, "w", driver="GTiff", height=2, width=2, count=1,
                       crs="EPSG:4326", transform=from_bounds(0, 0, 2, 2, 2, 2),
                       dtype="int16", nodata=-9999) as dst:
        dst.write(np.array([[45, -9999], [45, -9999]], dtype="int16"), 1)
        dst.scales = (2,)
        dst.offsets = (10,)
        dst.set_band_unit(1, unit)
    for grid in (_load_geotiff(path), load_sightline(path, kind="dem")):
        assert grid.sample(.5, 1.5) == pytest.approx(100 * factor)
        assert grid.sample(1.5, 1.5) is None


def _nested_keys(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        found.update(value)
        for item in value.values():
            found.update(_nested_keys(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_nested_keys(item))
    return found


def _area() -> dict[str, float]:
    return {"west": _WEST, "south": _SOUTH, "east": _EAST, "north": _NORTH}


def _grid(
    values: list[list[float]] | np.ndarray,
    *,
    kind: str = "dem",
    west: float = _WEST,
    south: float = _SOUTH,
    east: float = _EAST,
    north: float = _NORTH,
    dataset: str = "local_grid",
) -> dict[str, Any]:
    return {
        "values": values,
        "west": west,
        "south": south,
        "east": east,
        "north": north,
        "kind": kind,
        "crs": "wgs84",
        "dataset": dataset,
        "confirmed_location": "MUST NOT LEAK",
    }


def _flat_values(*, elev: float = _FLAT_M, rows: int = _ROWS, cols: int = _COLS) -> list[list[float]]:
    return [[elev] * cols for _ in range(rows)]


def _east_ramp_values() -> list[list[float]]:
    dx = (_EAST - _WEST) / _COLS
    values: list[list[float]] = []
    for _row in range(_ROWS):
        row: list[float] = []
        for col in range(_COLS):
            lon = _WEST + (col + 0.5) * dx
            row.append((lon - _WEST) * _METERS_PER_DEG)
        values.append(row)
    return values


def _terrain(
    *,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    return execute(
        "terrain_analysis",
        "terrain",
        purpose="分析地形",
        inputs=inputs,
        ctx=ctx,
    )


def test_empty_inputs_are_missing_input() -> None:
    observation = _terrain(inputs={})
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_missing_metrics_is_missing_input() -> None:
    observation = _terrain(inputs={"area": _area()})
    assert observation.ok is False
    assert observation.error_code == "missing_input"
    assert observation.error is not None
    assert "metrics" in observation.error


def test_missing_area_and_path_is_missing_input() -> None:
    observation = _terrain(inputs={"metrics": ["elevation"]})
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_place_name_area_is_missing_input() -> None:
    observation = _terrain(inputs={"area": "郑州附近黄河沿线", "metrics": ["elevation"]})
    assert observation.ok is False
    assert observation.error_code == "missing_input"
    assert observation.error is not None
    assert "geocode" in observation.error


def test_unknown_metric_is_invalid_input() -> None:
    observation = _terrain(
        inputs={
            "area": _area(),
            "metrics": ["viewshed"],
            "terrain": _grid(_flat_values()),
        }
    )
    assert observation.ok is False
    assert observation.error_code == "invalid_input"
    assert observation.error is not None
    assert "metrics" in observation.error


def test_profile_without_path_is_missing_input() -> None:
    observation = _terrain(
        inputs={
            "area": _area(),
            "metrics": ["profile"],
            "terrain": _grid(_flat_values()),
        }
    )
    assert observation.ok is False
    assert observation.error_code == "missing_input"
    assert observation.error is not None
    assert "path" in observation.error


def test_flat_dem_elevation_statistics() -> None:
    observation = _terrain(
        inputs={
            "area": _area(),
            "metrics": ["elevation", "relief"],
            "terrain": _grid(_flat_values()),
        }
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["operation"] == "terrain"
    assert observation.result["method"] == "horn_dem"
    stats = observation.result["statistics"]["elevation"]
    assert stats["min_m"] == pytest.approx(_FLAT_M)
    assert stats["max_m"] == pytest.approx(_FLAT_M)
    assert stats["mean_m"] == pytest.approx(_FLAT_M)
    assert observation.result["statistics"]["relief"]["relief_m"] == pytest.approx(0.0)
    assert observation.result["statistics"]["relief"]["relief_class"] == "plain"
    assert observation.result["applied"]["dem_source"] == "grid"
    assert "confirmed_location" not in _nested_keys(observation.result)
    joined = "".join(observation.result["assumptions"])
    assert "Horn" in joined
    assert "栅格" in joined


def test_route_statistics_exclude_off_route_peak_until_area_is_selected() -> None:
    values = np.zeros((10, 10))
    values[6, 6] = 900
    grid = {"values": values, "bounds": [0, 0, .01, .01]}
    inputs = {"path": [[.0015, .0015], [.0085, .0085]], "terrain": grid,
              "metrics": ["profile", "elevation", "relief"]}
    along = _terrain(inputs=inputs)
    area = _terrain(inputs={**inputs, "area": {"bbox": [0, 0, .01, .01]}})
    assert along.ok and area.ok
    assert along.result["applied"]["statistics_scope"] == "path"
    assert along.result["statistics"]["elevation"]["max_m"] == 0
    assert along.result["statistics"]["relief"]["relief_m"] == 0
    assert area.result["applied"]["statistics_scope"] == "area"
    assert area.result["statistics"]["elevation"]["max_m"] == 900
    assert area.result["profile"] == along.result["profile"]


@pytest.mark.parametrize("connected", [True, False])
def test_multiline_profiles_include_every_part_without_sampling_gaps(connected) -> None:
    values = np.zeros((10, 10))
    a, b = [.0005, .0055], [.0025, .0055]
    c, d = (b if connected else [.0065, .0055]), [.0085, .0055]
    if not connected:
        values[:, 4] = -9999
    grid = {"values": values, "bounds": [0, 0, .01, .01], "nodata": -9999}
    line = {"type": "MultiLineString", "coordinates": [[a, b], [c, d]]}
    inputs = {"terrain": grid, "metrics": ["profile", "elevation"]}
    output = _terrain(inputs={**inputs, "path": line})
    assert output.ok
    profile = output.result["profile"]
    assert profile[-1]["lon"] == d[0]
    if connected:
        simple = _terrain(inputs={**inputs, "path": [a, b, d]})
        assert profile == simple.result["profile"]
    else:
        left = [p for p in profile if p["part_index"] == 0]
        right = [p for p in profile if p["part_index"] == 1]
        assert left[-1]["lon"] == b[0] and right[0]["lon"] == c[0]
        assert right[0]["distance_m"] == left[-1]["distance_m"]
        assert profile[-1]["distance_m"] == pytest.approx(445.3, abs=0.1)


def test_east_ramp_slope_and_west_facing_aspect() -> None:
    observation = _terrain(
        inputs={
            "area": _area(),
            "metrics": ["slope", "aspect"],
            "terrain": _grid(_east_ramp_values()),
        }
    )
    assert observation.ok is True
    assert observation.result is not None
    slope = observation.result["statistics"]["slope"]
    assert slope["mean_deg"] == pytest.approx(45.0, abs=2.0)
    aspect_mean = observation.result["statistics"]["aspect"]["mean_deg"]
    assert aspect_mean is not None
    assert aspect_mean == pytest.approx(270.0, abs=15.0)


def test_south_up_geographic_slope_faces_south_and_edges_do_not_count_as_flat() -> None:
    rise_north = np.tile(np.arange(6)[:, None], (1, 6))
    terrain = {"values": rise_north, "transform": [0.0001, 0, 0, 0, 0.0001, 0], "crs": "wgs84"}
    result = _terrain(inputs={"metrics": ["aspect"], "area": [0, 0, 0.0006, 0.0006], "terrain": terrain})
    assert result.ok
    assert result.result["statistics"]["aspect"] == {"mean_deg": 180.0, "flat_fraction": 0.0}


@pytest.mark.parametrize("a,b,d,e", [(-5, 0, 0, -10), (0, 10, 5, 0), (4, 3, 1, -5)])
def test_affine_reflection_rotation_and_shear_preserve_projected_gradient(a, b, d, e) -> None:
    row, col = np.indices((7, 7))
    x = a * (col + 0.5) + b * (row + 0.5)
    y = d * (col + 0.5) + e * (row + 0.5)
    # World Mercator has true scale in both directions on the equator.
    terrain = {"values": 0.6*x + 0.8*y, "transform": [a, b, 0, d, e, 0], "crs": "EPSG:3395"}
    result = _terrain(inputs={"metrics": ["slope", "aspect"], "area": [-0.001, -0.001, 0.001, 0.001],
                              "terrain": terrain})
    assert result.ok
    stats = result.result["statistics"]
    assert stats["slope"]["mean_deg"] == pytest.approx(45.0, abs=0.1)
    assert stats["aspect"]["mean_deg"] == pytest.approx(216.87, abs=0.1)
    assert stats["aspect"]["flat_fraction"] == 0.0


@pytest.mark.parametrize("crs", ["EPSG:3857", "EPSG:3413"])
def test_projected_gradient_uses_metres_on_the_ground_and_true_north(crs) -> None:
    to_xy = Transformer.from_crs(4326, crs, always_xy=True)
    to_ll = Transformer.from_crs(crs, 4326, always_xy=True)
    x, y = to_xy.transform(10, 60)
    rows, cols = np.indices((5, 5))
    lon, lat = to_ll.transform(x + (cols + 0.5)*100, y - (rows + 0.5)*100)
    azimuth, _, distance = Geod(ellps="WGS84").inv(np.full_like(lon, 10), np.full_like(lat, 60), lon, lat)
    rise_due_east = distance * np.sin(np.radians(azimuth))
    grid = {"values": rise_due_east, "transform": [100, 0, x, 0, -100, y], "crs": crs}
    result = _terrain(inputs={"metrics": ["slope", "aspect"], "terrain": grid,
                              "area": [9.95, 59.95, 10.05, 60.05]})
    assert result.ok
    assert result.result["statistics"]["slope"]["mean_deg"] == pytest.approx(45.0, abs=0.1)
    assert result.result["statistics"]["aspect"]["mean_deg"] == pytest.approx(270.0, abs=0.1)


@pytest.mark.parametrize("neighbor,expected", [(-9999, None), (50, 0.0), (55, 5.0)])
def test_ruggedness_requires_an_observed_height_difference(neighbor, expected) -> None:
    grid = _grid([[-9999, neighbor, -9999], [-9999, 50, -9999], [-9999, -9999, -9999]])
    result = _terrain(inputs={"metrics": ["relief"], "terrain": {**grid, "nodata": -9999}, "area": _area()})
    assert result.ok
    assert result.result["statistics"]["relief"]["tri_m"] == expected
    if expected is None:
        assert result.result["statistics"]["relief"]["relief_class"] is None


@pytest.mark.parametrize("values,expected", [
    ([[2, 2], [2, 2]], None),
    ([[2, -9999, 2], [2, 2, 2], [2, 2, 2]], None),
    ([[2, 2, 2], [2, 2, 2], [2, 2, 2]], 1.0),
])
def test_flat_fraction_requires_an_observed_slope(values, expected) -> None:
    terrain = {**_grid(values), "nodata": -9999}
    result = _terrain(inputs={"metrics": ["aspect"], "area": _area(), "terrain": terrain})
    assert result.ok
    assert result.result["statistics"]["aspect"] == {"mean_deg": None, "flat_fraction": expected}


def test_polygon_statistics_only_include_centers_inside_or_on_the_ring() -> None:
    values = np.ones((10, 10))
    values[0, 9] = 999
    grid = _grid(values, west=0, south=0, east=10, north=10)
    result = _terrain(inputs={
        "area": {"polygon": [[0, 0], [10, 0], [0, 10]]},
        "metrics": ["elevation"], "terrain": grid,
    })
    assert result.ok and result.result is not None
    assert result.result["applied"]["sample_count"] == 55
    assert result.result["statistics"]["elevation"]["max_m"] == 1


def test_circle_statistics_exclude_bbox_corners() -> None:
    values = np.ones((5, 5))
    values[1, 1] = 999
    grid = _grid(values, west=-0.0025, south=-0.0025, east=0.0025, north=0.0025)
    result = _terrain(inputs={
        "area": {"lat": 0, "lon": 0, "radius_m": 125},
        "metrics": ["elevation"], "terrain": grid,
    })
    assert result.ok and result.result is not None
    assert result.result["applied"]["sample_count"] == 5
    assert result.result["statistics"]["elevation"]["max_m"] == 1


def test_tagged_terrain_inputs_sample_the_same_beijing_raster_cells() -> None:
    from tool._crs import wgs84_to_gcj02

    grid = _grid(np.arange(400).reshape(20, 20), west=116.395, east=116.399,
                 south=39.906, north=39.91)
    a, b = (116.39687, 39.90786), (116.39729, 39.90832)
    gcj_a, gcj_b = wgs84_to_gcj02(*a), wgs84_to_gcj02(*b)
    corners = [a, (b[0], a[1]), b]
    pairs = [
        ({"area":{"lon":a[0], "lat":a[1], "radius_m":35}},
         {"area":{"center":{"lon":gcj_a[0], "lat":gcj_a[1]}, "radius_m":35, "crs":"GCJ-02"}}),
        ({"area":{"bbox":[*a, *b]}}, {"area":{"bbox":[*gcj_a, *gcj_b], "crs":"gcj02"}}),
        ({"area":{"polygon":corners}}, {"area":{"polygon":[wgs84_to_gcj02(*p) for p in corners], "crs":"gcj02"}}),
        ({"path":[a, b]}, {"path":{"type":"Feature", "crs":"gcj02",
                                   "geometry":{"type":"LineString", "coordinates":[gcj_a, gcj_b]}}}),
    ]
    for plain, tagged in pairs:
        inputs = {"terrain":grid, "metrics":["elevation"]}
        baseline, actual = [_terrain(inputs={**inputs, **params}) for params in (plain, tagged)]
        assert baseline.ok and actual.ok, (baseline.error, actual.error)
        assert actual.result["statistics"] == baseline.result["statistics"]


@pytest.mark.parametrize("as_geotiff", [False, True])
def test_projected_dem_matches_wgs84_request_and_supports_slope_and_profile(tmp_path, as_geotiff) -> None:
    from rasterio import open as open_raster
    from rasterio.transform import from_bounds

    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)
    x, y = to_utm.transform(13.4, 52.5)
    bounds = [x - 55, y - 55, x + 55, y + 55]
    values = np.tile(np.arange(11, dtype="float32") * 10, (11, 1))
    terrain = {"values": values, "bounds": bounds, "crs": "EPSG:32633"}
    if as_geotiff:
        path = tmp_path / "berlin.tif"
        with open_raster(path, "w", driver="GTiff", width=11, height=11, count=1,
                         dtype="float32", crs="EPSG:32633", transform=from_bounds(*bounds, 11, 11)) as dst:
            dst.write(values, 1)
        terrain = str(path)
    result = _terrain(inputs={
        "area": {"lon": 13.4, "lat": 52.5, "radius_m": 11},
        "path": [[13.4, 52.5], [13.4001, 52.5]],
        "metrics": ["elevation", "slope", "profile"], "terrain": terrain,
    })
    assert result.ok and result.result is not None
    assert result.result["applied"]["sample_count"] == 5
    assert result.result["coverage"]["crs"] == "wgs84"
    west, south, east, north = result.result["coverage"]["bbox"]
    assert west < 13.4 < east and south < 52.5 < north
    assert result.result["statistics"]["elevation"]["mean_m"] == pytest.approx(50)
    assert result.result["statistics"]["slope"]["mean_deg"] == pytest.approx(45)
    assert result.result["profile"][0]["elevation_m"] == pytest.approx(50)


def test_path_profile_monotonic_distance_and_end_elevation() -> None:
    observation = _terrain(
        inputs={
            "path": [[_WEST + 0.0001, 0.00025], [_EAST - 0.0001, 0.00025]],
            "metrics": ["profile", "elevation"],
            "terrain": _grid(_east_ramp_values()),
        }
    )
    assert observation.ok is True
    assert observation.result is not None
    profile = observation.result["profile"]
    assert len(profile) >= 2
    distances = [item["distance_m"] for item in profile]
    assert distances == sorted(distances)
    assert distances[0] == pytest.approx(0.0, abs=0.1)
    assert profile[0]["elevation_m"] < profile[-1]["elevation_m"]
    start_expected = 0.0001 * _METERS_PER_DEG
    end_expected = (_EAST - _WEST - 0.0001) * _METERS_PER_DEG
    assert profile[0]["elevation_m"] == pytest.approx(start_expected, rel=0.15)
    assert profile[-1]["elevation_m"] == pytest.approx(end_expected, rel=0.15)


@pytest.mark.parametrize("metrics", [["profile"], ["profile", "elevation"]])
def test_profile_between_pixel_centres(metrics) -> None:
    grid = {"values": np.full((6, 8), 15), "bounds": [0, 0, .008, .006]}
    observation = _terrain(inputs={"path": [[.0015, .003], [.0065, .003]], "terrain": grid, "metrics": metrics})
    assert observation.ok
    assert all(p["elevation_m"] == 15 for p in observation.result["profile"])
    if "elevation" in metrics:
        assert observation.result["statistics"]["elevation"]["mean_m"] == 15
    grid["values"] = np.full((6, 8), -9999)
    grid["nodata"] = -9999
    missing = _terrain(inputs={"path": [[.0015, .003], [.0065, .003]], "terrain": grid, "metrics": metrics})
    assert not missing.ok and missing.error_code == "engine_unavailable"


@pytest.mark.parametrize("mask", [True, False])
def test_elevation_decoding_matches_across_raster_readers(tmp_path, mask) -> None:
    import rasterio
    from rasterio.transform import from_origin
    from tool.terrain_analysis._terrain import _load_geotiff, _load_geotiff_bytes
    from tool.visibility_analysis._sightline import _load_geotiff as load_visibility

    path = tmp_path / "encoded.tif"
    raw = np.array([[0, 20], [30, -9999]], dtype="int16")
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
        path, "w", driver="GTiff", width=2, height=2, count=1, dtype="int16", crs="EPSG:4326",
        transform=from_origin(0, .02, .01, .01), nodata=None if mask else -9999,
    ) as dst:
        dst.write(raw, 1)
        dst.scales = (0.5,)
        dst.offsets = (-9999,)
        if mask:
            dst.write_mask((raw != -9999).astype("uint8") * 255)
    for grid in (_load_geotiff(path), _load_geotiff_bytes(path.read_bytes(), dataset="encoded", kind="dem"),
                 load_visibility(path, kind="dem")):
        # The physical elevation of the first valid cell equals the raw nodata code.
        np.testing.assert_equal(grid.values, [[-9999, -9989], [-9984, np.nan]])
        assert grid.sample(.001, .019) == -9999
        assert grid.sample(.019, .001) is None


def test_previous_tool_result_terrain_grid() -> None:
    terrain = _grid(_flat_values())
    ctx = RuntimeContext(previous_tool_result={"ok": True, "result": terrain, "error_code": None})
    observation = _terrain(
        inputs={
            "area": _area(),
            "metrics": ["elevation"],
            "terrain": "$previous_tool_result",
        },
        ctx=ctx,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["dem_source"] == "grid"
    assert observation.result["statistics"]["elevation"]["mean_m"] == pytest.approx(_FLAT_M)


def test_injected_grid_without_terrain_field() -> None:
    ctx = RuntimeContext(extras={"terrain_analysis_dem": _grid(_flat_values())})
    observation = _terrain(inputs={"area": _area(), "metrics": ["elevation"]}, ctx=ctx)
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["dem_source"] == "injected"


def test_geotiff_path_roundtrip(tmp_path: Any) -> None:
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_bounds

    path = tmp_path / "flat.tif"
    transform = from_bounds(_WEST, _SOUTH, _EAST, _NORTH, _COLS, _ROWS)
    array = np.full((_ROWS, _COLS), _FLAT_M, dtype=np.float32)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=_ROWS,
        width=_COLS,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(array, 1)
    observation = _terrain(
        inputs={
            "area": _area(),
            "metrics": ["elevation"],
            "terrain": str(path),
        }
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["dem_source"] == "geotiff"
    assert observation.result["statistics"]["elevation"]["mean_m"] == pytest.approx(_FLAT_M)


def test_fake_opentopography_provider_receives_bbox() -> None:
    class FakeDemProvider:
        name = "fake_ot"

        def __init__(self) -> None:
            self.requests: list[BBox] = []

        def fetch(self, bbox: BBox, *, demtype: str) -> DemGrid:
            self.requests.append(bbox)
            assert demtype
            values = np.asarray(_flat_values(), dtype=float)
            dx = (_EAST - _WEST) / _COLS
            dy = (_SOUTH - _NORTH) / _ROWS
            return DemGrid(
                values=values,
                transform=(dx, 0.0, _WEST, 0.0, dy, _NORTH),
                kind="dem",
                crs="wgs84",
                dataset=demtype,
            )

    fake = FakeDemProvider()
    ctx = RuntimeContext(extras={"terrain_analysis_provider": fake})
    observation = _terrain(inputs={"area": _area(), "metrics": ["elevation"]}, ctx=ctx)
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["dem_source"] == "fake_ot"
    assert len(fake.requests) == 1
    request = fake.requests[0]
    assert request.west == pytest.approx(_WEST)
    assert request.south == pytest.approx(_SOUTH)
    assert request.east == pytest.approx(_EAST)
    assert request.north == pytest.approx(_NORTH)


def test_allow_real_api_false_without_local_dem_is_engine_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "false")
    observation = _terrain(inputs={"area": _area(), "metrics": ["elevation"]})
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"
    assert observation.error is not None
    assert "ALLOW_REAL_TOOL_API" in observation.error


def test_remote_dem_url_is_rejected() -> None:
    observation = _terrain(
        inputs={
            "area": _area(),
            "metrics": ["elevation"],
            "terrain": "https://example.com/dem.tif",
        }
    )
    assert observation.ok is False
    assert observation.error_code == "invalid_input"
    assert observation.error is not None
    assert "远程" in observation.error


def test_coarse_resolution_assumption_and_integer_relief() -> None:
    west, south, east, north = 0.0, 0.0, 0.03, 0.03
    rows, cols = 5, 5
    values = [[10.4 + col * 12.6 for col in range(cols)] for _ in range(rows)]
    observation = _terrain(
        inputs={
            "area": {"west": west, "south": south, "east": east, "north": north},
            "metrics": ["elevation", "relief"],
            "terrain": _grid(
                values,
                west=west,
                south=south,
                east=east,
                north=north,
                dataset="COP30",
            ),
        }
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["resolution_m"] >= 30
    relief = observation.result["statistics"]["relief"]["relief_m"]
    assert relief == float(round(relief))
    mean_m = observation.result["statistics"]["elevation"]["mean_m"]
    assert mean_m == float(round(mean_m))
    joined = "".join(observation.result["assumptions"])
    assert "局部高差" in joined
    assert observation.result["statistics"]["relief"]["relief_class"] in {"plain", "hill", "mountain"}
