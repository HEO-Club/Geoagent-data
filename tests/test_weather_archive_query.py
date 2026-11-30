"""weather_archive_query 执行器测试；禁止真实付费 API。"""

from __future__ import annotations

import json
from datetime import timedelta
from io import BytesIO
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from PIL import Image

from tool import execute
from tool.contract import Observation, RuntimeContext
from tool.weather_archive_query import _archive as archive_mod
from tool.weather_archive_query._archive import (
    LayerFetchRequest,
    SeriesRequest,
)


class FakeTimeseriesProvider:
    """测试替身：记录时序请求并返回 Open-Meteo 风格 JSON。"""

    name = "fake-open-meteo"

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.payload = payload
        self.calls: list[SeriesRequest] = []

    def fetch_series(self, request: SeriesRequest) -> dict[str, Any]:
        self.calls.append(request)
        if self.payload is not None:
            return dict(self.payload)
        return _sample_series(request)


class FakeLayerProvider:
    """测试替身：记录图层请求并返回 PNG。"""

    name = "fake-gibs"

    def __init__(self, png: bytes | None = None) -> None:
        self.png = png if png is not None else _png_bytes()
        self.calls: list[LayerFetchRequest] = []

    def fetch_map(self, request: LayerFetchRequest) -> bytes:
        self.calls.append(request)
        return self.png


def _png_bytes(color: tuple[int, int, int] = (180, 190, 210)) -> bytes:
    image = Image.new("RGB", (8, 8), color=color)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _sample_series(request: SeriesRequest) -> dict[str, Any]:
    start = request.start
    end = request.end
    days = (end - start).days + 1
    iso = [(start + timedelta(days=offset)).isoformat() for offset in range(days)]
    daily: dict[str, Any] = {"time": iso}
    daily_units: dict[str, str] = {"time": "iso8601"}
    for name in request.daily:
        if name == "precipitation_sum":
            daily[name] = [0.0 if index % 2 else 3.2 for index in range(days)]
            daily_units[name] = "mm"
        elif name == "rain_sum":
            daily[name] = [0.0 if index % 2 or index % 3 == 0 else 3.2 for index in range(days)]
            daily_units[name] = "mm"
        elif name == "snowfall_sum":
            daily[name] = [0.0 if index % 3 else 1.5 for index in range(days)]
            daily_units[name] = "cm"
        elif name == "weather_code":
            daily[name] = [1 if index % 2 else 71 for index in range(days)]
            daily_units[name] = "wmo code"
        else:
            daily[name] = [2.0 + index for index in range(days)]
            daily_units[name] = "°C"
    hourly: dict[str, Any] = {"time": [f"{day}T00:00" for day in iso]}
    hourly_units: dict[str, str] = {"time": "iso8601"}
    for name in request.hourly:
        if name == "cloud_cover":
            hourly[name] = [80.0 if index % 2 else 12.0 for index in range(days)]
            hourly_units[name] = "%"
        elif name == "snow_depth":
            hourly[name] = [0.05 if index % 3 else 0.0 for index in range(days)]
            hourly_units[name] = "m"
        elif name == "snowfall":
            hourly[name] = [0.4 if index % 3 == 0 else 0.0 for index in range(days)]
            hourly_units[name] = "cm"
        elif name == "precipitation":
            hourly[name] = [1.0 if index % 2 else 0.0 for index in range(days)]
            hourly_units[name] = "mm"
        else:
            hourly[name] = [10.0 + index for index in range(days)]
            hourly_units[name] = "m"
    payload: dict[str, Any] = {
        "latitude": request.latitude,
        "longitude": request.longitude,
        "confirmed_location": "MUST NOT LEAK",
        "raw_content": "MUST NOT LEAK",
    }
    if request.daily:
        payload["daily"] = daily
        payload["daily_units"] = daily_units
    if request.hourly:
        payload["hourly"] = hourly
        payload["hourly_units"] = hourly_units
    return payload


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


def _call(
    operation: str,
    *,
    inputs: dict[str, Any] | None = None,
    timeseries: FakeTimeseriesProvider | None = None,
    layers: FakeLayerProvider | None = None,
    ctx: RuntimeContext | None = None,
) -> Observation:
    payload: dict[str, Any] = {
        "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
        "time_range": "2020-01-01/2020-01-03",
    }
    if inputs:
        payload.update(inputs)
    runtime = ctx if ctx is not None else RuntimeContext()
    series_engine = timeseries if timeseries is not None else FakeTimeseriesProvider()
    layer_engine = layers if layers is not None else FakeLayerProvider()
    runtime.extras.setdefault("weather_archive_timeseries_provider", series_engine)
    runtime.extras.setdefault("weather_archive_layer_provider", layer_engine)
    return execute(
        "weather_archive_query",
        operation,
        purpose="查询气象档案",
        inputs=payload,
        ctx=runtime,
    )


class _FakeHttpResponse:
    def __init__(self, payload: bytes) -> None:
        self._body = payload

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_missing_area_is_missing_input() -> None:
    observation = _call("weather", inputs={"area": None})
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_missing_time_range_is_missing_input() -> None:
    observation = _call("weather", inputs={"time_range": None})
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_dates_outside_the_archive_never_call_the_provider() -> None:
    series = FakeTimeseriesProvider()
    early = _call(
        "weather",
        inputs={"area": {"lat": 89.9, "lon": 179.9, "radius_m": 500000}, "time_range": "1000-01-01/2099-12-31"},
        timeseries=series,
    )
    assert early.ok is False
    assert early.error_code == "invalid_time_range"
    assert early.error is not None
    assert "1940-01-01" in early.error
    assert series.calls == []

    future = _call(
        "cloud_cover",
        inputs={"area": [-179.9, -89.9, 179.9, 89.9], "time_range": "2099"},
        timeseries=series,
    )
    assert future.ok is False
    assert future.error_code == "invalid_time_range"
    assert future.error is not None
    assert "最晚到" in future.error
    assert series.calls == []


def test_empty_inputs_are_missing_input() -> None:
    observation = execute(
        "weather_archive_query",
        "weather",
        purpose="scaffold",
        inputs={},
    )
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_place_name_without_geometry_is_missing_input() -> None:
    observation = _call("weather", inputs={"area": "郑州市"})
    assert observation.ok is False
    assert observation.error_code == "missing_input"
    assert observation.error is not None
    assert "geocode" in observation.error


def test_weather_default_only_hits_timeseries() -> None:
    series = FakeTimeseriesProvider()
    layers = FakeLayerProvider()
    observation = _call("weather", timeseries=series, layers=layers)
    assert observation.ok is True
    assert observation.result is not None
    assert series.calls
    assert layers.calls == []
    block = observation.result["series"]
    assert block["provider"] == "open-meteo"
    assert block["data_source"] == "Open-Meteo Archive"
    assert block["data_type"] == "reanalysis_grid"
    assert block["evidence_kind"] == "time_series"
    assert "temperature_2m_mean" in block["values"]
    assert "precipitation_sum" in block["units"]
    assert observation.result["time_range"] == {"start": "2020-01-01", "end": "2020-01-03"}
    assert "layers" not in observation.result
    keys = _nested_keys(observation.result)
    assert "confirmed_location" not in keys
    assert "raw_content" not in keys
    assert any("再分析格点" in item for item in observation.result["assumptions"])


def test_rain_snow_and_total_filters_use_distinct_columns() -> None:
    ctx = RuntimeContext()
    series = FakeTimeseriesProvider({"daily": {
        "time": ["2020-01-01", "2020-01-02", "2020-01-03"],
        "rain_sum": [0, 4, 0], "precipitation_sum": [6, 4, 0], "snowfall_sum": [4.2, 0, 0],
    }})
    source = _call("weather", inputs={"variables": ["rain_sum", "降雨", "总降水量", "降雪量"]}, timeseries=series, ctx=ctx)
    assert source.ok
    assert series.calls[0].daily == ("rain_sum", "precipitation_sum", "snowfall_sum")
    for variable, days in [
        ("雨量", ["2020-01-02"]), ("rainfall", ["2020-01-02"]),
        ("precipitation_sum", ["2020-01-01", "2020-01-02"]), ("降雪", ["2020-01-01"]),
    ]:
        refined = _call("refine_range", inputs={"source_result": source.session, "condition": f"{variable} > 0"}, ctx=ctx)
        assert refined.ok and refined.result["matched_dates"] == days


def test_legacy_precipitation_does_not_supply_rain_or_verified_model() -> None:
    source = {"series": {"values": {"precipitation_sum": [6]}, "times": ["2020-01-01"],
                         "provider": "open-meteo", "data_source": "ERA5"}}
    failed = _call("refine_range", inputs={"source_result": source, "area": None, "condition": "rain > 0"})
    assert failed.error_code == "invalid_input"
    assert "rain_sum" in failed.error
    total = _call("refine_range", inputs={"source_result": source, "area": None, "condition": "降水 > 0"})
    assert total.ok and total.result["matched_dates"] == ["2020-01-01"]
    assert total.result["series"]["data_source"] == "Open-Meteo Archive"
    assert "model_selection" not in total.result["series"]


def test_cloud_cover_default_hits_both_backends() -> None:
    series = FakeTimeseriesProvider()
    layers = FakeLayerProvider()
    observation = _call("cloud_cover", timeseries=series, layers=layers)
    assert observation.ok is True
    assert observation.result is not None
    assert series.calls
    assert layers.calls
    assert observation.result["series"]["values"]["cloud_cover"]
    layer = observation.result["layers"][0]
    assert layer["provider"] == "nasa_gibs"
    assert layer["data_type"] == "remote_sensing_layer"
    assert layer["evidence_kind"] == "imagery"
    assert layer["layer"] == "MODIS_Terra_CorrectedReflectance_TrueColor"
    assert layer["image_id"]
    assert layer["variable_kind"] == "cloud_cover"
    assert "image_ids" in observation.artifacts
    assert layers.calls[0].time.isoformat() == "2020-01-01"


def test_open_meteo_provider_skips_gibs() -> None:
    series = FakeTimeseriesProvider()
    layers = FakeLayerProvider()
    observation = _call(
        "cloud_cover",
        inputs={"provider": "open-meteo"},
        timeseries=series,
        layers=layers,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert series.calls
    assert layers.calls == []
    assert "layers" not in observation.result


@pytest.mark.parametrize(("provider", "variables"), [
    ("open-meteo", ["snow_cover_fraction"]),
    ("gibs", ["precipitation_sum"]),
    ("gibs", ["cloud_cover", "precipitation_sum"]),
    ("open-meteo", ["snow_depth", "snow_cover_fraction"]),
])
def test_incompatible_explicit_variables_fail_before_provider_calls(provider, variables):
    series, layers = FakeTimeseriesProvider(), FakeLayerProvider()
    obs = _call("weather", inputs={"provider": provider, "variables": variables}, timeseries=series, layers=layers)
    assert not obs.ok and obs.error_code == "invalid_input"
    assert not series.calls and not layers.calls


def test_weather_automatically_acquires_the_backends_for_explicit_variables():
    obs = _call("weather", inputs={"variables": ["precipitation_sum", "snow_cover_fraction"]})
    assert obs.ok and "precipitation_sum" in obs.result["series"]["values"]
    assert [layer["variable_kind"] for layer in obs.result["layers"]] == ["snow_cover_fraction"]


def test_implicit_snow_defaults_are_limited_to_selected_provider():
    obs = _call("snow_cover", inputs={"provider": "gibs"})
    assert obs.ok and obs.result["applied"]["variables"] == ["snow_cover_fraction"]
    assert obs.result["applied"]["backends"] == {"timeseries": False, "layers": True}


def test_snow_cover_keeps_depth_and_ndsi_separate() -> None:
    series = FakeTimeseriesProvider()
    layers = FakeLayerProvider()
    observation = _call("snow_cover", timeseries=series, layers=layers)
    assert observation.ok is True
    assert observation.result is not None
    values = observation.result["series"]["values"]
    kinds = {item["kind"] for item in observation.result["series"]["variables"]}
    assert "snow_depth" in values
    assert "snowfall_sum" in values
    assert "snow_depth" in kinds
    assert "snowfall" in kinds
    assert "snow_cover_fraction" not in values
    layer = observation.result["layers"][0]
    assert layer["layer"] == "MODIS_Terra_NDSI_Snow_Cover"
    assert layer["variable_kind"] == "snow_cover_fraction"
    assert any("积雪深度" in item for item in observation.result["assumptions"])


@pytest.mark.parametrize("condition", [
    "precipitation_sum > 0",
    {"variable": "precipitation_sum", "op": ">", "value": 0, "threshold": 1000},
    {"variable": "precipitation_sum", "op": ">", "threshold": 0},
])
def test_refine_range_filters_dates_without_network(condition: Any) -> None:
    series = FakeTimeseriesProvider()
    layers = FakeLayerProvider()
    ctx = RuntimeContext()
    opened = _call("weather", timeseries=series, layers=layers, ctx=ctx)
    assert opened.ok is True
    assert opened.result is not None
    series_calls = len(series.calls)
    layer_calls = len(layers.calls)
    refined = execute(
        "weather_archive_query",
        "refine_range",
        purpose="筛出有降水的日期",
        inputs={
            "source_result": opened.session,
            "time_range": "2020-01-01/2020-01-03",
            "condition": condition,
        },
        ctx=ctx,
    )
    assert refined.ok is True
    assert refined.result is not None
    assert len(series.calls) == series_calls
    assert len(layers.calls) == layer_calls
    assert refined.result["matched_dates"] == ["2020-01-01", "2020-01-03"]
    assert all(
        value is None or value > 0
        for value in refined.result["series"]["values"]["precipitation_sum"]
    )
    assert any("不下" in item for item in refined.result["assumptions"])


def test_snowfall_filter_requires_falling_snow_measurements():
    ctx = RuntimeContext()
    source = _call("weather", inputs={"variables": ["snow_depth"]}, ctx=ctx)
    assert source.ok
    result = _call("refine_range", inputs={"source_result": source.session, "condition": "snowfall_sum > 0"}, ctx=ctx)
    assert not result.ok and result.error_code == "invalid_input"
    assert "snowfall_sum" in result.error
    depth = _call("refine_range", inputs={"source_result": source.session, "condition": "snow_depth > 0"}, ctx=ctx)
    assert depth.ok and depth.result["matched_dates"] == ["2020-01-02", "2020-01-03"]


@pytest.mark.parametrize("area", [
    {"bbox": [179, -17, -179, -16]},
    {"polygon": [[-179, -17], [179, -17], [179, -16], [-179, -16]]},
])
def test_dateline_area_queries_and_refines_its_own_series(area):
    provider = FakeTimeseriesProvider()
    ctx = RuntimeContext()
    source = _call("weather", inputs={"area": area}, timeseries=provider, ctx=ctx)
    assert source.ok and abs(provider.calls[0].longitude) == 180 and provider.calls[0].latitude == -16.5
    keep = _call("refine_range", inputs={"source_result": source.session, "area": area}, ctx=ctx)
    assert keep.ok
    outside = _call("refine_range", inputs={"source_result": source.session, "area": {"bbox": [-1, -17, 1, -16]}}, ctx=ctx)
    assert not outside.ok and outside.error_code == "area_mismatch"


@pytest.mark.parametrize("west", [10, 179])
def test_concave_polygon_samples_inside_its_own_area(west):
    ring = [[(west + x + 180) % 360 - 180, y] for x, y in
            [(0,0),(2,0),(2,.25),(.25,.25),(.25,2),(0,2)]]
    area = {"polygon":ring}
    ctx = RuntimeContext()
    provider = FakeTimeseriesProvider()
    source = _call("weather", inputs={"area":area}, ctx=ctx, timeseries=provider)
    assert source.ok
    x = (provider.calls[0].longitude - west) % 360
    y = provider.calls[0].latitude
    assert 0 < x < 2 and 0 < y < 2 and min(x, y) < .25
    refined = _call("refine_range", inputs={"area":area, "source_result":source.session}, ctx=ctx)
    assert refined.ok and refined.result["location"] == source.result["location"]
    assert len(provider.calls) == 1


def test_gibs_stitches_dateline_at_relative_pixel_width(monkeypatch):
    boxes = []
    def tile(url, **kwargs):
        params = parse_qs(urlparse(url).query)
        south, west, north, east = map(float, params["BBOX"][0].split(","))
        w, h = int(params["WIDTH"][0]), int(params["HEIGHT"][0])
        boxes.append((west, east, w))
        color = "red" if west > 0 else "blue"
        stream = BytesIO()
        Image.new("RGB", (w, h), color).save(stream, "PNG")
        return stream.getvalue()
    monkeypatch.setattr(archive_mod, "_http_bytes", tile)
    provider = archive_mod.NasaGibsWmsProvider(endpoint="https://example.test", timeout_sec=10,
                                                user_agent="tests", width=30, height=8)
    data = provider.fetch_map(LayerFetchRequest(bbox=archive_mod.BBox(178, -17, -179, -16), layer="snow",
                                                time=archive_mod.date(2020, 1, 1), width=30, height=8))
    assert boxes == [(178, 180, 20), (-180, -179, 10)]
    with Image.open(BytesIO(data)) as image:
        assert image.size == (30, 8)
        assert image.getpixel((19, 0)) == (255, 0, 0, 255)
        assert image.getpixel((20, 0)) == (0, 0, 255, 255)


def test_refine_range_no_match_is_ok_empty() -> None:
    series = FakeTimeseriesProvider()
    ctx = RuntimeContext()
    opened = _call("weather", timeseries=series, ctx=ctx)
    assert opened.result is not None
    refined = execute(
        "weather_archive_query",
        "refine_range",
        purpose="筛不到的条件",
        inputs={
            "source_result": "$previous_tool_result",
            "time_range": "2020-01-01/2020-01-03",
            "condition": {"variable": "precipitation_sum", "op": ">", "value": 1000},
        },
        ctx=ctx,
    )
    assert refined.ok is True
    assert refined.result is not None
    assert refined.result["matched_dates"] == []
    assert refined.result["series"]["times"] == []


@pytest.mark.parametrize(("area", "accepted"), [
    ({"lon": 13.4, "lat": 52.5}, True),
    ({"lon": 13.4001, "lat": 52.5, "radius_m": 100}, True),
    ({"bbox": [13.39, 52.49, 13.41, 52.51]}, True),
    ({"polygon": [[13.4, 52.5], [13.41, 52.5], [13.4, 52.51]]}, True),
    ({"lon": 139.7, "lat": 35.7}, False),
    ({"bbox":[139.6,35.6,139.8,35.8]}, False),
    ("Tokyo", False),
])
def test_refine_area_must_contain_series_point(area, accepted):
    ctx = RuntimeContext()
    provider = FakeTimeseriesProvider()
    source = _call("weather", inputs={"area":{"lon":13.4,"lat":52.5}}, timeseries=provider, ctx=ctx)
    assert source.ok
    result = _call("refine_range", inputs={"area":area, "source_result":source.session}, ctx=ctx)
    assert result.ok == accepted and len(provider.calls) == 1
    if accepted:
        assert result.result["location"] == source.result["location"]
    else:
        assert result.error_code == "area_mismatch" and result.result is None


@pytest.mark.parametrize("variables", [["precipitation_sum", "visibility"], ["visibility", "precipitation_sum"]])
def test_short_mixed_query_preserves_daily_rain_and_aggregates_visibility(variables):
    day = "2024-03-20"
    provider = FakeTimeseriesProvider({
        "daily": {"time": [day], "precipitation_sum": [12]},
        "hourly": {"time": [f"{day}T{hour:02d}:00" for hour in range(24)],
                   "precipitation": [1] * 12 + [0] * 12, "visibility": [500] * 12 + [1500] * 12},
    })
    ctx = RuntimeContext()
    result = _call("weather", inputs={"variables": variables, "time_range": day}, timeseries=provider, ctx=ctx)
    assert result.ok
    assert provider.calls[0].daily == ("precipitation_sum",)
    assert provider.calls[0].hourly == ("visibility",)
    series = result.result["series"]
    assert series["times"] == [day]
    assert series["values"] == {"precipitation_sum": [12], "visibility": [1000]}
    selected = execute("weather_archive_query", "refine_range", purpose="筛选雨量",
                       inputs={"source_result": result.session, "time_range": day, "condition": "precipitation_sum > 10"}, ctx=ctx)
    assert selected.ok and selected.result["matched_dates"] == [day]
    visibility = _call("weather", inputs={"variables": ["visibility"], "time_range": day}, timeseries=provider)
    assert visibility.result["series"]["time_step"] == "hour"
    assert len(visibility.result["series"]["times"]) == 24


def test_daily_wind_maximum_matches_when_also_requesting_visibility():
    dates = [f"2020-01-{day:02d}" for day in range(1, 16)]
    provider = FakeTimeseriesProvider({
        "daily": {"time": dates, "wind_speed_10m_max":[24]*15},
        "hourly": {"time":[f"{day}T{hour:02d}:00" for day in dates for hour in range(24)],
                   "wind_speed_10m":([24]+[0]*23)*15, "visibility":[10000]*360},
    })
    for variables in [["wind"], ["visibility", "wind"]]:
        ctx = RuntimeContext()
        window = "2020-01-01/2020-01-15"
        result = _call("weather", inputs={"variables":variables,"time_range":window}, timeseries=provider, ctx=ctx)
        assert result.ok and result.result["series"]["values"]["wind_speed_10m"] == [24]*15
        assert provider.calls[-1].daily == ("wind_speed_10m_max",)
        refined = execute("weather_archive_query", "refine_range", purpose="筛选有风日期", ctx=ctx,
                          inputs={"source_result":result.session, "time_range":window, "condition":"wind_speed_10m > 10"})
        assert refined.ok and refined.result["matched_dates"] == dates


def test_refine_range_rejects_natural_language_source() -> None:
    observation = execute(
        "weather_archive_query",
        "refine_range",
        purpose="假结果",
        inputs={
            "source_result": "上一次查到的下雪天",
            "time_range": "2020-01-01",
        },
    )
    assert observation.ok is False
    assert observation.error_code == "invalid_input"


def test_unknown_provider_is_unsupported() -> None:
    observation = _call("weather", inputs={"provider": "noaa-stations"})
    assert observation.ok is False
    assert observation.error_code == "unsupported_provider"


def test_allow_real_api_false_without_injection_is_unavailable() -> None:
    observation = execute(
        "weather_archive_query",
        "weather",
        purpose="无注入",
        inputs={
            "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
            "time_range": "2020-01-01",
        },
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"


@pytest.mark.parametrize("provider, configured_model, selected_model", [
    ("open-meteo", None, "best_match"), ("open-meteo", "era5_land", "era5_land"),
    ("ERA5", "era5_land", "era5"), ("era5-land", None, "era5_land"),
])
def test_openmeteo_http_query_shape(monkeypatch: Any, provider, configured_model, selected_model) -> None:
    calls: list[str] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        calls.append(str(request.full_url))
        body = {
            "daily": {
                "time": ["2020-01-01"],
                "temperature_2m_mean": [1.2],
                "precipitation_sum": [0.0],
                "weather_code": [1],
            },
            "daily_units": {
                "time": "iso8601",
                "temperature_2m_mean": "°C",
                "precipitation_sum": "mm",
                "weather_code": "wmo code",
            },
        }
        return _FakeHttpResponse(json.dumps(body).encode("utf-8"))

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    endpoint = "https://archive-api.open-meteo.com/v1/archive"
    if configured_model:
        endpoint += "?models=" + configured_model
    monkeypatch.setenv("WEATHER_ARCHIVE_OPENMETEO_ENDPOINT", endpoint)
    monkeypatch.setattr(archive_mod.urllib.request, "urlopen", fake_urlopen)
    observation = execute(
        "weather_archive_query",
        "weather",
        purpose="组装 Open-Meteo",
        inputs={
            "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
            "time_range": "2020-01-01",
            "provider": provider,
        },
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert calls
    parsed = urlparse(calls[0])
    params = parse_qs(parsed.query)
    assert "archive-api.open-meteo.com" in parsed.netloc
    assert "latitude" in params
    assert "longitude" in params
    assert params["start_date"] == ["2020-01-01"]
    assert "temperature_2m_mean" in params["daily"][0]
    assert params.get("models", ["best_match"]) == [selected_model]
    assert observation.result["series"]["model_selection"] == selected_model


def test_gibs_http_query_shape(monkeypatch: Any) -> None:
    calls: list[str] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        url = str(request.full_url)
        calls.append(url)
        parsed = urlparse(url)
        params = parse_qs(parsed.query)
        if params.get("REQUEST") == ["GetMap"]:
            return _FakeHttpResponse(_png_bytes())
        body = {
            "hourly": {"time": ["2020-01-01T00:00"], "cloud_cover": [40.0]},
            "hourly_units": {"time": "iso8601", "cloud_cover": "%"},
        }
        return _FakeHttpResponse(json.dumps(body).encode("utf-8"))

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(archive_mod.urllib.request, "urlopen", fake_urlopen)
    observation = execute(
        "weather_archive_query",
        "cloud_cover",
        purpose="组装 GIBS",
        inputs={
            "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
            "time_range": "2020-01-01",
        },
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    gibs = [url for url in calls if "gibs.earthdata.nasa.gov" in url]
    assert gibs
    params = parse_qs(urlparse(gibs[0]).query)
    assert params["REQUEST"] == ["GetMap"]
    assert params["LAYERS"] == ["MODIS_Terra_CorrectedReflectance_TrueColor"]
    assert params["TIME"] == ["2020-01-01"]
    assert params["CRS"] == ["EPSG:4326"]
    south, west, north, east = params["BBOX"][0].split(",")
    assert float(south) < float(north)
    assert float(west) < float(east)


def test_transport_drop_is_retried_twice(monkeypatch: Any) -> None:
    attempts = {"count": 0}

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del request, timeout
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise archive_mod.urllib.error.URLError(OSError("UNEXPECTED_EOF_WHILE_READING"))
        body = {
            "daily": {
                "time": ["2020-01-01"],
                "temperature_2m_mean": [1.2],
                "precipitation_sum": [0.0],
                "weather_code": [1],
            },
            "daily_units": {
                "time": "iso8601",
                "temperature_2m_mean": "°C",
                "precipitation_sum": "mm",
                "weather_code": "wmo code",
            },
        }
        return _FakeHttpResponse(json.dumps(body).encode("utf-8"))

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(archive_mod.urllib.request, "urlopen", fake_urlopen)
    observation = execute(
        "weather_archive_query",
        "weather",
        purpose="连接中断后重试",
        inputs={
            "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
            "time_range": "2020-01-01",
            "provider": "open-meteo",
        },
        ctx=RuntimeContext(),
    )
    assert attempts["count"] == 3
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["series"]["values"]["temperature_2m_mean"] == [1.2]


def test_http_error_is_not_retried(monkeypatch: Any) -> None:
    attempts = {"count": 0}

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        attempts["count"] += 1
        raise archive_mod.urllib.error.HTTPError(
            str(request.full_url),
            400,
            "Bad Request",
            hdrs=None,
            fp=BytesIO(b'{"error":true,"reason":"Bad Request"}'),
        )

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setattr(archive_mod.urllib.request, "urlopen", fake_urlopen)
    observation = execute(
        "weather_archive_query",
        "weather",
        purpose="上游拒绝不重试",
        inputs={
            "area": {"bbox": [113.5, 34.7, 113.8, 34.9]},
            "time_range": "2020-01-01",
            "provider": "open-meteo",
        },
        ctx=RuntimeContext(),
    )
    assert attempts["count"] == 1
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"


class _FailingLayerProvider:
    name = "failing-gibs"

    def fetch_map(self, request: LayerFetchRequest) -> bytes:
        del request
        raise archive_mod.EngineUnavailableError("NASA GIBS GetMap 网络失败: ssl eof")


def test_layer_failure_keeps_the_series() -> None:
    series = FakeTimeseriesProvider()
    observation = _call(
        "cloud_cover",
        timeseries=series,
        layers=_FailingLayerProvider(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["series"]["values"]["cloud_cover"]
    assert "layers" not in observation.result
    assert observation.result["layer_errors"][0]["layer"] == "MODIS_Terra_CorrectedReflectance_TrueColor"
    assert "网络失败" in observation.result["layer_errors"][0]["error"]


def test_layer_only_failure_stays_unavailable() -> None:
    observation = _call(
        "cloud_cover",
        inputs={"provider": "gibs"},
        layers=_FailingLayerProvider(),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"

