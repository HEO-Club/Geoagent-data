"""Offline wire and budget checks for the optional street-view coverage lookup."""

import json
import re
from types import SimpleNamespace

import pytest

from tool._call_control import CallControl, current_call
from tool.streetview_query import _google_coverage as coverage
from tool.streetview_query._streetview import EngineUnavailableError


def _wire(*rows):
    return b")]}'\n" + json.dumps([None, [None, rows]]).encode()


def _row(pano_id, lat, lon):
    return [[[None, pano_id], None, [[None, None, lat, lon]]]]


def _client():
    return coverage.GoogleCoverage(user_agent="offline-test", timeout_sec=30)


def test_adjacent_tiles_wrap_and_sort_distinct_in_radius_points(monkeypatch):
    seen = []
    east, west = "E" * 22, "W" * 22
    payload = _wire(_row(east, 0, 179.99995), _row(west, 0, -179.99999),
                    _row("F" * 22, 0, 179.99), _row("CIHM" + "u" * 18, 0, 180))

    def fetch(url, *, headers, timeout_sec, error_prefix):
        assert headers == {"User-Agent": "offline-test"} and 0 < timeout_sec <= 4
        match = re.search(r"!6m3!1i(\d+)!2i(\d+)!3i17", url)
        seen.append(tuple(map(int, match.groups())))
        return payload

    monkeypatch.setattr(coverage, "_http_bytes", fetch)
    client = _client()
    result = client.search(0, 180, 10)
    assert seen[0] == (0, 65536)
    assert set(seen) == {(x, y) for x in [0, 131071] for y in [65535, 65536]}
    assert result.failures == []
    assert result.records == [
        {"id": west, "lat": 0, "lon": -179.99999, "is_pano": True},
        {"id": east, "lat": 0, "lon": 179.99995, "is_pano": True},
    ]
    assert client.search(0, -180, 10) == result and len(seen) == 4


@pytest.mark.parametrize("raw", [b"null", b"<!DOCTYPE html>", b"[null,null]", _wire([]),
                                  _wire(_row("bad", 0, 0)), _wire(_row("X" * 22, 91, 0)),
                                  _wire(_row("X" * 22, False, 0))])
def test_malformed_tile_is_distinct_from_empty(raw):
    with pytest.raises(EngineUnavailableError) as error:
        coverage._parse_tile(raw)
    assert error.value.error_code == "provider_error"
    assert coverage._parse_tile(b")]}'\n[null,null,[]]") == []


def test_partial_failure_is_not_cached_as_empty(monkeypatch):
    urls = []

    def fetch(url, **options):
        urls.append(url)
        if len(urls) == 1:
            raise EngineUnavailableError("temporary disconnect", "tls_eof")
        return _wire(_row("X" * 22, 0, 0))

    monkeypatch.setattr(coverage, "_http_bytes", fetch)
    client = _client()
    first = client.search(0, 0, 5)
    assert len(first.records) == 1 and [exc.error_code for exc in first.failures] == ["tls_eof"]
    second = client.search(0, 0, 5)
    assert second.records == first.records and second.failures == []
    assert len(urls) == 5 and urls[-1] == urls[0]


def test_unsearched_tiles_never_count_as_confirmed_empty(monkeypatch):
    urls = []

    def fetch(url, **options):
        urls.append(url)
        return _wire()

    monkeypatch.setattr(coverage, "_http_bytes", fetch)
    result = _client().search(80, 0, 150)
    assert len(urls) == 4 and not result.records
    assert [exc.error_code for exc in result.failures] == ["engine_unavailable"]
    assert _client().search(90, 0, 150).failures and len(urls) == 4


def test_deadline_shared_by_tiles(monkeypatch):
    now, timeouts = 100.0, []

    def fetch(url, *, timeout_sec, **options):
        nonlocal now
        timeouts.append(timeout_sec)
        now += 3.0
        return _wire()

    monkeypatch.setattr(coverage, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(coverage, "_http_bytes", fetch)
    result = _client().search(0, 0, 20)
    assert timeouts == [4.0, 4.0, 2.0]
    assert [exc.error_code for exc in result.failures] == ["timeout"]


def test_cancelled_call_makes_no_request():
    control = CallControl()
    control.cancelled.set()
    token = current_call.set(control)
    try:
        result = _client().search(0, 0, 20)
        assert result.records == [] and [exc.error_code for exc in result.failures] == ["cancelled"]
    finally:
        current_call.reset(token)
