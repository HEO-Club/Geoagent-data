"""Exercise the registry, archive and DEM network adapters without sending requests."""
import ssl
import urllib.request
from http.client import IncompleteRead
from io import BytesIO
from unittest.mock import Mock

import pytest

from tool.administrative_registry import _registry as geo_names
from tool.flight_data_query import _query as flights
from tool.infrastructure_registry import _registry as planning
from tool.terrain_analysis import _terrain as terrain
from tool.weather_archive_query import _archive as weather


@pytest.mark.parametrize("adapter", [geo_names, planning])
def test_registry_reconnects_for_an_incomplete_json_body(monkeypatch, adapter):
    short = BytesIO()
    short.read = Mock(side_effect=IncompleteRead(b"{", 50))
    open_request = Mock(side_effect=[short, BytesIO(b'{"records": [1]}')])
    monkeypatch.setattr(urllib.request, "urlopen", open_request)
    result = adapter._http_json("https://registry.example/data", headers={}, timeout_sec=5, error_prefix="registry")
    assert result == {"records": [1]} and open_request.call_count == 2


@pytest.mark.parametrize("adapter", [weather, flights])
def test_archive_and_flight_cert_errors_are_final(monkeypatch, adapter):
    open_request = Mock(side_effect=ssl.SSLCertVerificationError())
    monkeypatch.setattr(urllib.request, "urlopen", open_request)
    with pytest.raises(adapter.EngineUnavailableError) as raised:
        adapter._http_bytes("https://archive.example/data", headers={}, timeout_sec=5, error_prefix="archive")
    assert raised.value.error_code == "tls_certificate_failed" and open_request.call_count == 1


def test_opentopography_reconnects_then_decodes_one_raster(monkeypatch):
    tiff = b"II*\0synthetic raster"
    open_request = Mock(side_effect=[ConnectionResetError(), BytesIO(tiff)])
    monkeypatch.setattr(urllib.request, "urlopen", open_request)
    decode = Mock()
    monkeypatch.setattr(terrain, "_load_geotiff_bytes", decode)
    provider = terrain.OpenTopographyProvider(api_key="test", timeout_sec=5)
    result = provider.fetch(terrain.BBox(west=0, south=0, east=.001, north=.001), demtype="SRTMGL1")
    assert open_request.call_count == 2 and result is decode.return_value
    decode.assert_called_once_with(tiff, dataset="SRTMGL1", kind="dem")


def test_opensky_does_not_repeat_token_issue_after_losing_the_response(monkeypatch):
    short = BytesIO()
    short.read = Mock(side_effect=IncompleteRead(b"{", 50))
    open_request = Mock(return_value=short)
    monkeypatch.setattr(urllib.request, "urlopen", open_request)
    with pytest.raises(flights.EngineUnavailableError) as raised:
        flights._http_post_form("https://auth.example/token", {"grant_type": "client_credentials"},
                                headers={}, timeout_sec=5, error_prefix="OpenSky OAuth")
    assert raised.value.error_code == "remote_disconnected" and open_request.call_count == 1
