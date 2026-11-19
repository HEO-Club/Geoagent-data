"""Offline regression tests. No credentials, external DNS, or paid API calls."""
import json
import socket
import urllib.error
from unittest.mock import Mock

import pytest

from tool import _http_safety as safety
from tool.geocode import _geocode as geo
from tool.web_search import _search as search


class Response:
    def __init__(self, data):
        self.data = json.dumps(data).encode()
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def read(self, *args):
        return self.data


def test_serp_empty_is_not_engine_failure(monkeypatch):
    monkeypatch.setattr(search.urllib.request, 'urlopen', lambda *a, **kw: Response({
        'search_metadata': {'status': 'Success'}, 'error': "Google hasn't returned any results for this query."}))
    raw = search._http_json('https://serpapi.com/search.json', headers={}, timeout_sec=1, error_prefix='test')
    assert search._serp_organic_to_web(raw, include_social=False) == {'web': {'results': []}}


def test_serp_transport_retries_once(monkeypatch):
    call = Mock(side_effect=[TimeoutError(), Response({'organic_results': []})])
    monkeypatch.setattr(search.urllib.request, 'urlopen', call)
    search._http_json('https://serpapi.com/search.json', headers={}, timeout_sec=1, error_prefix='test')
    assert call.call_count == 2


@pytest.mark.parametrize('code', [401, 403, 429, 500])
def test_serp_http_failure_no_blind_retry(monkeypatch, code):
    call = Mock(side_effect=urllib.error.HTTPError('https://serpapi.com/', code, 'failure', {}, None))
    monkeypatch.setattr(search.urllib.request, 'urlopen', call)
    with pytest.raises(search.EngineUnavailableError, match=str(code)):
        search._http_json('https://serpapi.com/search.json', headers={}, timeout_sec=1, error_prefix='test')
    assert call.call_count == 1


def test_serp_real_error_is_not_empty(monkeypatch):
    monkeypatch.setattr(search.urllib.request, 'urlopen', lambda *a, **kw: Response({
        'search_metadata': {'status': 'Error'}, 'error': "Google hasn't returned any results for this query."}))
    with pytest.raises(search.EngineUnavailableError):
        search._http_json('https://serpapi.com/search.json', headers={}, timeout_sec=1, error_prefix='test')


def test_fake_ip_resolves_independently_but_generic_guard_stays_strict(monkeypatch):
    monkeypatch.setenv('WEB_PAGE_PUBLIC_DNS_FALLBACK', 'true')
    monkeypatch.setattr(safety, '_resolved_addresses', lambda *a: {'198.18.1.8'})
    lookup = Mock(return_value={'104.16.186.81'})
    monkeypatch.setattr(safety, '_doh_addresses', lookup)
    assert safety.require_public_page_url('https://www.smart.com.kh/')
    with pytest.raises(safety.UnsafeHttpUrlError):
        safety.require_public_http_url('https://www.smart.com.kh/')
    assert lookup.call_count == 1


@pytest.mark.parametrize('url,addresses', [
    ('https://example.com/', {'127.0.0.1'}),
    ('https://example.com/', {'93.184.216.34', '198.18.1.8'}),
    ('https://example.com/', {'93.184.216.34', '10.0.0.1'}),
    ('https://198.18.1.8/', {'198.18.1.8'}),
    ('http://169.254.169.254/', {'169.254.169.254'}),
])
def test_no_doh_bypass_for_private_or_mixed_or_literals(monkeypatch, url, addresses):
    monkeypatch.setenv('WEB_PAGE_PUBLIC_DNS_FALLBACK', 'true')
    monkeypatch.setattr(safety, '_resolved_addresses', lambda *a: addresses)
    lookup = Mock()
    monkeypatch.setattr(safety, '_doh_addresses', lookup)
    with pytest.raises(safety.UnsafeHttpUrlError):
        safety.require_public_page_url(url)
    lookup.assert_not_called()


def test_doh_result_rejected_if_private(monkeypatch):
    safety._DOH_CACHE.clear()
    monkeypatch.setattr(safety.urllib.request, 'build_opener', lambda *a: Mock(open=lambda *a, **kw: Response({
        'Status': 0, 'Answer': [{'type': 1, 'data': '127.0.0.1'}]})))
    with pytest.raises(safety.UnsafeHttpUrlError):
        safety._doh_addresses('example.com')


def test_socket_uses_pinned_public_ip(monkeypatch):
    monkeypatch.setattr(safety, '_page_addresses', lambda *a: {'104.16.186.81'})
    connect = Mock(return_value='socket')
    monkeypatch.setattr(safety.socket, 'create_connection', connect)
    assert safety._pinned_connect(('www.smart.com.kh', 443), 1) == 'socket'
    assert connect.call_args.args[0] == ('104.16.186.81', 443)
    connection = safety.PinnedHTTPSConnection('www.smart.com.kh')
    assert connection.host == 'www.smart.com.kh'
    assert connection._context.check_hostname is True


def test_maps_normalization_and_reference_only(monkeypatch):
    monkeypatch.setattr(search, '_http_json', lambda *a, **kw: {
        'place_results': {'title': 'Cambodia', 'gps_coordinates': {'latitude': 12.565679, 'longitude': 104.990963}}})
    provider = geo.SerpApiMapsGeocodeProvider(api_key='not-a-real-key', timeout_sec=1)
    raw = provider.lookup(geo.GeocodeRequest(direction='forward', query='Cambodia', top_k=3))
    hits = geo._normalize_results(raw, provider_name=provider.name, crs=provider.crs, reverse_point=None)
    assert hits[0]['location']['crs'] == 'wgs84'
    assert hits[0]['match_level'] == 'place_reference'
    assert hits[0]['url'].startswith('https://www.google.com/maps/')
    assert 'not-a-real-key' not in str(hits)
    assert any('不是照片拍摄点' in s for s in geo._assumptions(provider.name, provider.crs))


def test_maps_reverse_is_explicitly_unsupported():
    provider = geo.SerpApiMapsGeocodeProvider(api_key='fake', timeout_sec=1)
    with pytest.raises(geo.EngineUnavailableError, match='仅支持地名查询'):
        provider.lookup(geo.GeocodeRequest(direction='reverse', query='104,12', top_k=1, location=geo.GeoPoint(12, 104)))


def test_overpass_total_budget_includes_failover_and_backoff(monkeypatch):
    from tool.osm_query import _query as osm
    now = [0.0]
    monkeypatch.setattr(osm.time, 'monotonic', lambda: now[0])
    timeouts = []
    def fail(*args, timeout_sec, **kwargs):
        timeouts.append(timeout_sec)
        now[0] += min(20, timeout_sec)
        raise osm.EngineUnavailableError('busy', 'timeout')
    monkeypatch.setattr(osm, '_http_post_json', fail)
    provider = osm.OverpassProvider(endpoints=('https://a.test/', 'https://b.test/', 'https://c.test/'),
                                    user_agent='test', timeout_sec=25,
                                    sleep=lambda delay: now.__setitem__(0, now[0]+delay))
    with pytest.raises(osm.EngineUnavailableError, match='预算'):
        provider.query(osm.OsmQueryRequest(ql='test', timeout_sec=25, operation='query'))
    assert now[0] <= 60
    assert len(timeouts) == 3
