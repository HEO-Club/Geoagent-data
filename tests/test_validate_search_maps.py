"""Offline deployment-smoke checks; never exercise live map/search services."""

import asyncio
import json
import textwrap
from types import SimpleNamespace

import pytest

from scripts import validate_search_maps as smoke


def test_streetview_smoke_via_real_stdio_with_offline_provider(tmp_path, monkeypatch):
    import mcp

    params = mcp.StdioServerParameters
    workspaces = []

    def offline_server(**options):
        assert options['command'] == smoke.sys.executable
        assert options['args'] == ['-m', 'tool.mcp']
        assert options['env']['ALLOW_REAL_TOOL_API'] == 'false'
        assert not options['env']['GEOAGENT_MCP_IMAGES']
        workspaces.append(options['env']['GEOAGENT_MCP_WORKSPACE'])
        fixture = textwrap.dedent('''\
            import asyncio, runpy
            from tool.mcp.server import run_stdio
            from tool.mcp.session import McpSession
            fake = runpy.run_path('tests/test_streetview_query.py')['FakeStreetviewProvider']()
            fake.name = 'google'
            session = McpSession.from_env()
            session.ctx.extras['streetview_query_provider'] = fake
            asyncio.run(run_stdio(session))
        ''')
        return params(**{**options, 'args': ['-c', fixture]})

    monkeypatch.setattr(mcp, 'StdioServerParameters', offline_server)
    monkeypatch.setenv('MAPILLARY_ACCESS_TOKEN', '')
    monkeypatch.setenv('MAPILLARY_TOKEN', '')
    monkeypatch.setattr(smoke, 'STREET_CONTROLS', (
        ('offline_street', 'positive', (113.67, 34.89)),
        ('offline_empty', 'expected_no_coverage', (-125, -48)),
    ))
    report = asyncio.run(smoke._streetview_only(tmp_path, 2, True))
    assert workspaces == [str(tmp_path / 'runtime' / f'round-{n}') for n in (1, 2)]
    assert report['skipped'] == {'mapillary': 'token_not_configured'}
    assert len(report['results']) == 4
    positive = report['summary']['google']['positive']
    assert positive['planned'] == positive['open_covered'] == positive['capture_delivered'] == 2
    assert positive['decodable_images'] == 2
    negative = report['summary']['google']['expected_no_coverage']
    assert negative['open_attempted'] == negative['open_no_coverage'] == 2
    assert negative['capture_attempted'] == 0
    assert json.loads((tmp_path / 'results.json').read_text(encoding='utf8')) == report


@pytest.mark.parametrize(('operation', 'outcome'), [('open', 'permission_denied'), ('capture', 'image_delivery_failed')])
def test_smoke_reports_safe_error_codes_and_requires_decodable_pixels(operation, outcome):
    secret = 'SECRET_TEST_ONLY'
    payload = {'ok': operation != 'open', 'result': {}, 'error': secret,
               'error_code': 'permission_denied', 'diagnostics': {
                   'provider': 'google', 'stage': 'before_response_headers', 'http_status': 403, 'secret': secret}}
    blocks = [SimpleNamespace(type='text', text=json.dumps(payload))]
    if operation == 'capture':
        blocks.append(SimpleNamespace(type='image', data='bad base64 !'))

    async def call_tool(name, inputs, **options):
        assert name == 'streetview_query__' + operation
        return SimpleNamespace(content=blocks, is_error=False)

    client = SimpleNamespace(call_tool=call_tool)
    row, handle = asyncio.run(smoke._street_call(client, operation, 'google'))
    assert row['error_code'] == outcome and row['decodable_images'] == 0
    assert row['http_status'] == 403 and row['stage'] == 'before_response_headers'
    assert handle is None and secret not in json.dumps(row)


def test_streetview_gate_stays_closed(monkeypatch):
    monkeypatch.setattr(smoke.sys, 'argv', ['validate_search_maps.py', '--streetview-only'])
    monkeypatch.setenv('ALLOW_REAL_TOOL_API', 'false')
    monkeypatch.setattr('dotenv.load_dotenv', lambda *args, **kwargs: False)
    with pytest.raises(SystemExit, match='gate is not enabled'):
        smoke.main()


def test_smoke_exposes_bounded_sanitized_fallback_attempts():
    first = {'stage': 'panorama_lookup', 'error_code': 'tls_eof', 'transport_stage': 'response_body',
             'http_status': 502, 'retry_count': 1}
    empty_tile = {'stage': 'coverage_lookup', 'error_code': 'no_candidate'}
    secret = 'NEVER_PRINT_ME'
    attempts = [{**first, 'url': secret}, {**empty_tile, 'provider': secret, 'transport_stage': secret},
                {'error_code': secret, 'http_status': True}, *([empty_tile] * 7)]
    payload = {'ok': True, 'session': 'sv_1', 'result': {'coverage': True}, 'diagnostics': {
        'provider': 'google', 'stage': 'coverage_lookup', 'transport_stage': 'before_response_headers',
        'attempts': attempts}}

    async def call_tool(*args, **kwargs):
        return SimpleNamespace(content=[SimpleNamespace(type='text', text=json.dumps(payload))], is_error=False)

    row, handle = asyncio.run(smoke._street_call(SimpleNamespace(call_tool=call_tool), 'open', 'google'))
    assert handle == 'sv_1' and row['status'] == 'covered'
    assert row['stage'] == 'coverage_lookup' and row['transport_stage'] == 'before_response_headers'
    assert row['attempts'] == [first, *([empty_tile] * 6)]
    assert secret not in json.dumps(row)
