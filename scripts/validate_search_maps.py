"""Explicit live control tests. No user photo, historic answer or Stage data is read."""
from __future__ import annotations

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# The two positive controls reuse historically covered public streets from this script.
# The remote ocean control has no road. Record an unexpected hit rather than assuming coverage.
STREET_CONTROLS = (
    ('berlin', 'positive', (13.4005, 52.5105)),
    ('phnom_penh', 'positive', (104.927, 11.559)),
    ('south_pacific', 'expected_no_coverage', (-125.0, -48.0)),
)
_STREET_ERRORS = {
    'engine_unavailable', 'no_coverage', 'image_delivery_failed', 'invalid_image',
    'dns_resolution_failed', 'tls_certificate_failed', 'tls_eof', 'tls_error',
    'remote_disconnected', 'timeout', 'network_error', 'cancelled', 'executor_exception',
    'missing_session', 'invalid_session', 'unknown_mcp_tool', 'provider_error',
    'authentication_failed', 'permission_denied', 'rate_limited', 'no_candidate', 'no_result',
}
_STREET_STAGES = {
    'open', 'configuration', 'panorama_lookup', 'capture', 'image_delivery', 'queue',
    'before_response_headers', 'response_body', 'place_resolution', 'coverage_lookup',
}
_STREET_PROVIDERS = {'google', 'mapillary', 'baidu'}
_TRANSPORT_STAGES = {'before_response_headers', 'response_body'}


def _street_diagnostic_fields(value):
    if not isinstance(value, dict):
        return {}
    fields = {}
    for key, choices in (('provider', _STREET_PROVIDERS), ('stage', _STREET_STAGES),
                         ('transport_stage', _TRANSPORT_STAGES), ('error_code', _STREET_ERRORS)):
        token = value.get(key)
        if isinstance(token, str) and token in choices:
            fields[key] = token
    status = value.get('http_status')
    if type(status) is int and 100 <= status <= 599:
        fields['http_status'] = status
    retries = value.get('retry_count')
    if type(retries) is int and retries >= 0:
        fields['retry_count'] = retries
    return fields


async def _street_call(client, operation, requested_provider, **inputs):
    """Return printable transport facts and a private session handle for capture."""
    from PIL import Image
    started = time.monotonic()
    row = {'provider': 'unreported', 'stage': operation, 'status': 'failed', 'decodable_images': 0}
    handle = None
    try:
        reply = await client.call_tool('streetview_query__' + operation,
            {'purpose': '公开街景控制点部署验收', **inputs}, read_timeout_seconds=70)
        payload = json.loads(next(block.text for block in reply.content if block.type == 'text'))
        diag = payload.get('diagnostics') or {}
        safe = _street_diagnostic_fields(diag)
        safe.pop('error_code', None)  # Top-level status comes from the final tool observation.
        row.update(safe)
        actual_provider = diag.get('provider') or ((payload.get('result') or {}).get('applied') or {}).get('provider')
        if actual_provider and 'provider' not in safe:
            row['provider'] = actual_provider if isinstance(actual_provider, str) and actual_provider in _STREET_PROVIDERS else 'other'
        attempts = diag.get('attempts')
        if isinstance(attempts, list):
            cleaned = [fields for attempt in attempts[:8] if (fields := _street_diagnostic_fields(attempt))]
            if cleaned:
                row['attempts'] = cleaned
        if reply.is_error or payload.get('ok') is not True:
            error = payload.get('error_code')
            row['error_code'] = error if isinstance(error, str) and error in _STREET_ERRORS else 'tool_error'
        elif row['provider'] != requested_provider:
            row['error_code'] = 'unexpected_provider'
        elif operation == 'open':
            coverage = (payload.get('result') or {}).get('coverage')
            if coverage is False:
                row['status'] = 'no_coverage'
            elif coverage is True and isinstance(payload.get('session'), str) and payload['session']:
                row['status'], handle = 'covered', payload['session']
            else:
                row['error_code'] = 'invalid_receipt'
        else:
            images = [block for block in reply.content if block.type == 'image']
            row['image_blocks'] = len(images)
            for block in images:
                try:
                    with Image.open(io.BytesIO(base64.b64decode(block.data, validate=True))) as img:
                        img.load()
                        row['decodable_images'] += 1
                except (ValueError, OSError, Image.DecompressionBombError):
                    continue
            if len(images) == 1 and row['decodable_images'] == 1:
                row['status'] = 'delivered'
            else:
                row['error_code'] = 'image_delivery_failed'
    except TimeoutError:
        row['error_code'] = 'timeout'
    except (ValueError, StopIteration, AttributeError, TypeError):
        row['error_code'] = 'invalid_receipt'
    except Exception:
        # A transport exception can contain a provider URL or an authorization value.
        row['error_code'] = 'mcp_call_failed'
    row['elapsed_sec'] = round(time.monotonic() - started, 3)
    return row, handle


async def _street_point(client, provider, point, repetition):
    label, group, coords = point
    opened, handle = await _street_call(client, 'open', provider, provider=provider,
        coordinates=list(coords))
    capture = {'status': 'not_attempted', 'decodable_images': 0,
               'reason': 'negative_control' if group == 'expected_no_coverage' else opened['status']}
    if handle and group == 'positive':
        capture, _ = await _street_call(client, 'capture', provider,
            session=handle, heading=0, pitch=0, fov=90)
    return {'point': label, 'group': group, 'coordinates': list(coords), 'provider': provider,
            'round': repetition, 'open': opened, 'capture': capture}


def _street_summary(rows, providers, repeat):
    summary = {}
    for provider in providers:
        groups = {}
        for group in ('positive', 'expected_no_coverage'):
            cases = [r for r in rows if r['provider'] == provider and r['group'] == group]
            groups[group] = {
                'planned': repeat * sum(point[1] == group for point in STREET_CONTROLS),
                'open_attempted': len(cases),
                'open_covered': sum(r['open']['status'] == 'covered' for r in cases),
                'open_no_coverage': sum(r['open']['status'] == 'no_coverage' for r in cases),
                'open_failed': sum(r['open']['status'] == 'failed' for r in cases),
                'capture_attempted': sum(r['capture']['status'] != 'not_attempted' for r in cases),
                'capture_delivered': sum(r['capture']['status'] == 'delivered' for r in cases),
                'decodable_images': sum(r['capture']['decodable_images'] for r in cases),
            }
        summary[provider] = groups
    return summary


async def _streetview_only(destination, repeat, include_mapillary):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    providers = ['google']
    skipped = {}
    if include_mapillary:
        if any(os.getenv(key, '').strip() for key in ('MAPILLARY_ACCESS_TOKEN', 'MAPILLARY_TOKEN')):
            providers.append('mapillary')
        else:
            skipped['mapillary'] = 'token_not_configured'
    rows = []
    report = {'mode': 'streetview_only', 'repeat': repeat, 'skipped': skipped, 'results': rows}
    with open(os.devnull, 'w') as errlog:
        for repetition in range(1, repeat + 1):
            # A new process and workspace keep preceding rounds' street-view caches out of this measurement.
            workspace = destination / 'runtime' / f'round-{repetition}'
            server = StdioServerParameters(command=sys.executable, args=['-m', 'tool.mcp'], cwd=ROOT,
                env={**os.environ, 'GEOAGENT_MCP_WORKSPACE': str(workspace),
                     'GEOAGENT_MCP_IMAGES': '', 'GEOAGENT_MCP_FILE_ROOTS': '', 'PYTHONUTF8': '1'})
            try:
                async with stdio_client(server, errlog=errlog) as (read, write):
                    async with ClientSession(read, write, read_timeout_seconds=70) as client:
                        await client.initialize()
                        for provider in providers:
                            for point in STREET_CONTROLS:
                                row = await _street_point(client, provider, point, repetition)
                                rows.append(row)
                                print(json.dumps(row), flush=True)
            except Exception:
                report['error_code'] = 'mcp_session_failed'
                report.setdefault('failed_rounds', []).append(repetition)
    report['summary'] = _street_summary(rows, providers, repeat)
    path = destination / 'results.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'results'}), flush=True)
    print(str(path), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--osm-only', action='store_true')
    modes.add_argument('--streetview-only', action='store_true', help='exercise only open/capture through local stdio MCP')
    parser.add_argument('--repeat', type=int, default=1, choices=range(1, 6), help='streetview-only rounds (1–5)')
    parser.add_argument('--include-mapillary', action='store_true', help='also check Mapillary when its token is configured')
    args = parser.parse_args()
    if not args.streetview_only and (args.repeat != 1 or args.include_mapillary):
        parser.error('--repeat and --include-mapillary apply only to --streetview-only')
    from dotenv import load_dotenv
    from PIL import Image
    from tool.mcp.media import call_with_images
    from tool.mcp.session import McpSession
    from tool.runtime.references import redact_credentials
    load_dotenv(ROOT / '.env', override=False)
    if os.environ.get('ALLOW_REAL_TOOL_API', '').lower() not in {'true', '1', 'yes', 'on'}:
        raise SystemExit('Real tool API gate is not enabled')
    stamp = time.strftime('%Y%m%d-%H%M%S')
    if args.streetview_only:
        cache = ROOT / '.cache'
        cache.mkdir(exist_ok=True)
        destination = Path(tempfile.mkdtemp(prefix=f'streetview-smoke-{stamp}-', dir=cache))
        report = asyncio.run(_streetview_only(destination, args.repeat, args.include_mapillary))
        if report.get('error_code') or any(
            (row['group'] == 'positive' and row['capture']['status'] != 'delivered') or
            (row['group'] == 'expected_no_coverage' and row['open']['status'] != 'no_coverage')
            for row in report['results']
        ):
            raise SystemExit(1)
        return
    destination = ROOT / '.cache' / f'search-maps-validation-{stamp}'
    destination.mkdir(parents=True, exist_ok=False)

    def check(name):
        started = time.monotonic()
        session = McpSession(workspace_dir=destination / name)
        records = []
        def call(tool, **args):
            before = time.monotonic()
            payload, images = call_with_images(session, tool, {'purpose': '公开控制点服务验收，不是原图定位证据', **args})
            frames = []
            for block in images:
                with Image.open(io.BytesIO(base64.b64decode(block.data))) as image:
                    frames.append({'size': list(image.size), 'mime_type': block.mime_type,
                                   'extrema': image.getextrema()})
            records.append({'tool': tool, 'elapsed_sec': round(time.monotonic() - before, 2),
                            'payload': payload, 'delivered_images': frames})
            return payload
        try:
            if name == 'serp_account':
                key = os.getenv('SERPAPI_API_KEY') or os.getenv('SERPAPI_KEY')
                url = 'https://serpapi.com/account.json?' + urllib.parse.urlencode({'api_key': key})
                with urllib.request.urlopen(url, timeout=30) as response:
                    data = json.load(response)
                records.append({'remaining': data.get('total_searches_left'), 'http': response.status})
            elif name.startswith('google_search'):
                query = 'Smart Cambodia official logo' if name.endswith('1') else 'Cambodia concrete electricity poles rectangular holes'
                result = call('web_search__keyword_search', query=query, language='en', top_k=3)
                if name.endswith('1') and result.get('ok') and result['result']['results']:
                    result_id = result['result']['results'][0]['result_id']
                    call('distance_bearing_calculator__distance', points=[[0, 0], [0, 1]], unit='km')
                    call('web_page_read__open_result', result_id=result_id)
            elif name == 'maps_global':
                call('geocode__geocode', query='Brandenburg Gate Berlin', country_code='DE', direction='forward')
            elif name.startswith('amap'):
                from tool.geocode._geocode import AmapGeocodeProvider
                key = os.getenv('AMAP_WEB_KEY') or os.getenv('AMAP_API_KEY')
                session.ctx.extras['geocode_provider'] = AmapGeocodeProvider(
                    api_key=key, endpoint='https://restapi.amap.com/v3/geocode', timeout_sec=20)
                call('geocode__geocode', query='北京市' if name.endswith('china') else 'Phnom Penh', direction='forward')
            elif name.startswith('streetview'):
                bbox = [13.4, 52.51, 13.401, 52.511] if name.endswith('berlin') else [104.926, 11.558, 104.928, 11.560]
                opened = call('streetview_query__open', provider='google', area={'bbox': bbox})
                if opened.get('ok') and opened.get('result', {}).get('coverage'):
                    call('streetview_query__capture', session=opened['session'], heading=0, pitch=0, fov=90)
                    call('streetview_query__capture', session=opened['session'], heading=90, pitch=0, fov=90)
            elif name == 'street_map':
                call('map_layer_query__load_layer', area={'bbox': [13.399, 52.509, 13.405, 52.513]}, layers=['roads'])
            elif name == 'osm_roads':
                result = call('osm_query__query', bbox=[13.400, 52.510, 13.401, 52.511],
                              tags={'highway': '*'}, element_types=['way'], return_geometry=True, limit=20)
                for row in result.get('result', {}).get('elements', []):
                    geometry = row.get('geometry') or {}
                    if geometry.get('type') == 'LineString' and len(geometry.get('coordinates', [])) >= 2:
                        points = geometry['coordinates']
                        call('distance_bearing_calculator__bearing',
                             origin={'lon': points[0][0], 'lat': points[0][1]},
                             target={'lon': points[-1][0], 'lat': points[-1][1]})
                        break
            elif name == 'page_official':
                call('web_page_read__open_result', url='https://www.smart.com.kh/reports/sr2021/about-us.html')
            elif name == 'page_restricted':
                call('web_page_read__open_result', url='https://logos.fandom.com/wiki/Smart_Communications')
            outcome = {'test': name, 'elapsed_sec': round(time.monotonic() - started, 2), 'records': records}
        except Exception as exc:
            # Do not print exception URLs: these may contain provider keys.
            outcome = {'test': name, 'elapsed_sec': round(time.monotonic() - started, 2),
                       'exception': type(exc).__name__, 'records': records}
        return redact_credentials(outcome)

    jobs = ['serp_account', 'google_search_1', 'google_search_2', 'maps_global', 'amap_china',
            'amap_overseas', 'streetview_berlin', 'streetview_phnom_penh', 'street_map',
            'page_official', 'page_restricted']
    if args.osm_only:
        jobs = ['osm_roads']
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(check, name) for name in jobs]):
            result = future.result()
            results.append(result)
            (destination / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps({'test': result['test'], 'elapsed_sec': result['elapsed_sec'],
                'exception': result.get('exception'), 'calls': [
                    {'tool': row.get('tool'), 'ok': row.get('payload', {}).get('ok'),
                     'error': row.get('payload', {}).get('error'), 'images': len(row.get('delivered_images', [])),
                     'remaining': row.get('remaining')} for row in result['records']]}, ensure_ascii=True), flush=True)
    print(str(destination / 'results.json'), flush=True)


if __name__ == '__main__':
    main()
