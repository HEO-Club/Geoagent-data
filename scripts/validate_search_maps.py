"""Explicit live control tests. No user photo, historic answer or Stage data is read."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from dotenv import load_dotenv
    from PIL import Image
    from tool.mcp.media import call_with_images
    from tool.mcp.session import McpSession
    from tool.runtime.references import redact_credentials
    load_dotenv(ROOT / '.env', override=False)
    if os.environ.get('ALLOW_REAL_TOOL_API', '').lower() not in {'true', '1', 'yes', 'on'}:
        raise SystemExit('Real tool API gate is not enabled')
    stamp = time.strftime('%Y%m%d-%H%M%S')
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
                call('geocode__geocode', query='Brandenburg Gate Berlin', direction='forward')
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
    if '--osm-only' in sys.argv:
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
