"""Small, explicitly invoked live checks; never prints credentials or uploads images."""
from __future__ import annotations

import concurrent.futures
import json
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from dotenv import dotenv_values
    import os
    env = {**dotenv_values(ROOT / '.env'), **os.environ}
    if '--runtime' in sys.argv:
        from dotenv import load_dotenv
        load_dotenv(ROOT / '.env', override=False)
        from tool import execute
        checks = [
            ('page_smart', 'web_page_read', 'open_result', {'url': 'https://www.smart.com.kh/reports/sr2021/about-us.html'}),
            ('page_wikipedia', 'web_page_read', 'open_result', {'url': 'https://en.wikipedia.org/wiki/Smart_Communications'}),
            ('page_logos', 'web_page_read', 'open_result', {'url': 'https://logos.fandom.com/wiki/Smart_Communications'}),
            ('global_geocode', 'geocode', 'geocode', {'query': 'Cambodia', 'direction': 'forward'}),
            ('google_search', 'web_search', 'keyword_search', {'query': 'Smart Cambodia logo history', 'language': 'en'}),
        ]
        results = []
        for name, tool, operation, inputs in checks:
            start = time.monotonic()
            observation = execute(tool, operation, purpose='公开服务修复验收', inputs=inputs)
            result = {'test': name, 'ok': observation.ok, 'error': observation.error, 'error_code': observation.error_code,
                      'elapsed_sec': round(time.monotonic() - start, 2), 'result': observation.result}
            results.append(result)
            print(json.dumps({k: (str(v)[:1200] if k == 'result' else v) for k,v in result.items()}, ensure_ascii=True), flush=True)
        dest = ROOT / '.cache' / 'tool-runtime-diagnostics-20261114.json'
        dest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        return
    serp = env.get('SERPAPI_API_KEY') or env.get('SERPAPI_KEY')
    amap = env.get('AMAP_WEB_KEY') or env.get('AMAP_API_KEY')
    jobs = []
    if amap:
        for name, query in [('amap_china', '北京市'), ('amap_cambodia', '柬埔寨'), ('amap_phnom_penh', 'Phnom Penh')]:
            jobs.append((name, 'https://restapi.amap.com/v3/geocode/geo', {'key': amap, 'address': query, 'output': 'json'}))
    if serp:
        jobs.extend([
            ('serp_account', 'https://serpapi.com/account.json', {'api_key': serp}),
            ('serp_google', 'https://serpapi.com/search.json', {'api_key': serp, 'engine': 'google', 'q': 'Smart Cambodia official logo', 'num': 3}),
            ('serp_maps', 'https://serpapi.com/search.json', {'api_key': serp, 'engine': 'google_maps', 'q': 'Cambodia', 'type': 'search', 'hl': 'en'}),
        ])
    for host in ['www.smart.com.kh', 'logos.fandom.com']:
        jobs.append(('doh_' + host, 'https://cloudflare-dns.com/dns-query', {'name': host, 'type': 'A'}))
    def check(job):
        name, endpoint, params = job
        start = time.monotonic()
        out = {'test': name}
        try:
            req = urllib.request.Request(endpoint + '?' + urllib.parse.urlencode(params), headers={'Accept': 'application/dns-json' if name.startswith('doh_') else 'application/json', 'User-Agent': 'GeoAgent-diagnostics/1.0'})
            with urllib.request.urlopen(req, timeout=45) as response:
                data = json.load(response)
                out['http'] = response.status
            if name.startswith('amap'):
                out.update({k: data.get(k) for k in ['status', 'info', 'infocode', 'count']})
            elif name.startswith('doh_'):
                out['answers'] = data.get('Answer', [])
                out['system_dns'] = sorted({x[4][0] for x in socket.getaddrinfo(params['name'], 443, type=socket.SOCK_STREAM)})
            elif name == 'serp_account':
                out['remaining'] = data.get('total_searches_left')
            else:
                out.update({'status': data.get('search_metadata', {}).get('status'), 'error': data.get('error'), 'organic_count': len(data.get('organic_results', [])), 'local_count': len(data.get('local_results', []))})
                place = data.get('place_results') or {}
                out['place'] = {k: place.get(k) for k in ['title', 'address', 'gps_coordinates', 'type']}
        except urllib.error.HTTPError as exc:
            out['http'] = exc.code
        except Exception as exc:
            out['exception'] = type(exc).__name__
        out['elapsed_sec'] = round(time.monotonic() - start, 2)
        return out
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for result in pool.map(check, jobs):
            results.append(result)
            print(json.dumps(result, ensure_ascii=True), flush=True)
    destination = ROOT / '.cache' / 'tool-service-diagnostics-20261114.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
