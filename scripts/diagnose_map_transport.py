"""Read-only A/B network probes against a public control panorama (no API key)."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from dotenv import load_dotenv
    from tool._http_safety import PublicPageHTTPSHandler, PublicHttpRedirectHandler, require_public_page_url
    load_dotenv(ROOT / '.env', override=False)
    host = 'streetviewpixels-pa.googleapis.com'
    print(json.dumps({'host': host, 'dns': sorted({r[4][0] for r in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)}),
        'proxy_types': sorted(urllib.request.getproxies().keys())}), flush=True)
    # Public Berlin control ID, obtained from the live provider; not a photo answer.
    url = f'https://{host}/v1/thumbnail?' + urllib.parse.urlencode({
        'panoid': '-azv3wGexABRIPrvuCgqkQ', 'cb_client': 'maps_sv.tactile',
        'w': 640, 'h': 480, 'yaw': 90, 'pitch': 0, 'thumbfov': 90})
    def check(job):
        transport, repeat = job
        started = time.monotonic()
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            if transport == 'system':
                opener = urllib.request.build_opener()
            else:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), PublicPageHTTPSHandler(),
                    PublicHttpRedirectHandler(validator=require_public_page_url))
            with opener.open(request, timeout=10) as response:
                data = response.read()
                status = response.status
            outcome = {'transport': transport, 'repeat': repeat, 'http': status, 'bytes': len(data)}
        except Exception as exc:
            outcome = {'transport': transport, 'repeat': repeat, 'exception': type(getattr(exc, 'reason', exc)).__name__}
        outcome['elapsed_sec'] = round(time.monotonic() - started, 2)
        return outcome
    with ThreadPoolExecutor(max_workers=2) as pool:
        for outcome in pool.map(check, [(mode, i) for i in range(1, 4) for mode in ('system', 'pinned_public')]):
            print(json.dumps(outcome), flush=True)


if __name__ == '__main__':
    main()
