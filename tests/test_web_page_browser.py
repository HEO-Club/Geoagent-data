"""Exercise the optional Python Playwright reader against responses served entirely in memory."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tool import _http_safety
from tool.contract import RuntimeContext
from tool.web_page_read import _read


@pytest.mark.parametrize("mode", ["delayed", "empty", "captcha"])
def test_real_chromium_reads_dynamic_fixture(monkeypatch, mode):
    api = pytest.importorskip("playwright.sync_api")
    if not os.environ.get("WEB_PAGE_READ_BROWSER_CHANNEL", "").strip():
        with api.sync_playwright() as playwright:
            if not Path(playwright.chromium.executable_path).is_file():
                pytest.skip("No Chromium installed for this optional integration test")

    url = "https://renderer-fixture.invalid/field-notes"
    article = ("A red brick railway station stands beside a stone bridge. "
               "The public entrance faces the old town square on the north bank.")
    text = {"delayed": article, "captcha": "Verify you are human", "empty": "Loading..."}[mode]
    html = f"""<!doctype html><title>Field notes</title><main id="app">Loading...</main>
        <noscript>Please enable JavaScript</noscript>
        <script>setTimeout(() => document.getElementById("app").textContent = "{text}", 650)</script>"""

    def resolve(host, port):
        assert (host, port) == ("renderer-fixture.invalid", 443)
        return {"93.184.216.34"}

    monkeypatch.setattr(_http_safety, "_resolved_addresses", resolve)
    original_guard = _read._guard_playwright_route

    def fixture_response(route, request):
        if request.url != url:
            route.abort()
            return
        # The normal guard still decides whether to permit the request. The approved
        # fixture response is fulfilled locally in Chromium without opening a socket.
        approved = lambda: route.fulfill(status=200, content_type="text/html", body=html)
        original_guard(SimpleNamespace(continue_=approved, abort=route.abort), request)

    monkeypatch.setattr(_read, "_guard_playwright_route", fixture_response)
    monkeypatch.setattr(_read, "_RENDER_WAIT_SEC", 0.3 if mode == "empty" else 4)
    monkeypatch.setenv("WEB_PAGE_READ_JS_ENGINE", "playwright")
    observed_text = []
    extract = _read._extract_from_html

    def record_html(rendered):
        result = extract(rendered)
        observed_text.append(result[1])
        return result

    monkeypatch.setattr(_read, "_extract_from_html", record_html)
    static = _read.PageReadResult(url=url, renderer="http", fetched_at="fixture", text="Loading...", needs_js=True)
    ctx = RuntimeContext(extras={"web_page_reader": SimpleNamespace(read=lambda request: static)})
    obs = _read.execute_open_result(purpose="离线动态页", inputs={"url": url}, ctx=ctx)
    assert obs.ok and obs.result["applied"]["reader"] == "playwright", obs
    assert obs.diagnostics["http_status"] == 200 and obs.diagnostics["stage"] == "render"
    if mode == "delayed":
        assert article not in observed_text[0] and article in observed_text[-1]
        assert obs.result["restriction"] is None and article in obs.result["excerpts"][0]["text"]
    elif mode == "captcha":
        assert obs.result["restriction"] == "captcha"
    else:
        assert obs.result["restriction"] == "js_required"
        assert obs.diagnostics["provider_code"] == "rendered_content_missing"
