import io
import json
import os
import subprocess
import sys
import textwrap
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tool import execute
from tool._call_control import CallControl, current_call
from tool._serpapi_budget import BudgetError, run_search
from tool.contract import RuntimeContext


@pytest.fixture
def backend(tmp_path, monkeypatch):
    for key, value in {
        "ALLOW_REAL_TOOL_API": "true", "WEB_SEARCH_PROVIDER": "serpapi", "GEOCODE_PROVIDER": "amap",
        "SERPAPI_API_KEY": "shared-fake-key", "SERPAPI_BUDGET_DB": str(tmp_path / "budget.db"),
        "SERPAPI_MAX_REQUESTS": "", "SERPAPI_MAX_WEB_REQUESTS": "", "GEOCODE_NOMINATIM_ENDPOINT": "",
    }.items():
        monkeypatch.setenv(key, value)
    calls = []

    def fetch(req, timeout):
        params = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
        calls.append(params)
        return io.BytesIO(json.dumps({"organic_results": [], "local_results": []}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    return calls


def web(ctx, q):
    return execute("web_search", "keyword_search", purpose="search", inputs={"query": q}, ctx=ctx)


def maps(ctx):
    return execute(
        "geocode", "geocode", purpose="maps",
        inputs={"query": "museum", "country_code": "KH", "provider": "serpapi_maps"}, ctx=ctx,
    )


def test_shared_limits_cache_hits_web_allocation_and_untouched_query_semantics(backend, monkeypatch):
    monkeypatch.setenv("SERPAPI_MAX_WEB_REQUESTS", "1")
    monkeypatch.setenv("SERPAPI_MAX_REQUESTS", "2")
    ctx = RuntimeContext()
    first = web(ctx, '"city museum"')
    repeated = web(ctx, '"city museum"')
    assert first.ok and repeated.result["applied"]["serpapi_budget"]["cache_hit"]
    assert web(ctx, 'city museum').error_code == "budget_exhausted"
    geo = maps(ctx)
    assert geo.ok and geo.result["applied"]["provider"] == "serpapi_maps"
    assert geo.result["applied"]["serpapi_budget"]["attempt"] == 2
    assert [req["engine"] for req in backend] == [["google"], ["google_maps"]]
    assert backend[1]["gl"] == ["kh"]
    assert maps(RuntimeContext()).error_code == "budget_exhausted"


@pytest.mark.parametrize(("msg", "expected", "allowed_calls"), [
    ("Your account has run out of searches.", "quota_exhausted", 1),
    ("Too many requests per hour.", "rate_limited", 2),
])
def test_429_only_closes_shared_account_for_confirmed_balance_exhaustion(backend, monkeypatch, msg, expected, allowed_calls):
    calls = []
    def fail(req, timeout):
        calls.append(req)
        raise urllib.error.HTTPError(req.full_url, 429, "quota", {}, io.BytesIO(json.dumps({"error": msg}).encode()))
    monkeypatch.setattr("urllib.request.urlopen", fail)
    assert web(RuntimeContext(), "temple").error_code == expected
    assert maps(RuntimeContext()).error_code == expected
    assert len(calls) == allowed_calls


def test_shared_ledger_reserves_final_slot_atomically(backend, monkeypatch):
    monkeypatch.setenv("SERPAPI_MAX_REQUESTS", "1")
    def attempt(n):
        try:
            run_search(RuntimeContext(), service="web", api_key="key", request_key=n, fetch=lambda: {})
        except BudgetError as exc:
            return exc.error_code
        return "ok"
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sorted(pool.map(attempt, range(4))) == ["budget_exhausted"] * 3 + ["ok"]


def test_demo_geocode_and_mcp_search_share_exhaustion_between_processes(backend, tmp_path):
    environment = {
        **os.environ,
        "PYTHON_DOTENV_DISABLED": "1",
        "PYTHONIOENCODING": "utf-8",
        "GEOCODE_PROVIDER": "serpapi_maps",
        "SERPAPI_BUDGET_DB": "",
        "GEOAGENT_DEFAULT_SERPAPI_BUDGET_DB": str(tmp_path / "demo.sqlite"),
        "GEOAGENT_MCP_WORKSPACE": str(tmp_path / "session"),
    }
    geocode = """
        import io
        from unittest.mock import patch
        from urllib.error import HTTPError
        from web_demo.mcp_bridge import geocode_result

        error = HTTPError("https://test.invalid/", 429, "quota", {},
                          io.BytesIO(b'{"error": "Your account has run out of searches."}'))
        with patch("urllib.request.urlopen", side_effect=error) as remote:
            geocode_result()
            remote.assert_called_once()
    """
    web_search = """
        import json
        from unittest.mock import patch
        from tool.mcp.session import McpSession

        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected remote request")) as remote:
            result = McpSession.from_env().call("web_search__keyword_search", {"purpose": "test", "query": "museum"})
            remote.assert_not_called()
            print(json.dumps(result))
    """
    for script in (geocode, web_search):
        process = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script)],
            cwd=Path(__file__).resolve().parents[1], env=environment,
            input='{"query":"museum"}', capture_output=True,
            encoding="utf-8", check=True, timeout=30,
        )
        assert json.loads(process.stdout)["error_code"] == "quota_exhausted"


def test_explicit_serpapi_reverse_is_unsupported(backend):
    obs = execute(
        "geocode", "geocode", purpose="reverse",
        inputs={"query": "104.9,11.5", "direction": "reverse", "provider": "serpapi_maps"},
    )
    assert obs.error_code == "unsupported_direction" and not backend


def test_lost_response_is_not_reissued_against_one_request_limit(backend, monkeypatch):
    monkeypatch.setenv("SERPAPI_MAX_REQUESTS", "1")
    calls = []
    def timeout(*a, **kw):
        calls.append(1)
        raise TimeoutError()
    monkeypatch.setattr("urllib.request.urlopen", timeout)
    assert web(RuntimeContext(), "museum").error_code == "timeout"
    assert maps(RuntimeContext()).error_code == "budget_exhausted"
    assert calls == [1]


def test_cancelled_remote_attempt_is_counted_but_late_result_is_not_cached(backend):
    control = CallControl()
    ctx = RuntimeContext()
    def late_result():
        control.cancelled.set()
        return {"late": True}
    kwargs = {"service": "web", "api_key": "fake", "request_key": "same query"}
    token = current_call.set(control)
    try:
        with pytest.raises(BudgetError) as error:
            run_search(ctx, **kwargs, fetch=late_result)
        assert error.value.error_code == "cancelled"
        with pytest.raises(BudgetError):
            run_search(ctx, **kwargs, fetch=lambda: pytest.fail("cancelled query sent"))
    finally:
        current_call.reset(token)
    result, trace = run_search(ctx, **kwargs, fetch=lambda: {"fresh": True})
    assert result == {"fresh": True} and trace["attempt"] == 2 and not trace["cache_hit"]
