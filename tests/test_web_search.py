"""web_search 执行器测试；禁止真实付费 API。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from tool import execute
from tool._http_safety import normalize_http_url
from tool.contract import Observation, RuntimeContext
from tool.web_search import _search as search_mod
from tool.web_search._search import WebSearchRequest


class FakeSearchEngine:
    """测试替身：记录请求并返回 Brave 风格载荷。"""

    name = "fake"
    max_top_k = 20

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.payload = payload if payload is not None else _sample_brave()
        self.calls: list[WebSearchRequest] = []

    def search(self, request: WebSearchRequest) -> dict[str, Any]:
        self.calls.append(request)
        return self.payload


def _sample_brave() -> dict[str, Any]:
    return {
        "web": {
            "results": [
                {
                    "title": "Example Bridge Page",
                    "url": "https://news.example.com/bridge",
                    "description": "A historic stone railing railway bridge.",
                    "extra_snippets": ["Photographed in winter."],
                    "content": "FULL PAGE TEXT MUST NOT LEAK",
                    "raw_content": "<html>secret</html>",
                },
                {
                    "title": "Forum thread",
                    "url": "https://forum.example.com/topic/12",
                    "description": "Discussion of the same span.",
                },
            ]
        },
        "answer": "Must not appear in observation",
        "raw_content": "Must not appear either",
    }


def _nested_keys(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        found.update(value)
        for item in value.values():
            found.update(_nested_keys(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_nested_keys(item))
    return found


def _search(
    *,
    operation: str = "keyword_search",
    inputs: dict[str, object] | None = None,
    engine: FakeSearchEngine | None = None,
    ctx: RuntimeContext | None = None,
) -> Observation:
    payload: dict[str, object] = {"query": "铁路桥 石栏"}
    if inputs:
        payload.update(inputs)
    runtime = ctx
    if runtime is None:
        runtime = RuntimeContext(
            extras={
                "web_search_engine": engine if engine is not None else FakeSearchEngine(),
            }
        )
    elif engine is not None:
        runtime.extras["web_search_engine"] = engine
    return execute(
        "web_search",
        operation,
        purpose="检索网页线索",
        inputs=payload,
        ctx=runtime,
    )


def test_keyword_search_returns_title_url_snippet_and_result_id() -> None:
    engine = FakeSearchEngine()
    observation = _search(engine=engine)
    assert observation.ok is True
    assert observation.result is not None
    assert engine.calls and engine.calls[0].query == "铁路桥 石栏"
    assert engine.calls[0].top_k == 10
    results = observation.result["results"]
    assert results[0]["result_id"] == "ws_1"
    assert results[0]["title"] == "Example Bridge Page"
    assert results[0]["url"] == "https://news.example.com/bridge"
    assert "historic stone railing" in results[0]["snippet"]
    assert "Photographed in winter." in results[0]["snippet"]
    assert results[1]["result_id"] == "ws_2"
    assert observation.result["applied"]["engine"] == "fake"
    assert observation.result["applied"]["top_k"] == 10
    dumped = str(observation.result)
    assert "FULL PAGE TEXT MUST NOT LEAK" not in dumped
    assert "Must not appear" not in dumped
    keys = _nested_keys(observation.result)
    assert "raw_content" not in keys
    assert "answer" not in keys
    assert "content" not in keys
    assert "confirmed_location" not in keys
    assert any("全文" in item for item in observation.result["assumptions"])
    assert any("web_page_read" in item for item in observation.result["assumptions"])


def test_site_search_requires_site() -> None:
    observation = execute(
        "web_search",
        "site_search",
        purpose="站点检索",
        inputs={"query": "铁路桥"},
        ctx=RuntimeContext(extras={"web_search_engine": FakeSearchEngine()}),
    )
    assert observation.ok is False
    assert observation.error_code == "missing_input"
    assert observation.error is not None
    assert "site" in observation.error


def test_site_search_adds_site_constraint() -> None:
    engine = FakeSearchEngine()
    observation = _search(
        operation="site_search",
        inputs={"site": "https://www.wikipedia.org/wiki/Bridge"},
        engine=engine,
    )
    assert observation.ok is True
    assert engine.calls[0].query == "铁路桥 石栏 site:wikipedia.org"
    assert observation.result is not None
    assert observation.result["applied"]["site"] == "wikipedia.org"
    assert "domains" not in observation.result["applied"]


def test_keyword_search_domains_become_site_operators() -> None:
    engine = FakeSearchEngine()
    observation = _search(
        inputs={"domains": ["https://news.example.com/a", "forum.example.com"]},
        engine=engine,
    )
    assert observation.ok is True
    assert engine.calls[0].query == (
        "铁路桥 石栏 (site:news.example.com OR site:forum.example.com)"
    )
    assert observation.result is not None
    assert observation.result["applied"]["domains"] == [
        "news.example.com",
        "forum.example.com",
    ]


def test_query_array_is_joined() -> None:
    engine = FakeSearchEngine()
    observation = _search(
        inputs={"query": ["铁路桥", "石栏", "历史照片"]},
        engine=engine,
    )
    assert observation.ok is True
    assert engine.calls[0].query == "铁路桥 石栏 历史照片"


def test_unmapped_time_range_is_reported_and_not_sent() -> None:
    engine = FakeSearchEngine()
    observation = _search(
        inputs={"time_range": "最早可用"},
        engine=engine,
    )
    assert observation.ok is True
    assert engine.calls[0].freshness is None
    assert observation.result is not None
    assert "time_range" not in observation.result["applied"]
    assert observation.result["applied"]["unsupported"]["time_range"] == "最早可用"


def test_mapped_year_range_is_sent_as_freshness() -> None:
    engine = FakeSearchEngine()
    observation = _search(
        inputs={"time_range": "1980-1995"},
        engine=engine,
    )
    assert observation.ok is True
    assert engine.calls[0].freshness == "1980-01-01to1995-12-31"
    assert observation.result is not None
    assert observation.result["applied"]["time_range"] == "1980-01-01to1995-12-31"
    assert "unsupported" not in observation.result["applied"]


def test_allow_real_api_false_without_engine_is_unavailable() -> None:
    observation = execute(
        "web_search",
        "keyword_search",
        purpose="闸门",
        inputs={"query": "铁路桥"},
        ctx=RuntimeContext(),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"
    assert observation.error is not None
    assert "ALLOW_REAL_TOOL_API" in observation.error


def test_allow_real_api_true_missing_key_is_unavailable(monkeypatch: Any) -> None:
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("SERPAPI_API_KEY", "")
    monkeypatch.setenv("SERPAPI_KEY", "")
    chinese = execute(
        "web_search",
        "keyword_search",
        purpose="缺钥匙",
        inputs={"query": "铁路桥"},
        ctx=RuntimeContext(),
    )
    assert chinese.ok is False
    assert chinese.error_code == "engine_unavailable"
    assert chinese.error is not None
    assert "SERPAPI" in chinese.error

    english = execute(
        "web_search",
        "keyword_search",
        purpose="缺英文检索钥匙",
        inputs={"query": "railway bridge"},
        ctx=RuntimeContext(),
    )
    assert english.ok is False
    assert english.error_code == "engine_unavailable"
    assert english.error is not None
    assert "SERPAPI" in english.error


def test_english_query_uses_serpapi_google(monkeypatch: Any) -> None:
    calls: list[Any] = []

    class _FakeHttpResponse:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._body = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeHttpResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        calls.append(request)
        parsed = urlparse(str(request.full_url))
        params = parse_qs(parsed.query)
        assert parsed.hostname == "serpapi.com"
        assert params["engine"] == ["google"]
        assert params["q"] == ["railway bridge site:news.example.com"]
        assert params["num"] == ["10"]
        assert params["hl"] == ["en"]
        assert params["api_key"] == ["test-serp-key"]
        assert params["tbs"] == ["cdr:1,cd_min:01/01/2020,cd_max:12/31/2020"]
        return _FakeHttpResponse(
            {
                "organic_results": [
                    {
                        "title": "Example Bridge Page",
                        "link": "https://news.example.com/bridge",
                        "snippet": "A historic stone railing railway bridge.",
                    }
                ],
                "answer_box": {"answer": "Must not appear in observation"},
            }
        )

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("SERPAPI_API_KEY", "test-serp-key")
    monkeypatch.setenv("SERPAPI_KEY", "")
    monkeypatch.setattr(search_mod.urllib.request, "urlopen", fake_urlopen)

    observation = execute(
        "web_search",
        "keyword_search",
        purpose="mock google",
        inputs={
            "query": "railway bridge",
            "domains": ["news.example.com"],
            "language": "en",
            "time_range": "2020",
        },
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert calls, "应发起一次 SerpAPI Google 请求"
    assert observation.result["applied"]["engine"] == "serpapi_google"
    assert observation.result["applied"]["language"] == "en"
    assert observation.result["applied"]["time_range"] == "2020-01-01to2020-12-31"
    assert "test-serp-key" not in str(observation.result)
    assert observation.result["results"][0]["url"] == "https://news.example.com/bridge"
    keys = _nested_keys(observation.result)
    assert "raw_content" not in keys
    assert "answer" not in keys
    dumped = str(observation.result)
    assert "FULL PAGE TEXT" not in dumped


def test_missing_query_is_missing_input() -> None:
    observation = execute(
        "web_search",
        "keyword_search",
        purpose="缺查询",
        inputs={},
        ctx=RuntimeContext(extras={"web_search_engine": FakeSearchEngine()}),
    )
    assert observation.ok is False
    assert observation.error_code == "missing_input"


def test_invalid_top_k_is_rejected() -> None:
    observation = _search(inputs={"top_k": "many"})
    assert observation.ok is False
    assert observation.error_code == "invalid_top_k"


def test_top_k_is_capped_by_engine_limit() -> None:
    engine = FakeSearchEngine()
    observation = _search(inputs={"top_k": 50}, engine=engine)
    assert observation.ok is True
    assert engine.calls[0].top_k == 20
    assert observation.result is not None
    assert observation.result["applied"]["top_k"] == 20


def _sample_baidu() -> dict[str, Any]:
    return {
        "organic_results": [
            {
                "title": "铁路桥新闻",
                "link": "https://news.example.cn/bridge",
                "snippet": "石栏铁路桥的公开报道。",
            },
            {
                "title": "重复链接",
                "link": "https://news.example.cn/bridge",
                "snippet": "应被去重。",
            },
        ],
        "social_media_results": [
            {
                "nickname": "铁路观察",
                "link": "https://weibo.com/example/status/1",
                "snippet": "现场照片在微博。",
                "source": "微博",
            }
        ],
        "error": None,
    }


def test_chinese_query_uses_serpapi_baidu(monkeypatch: Any) -> None:
    calls: list[Any] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> Any:
        del timeout
        calls.append(request)
        parsed = urlparse(str(request.full_url))
        params = parse_qs(parsed.query)
        assert parsed.hostname == "serpapi.com"
        assert params["engine"] == ["baidu"]
        assert params["q"] == ["铁路桥 石栏"]
        assert params["api_key"] == ["test-serp-key"]
        assert "freshness" not in params
        return _FakeHttpResponse(_sample_baidu())

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("SERPAPI_API_KEY", "test-serp-key")
    monkeypatch.setenv("SERPAPI_KEY", "")
    monkeypatch.setattr(search_mod.urllib.request, "urlopen", fake_urlopen)

    observation = execute(
        "web_search",
        "keyword_search",
        purpose="mock baidu",
        inputs={"query": "铁路桥 石栏", "time_range": "2020", "top_k": 50},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert calls, "应发起一次 SerpAPI 百度请求"
    assert observation.result["applied"]["engine"] == "serpapi_baidu"
    assert observation.result["applied"]["top_k"] == 10
    assert "time_range" not in observation.result["applied"]
    assert observation.result["applied"]["unsupported"]["time_range"] == (
        "2020-01-01to2020-12-31"
    )
    results = observation.result["results"]
    assert results[0]["title"] == "铁路桥新闻"
    assert results[0]["url"] == "https://news.example.cn/bridge"
    assert "公开报道" in results[0]["snippet"]
    assert results[1]["url"] == "https://weibo.com/example/status/1"
    assert results[1]["title"] == "铁路观察"
    assert len(results) == 2
    dumped = str(observation.result)
    assert "test-serp-key" not in dumped


def test_language_chinese_uses_serpapi_baidu(monkeypatch: Any) -> None:
    calls: list[Any] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> Any:
        del timeout
        calls.append(request)
        params = parse_qs(urlparse(str(request.full_url)).query)
        assert params["engine"] == ["baidu"]
        assert params["q"] == ["coffee shop"]
        return _FakeHttpResponse(_sample_baidu())

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("SERPAPI_API_KEY", "test-serp-key")
    monkeypatch.setattr(search_mod.urllib.request, "urlopen", fake_urlopen)

    observation = execute(
        "web_search",
        "keyword_search",
        purpose="语言走百度",
        inputs={"query": "coffee shop", "language": "中文"},
        ctx=RuntimeContext(),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert calls
    assert observation.result["applied"]["engine"] == "serpapi_baidu"
    assert observation.result["applied"]["language"] == "zh-hans"


class _FakeHttpResponse:
    """urlopen 替身：返回预设 JSON 字节。"""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


@pytest.mark.parametrize(
    ("operation", "scope", "query_suffix"),
    [
        ("site_search", {"site": "https://www.example.com/news"}, "site:example.com"),
        (
            "keyword_search",
            {"domains": ["example.com", "example.org"], "language": "en"},
            "site:example.com OR site:example.org lang:en",
        ),
    ],
)
def test_deepseek_applies_scoped_filters_and_preserves_search_handles(monkeypatch, operation, scope, query_suffix):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    url = "https://news.example.com/park"
    item = {
        "title": "Park",
        "url": url,
        "snippet": "Visitor hours",
        "date": "2024-03-01T00:59:59+01:00",
        "content": "private full text",
        "summary": "not the display snippet",
    }

    def respond(request, timeout):
        assert request.full_url == "https://api.deepseek.com/v1/tools/search"
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == "Bearer test-key"
        redirected = search_mod.urllib.request.HTTPRedirectHandler().redirect_request(
            request, None, 302, "Found", {}, "https://example.org/"
        )
        assert redirected.get_header("Authorization") is None
        assert json.loads(request.data) == {
            "query": f"park {query_suffix} after:2024-02-28 before:2024-03-01",
            "count": 50,
            "need_content": False,
        }
        return _FakeHttpResponse({
            "results": [
                item,
                dict(item, url="https://example.com.evil.org/"),
                dict(item, url="https://[invalid"),
                dict(item, date=None),
                dict(item, date="2024-03-01T00:00:00Z"),
                dict(item, date="invalid"),
            ]
        })

    monkeypatch.setattr(search_mod.urllib.request, "urlopen", respond)
    ctx = RuntimeContext()
    obs = _search(
        operation=operation,
        inputs={"query": "park", "time_range": "2024-02-29", "top_k": 99, **scope},
        ctx=ctx,
    )
    assert obs.ok, obs.error
    assert obs.result["applied"]["engine"] == "deepseek"
    assert obs.result["results"] == [{"title": "Park", "url": url, "snippet": "Visitor hours", "result_id": "ws_1"}]
    assert ctx.extras["_web_search_results"]["ws_1"]["url"] == url


@pytest.mark.parametrize(("site", "returned_host", "http_host"), [
    ("例子.中国", "news.xn--fsqu00a.xn--fiqs8s", "news.xn--fsqu00a.xn--fiqs8s"),
    ("xn--fsqu00a.xn--fiqs8s", "news.例子.中国.", "news.xn--fsqu00a.xn--fiqs8s."),
    ("faß.example", "xn--fa-hia.example", "xn--fa-hia.example"),
    ("xn--fa-hia.example", "faß.example", "xn--fa-hia.example"),
])
def test_deepseek_scope_matches_equivalent_international_hosts(monkeypatch, site, returned_host, http_host):
    url = f"https://{returned_host}/park"
    hosts = [url, f"https://{returned_host.rstrip('.')}.example.net/", "https://fass.example/"]
    monkeypatch.setattr(search_mod, "_http_json", lambda *args, **kwargs: {
        "results": [{"url": link, "title": "Park"} for link in hosts],
    })
    ctx = RuntimeContext(extras={"web_search_engine": search_mod.DeepSeekSearchEngine("fixture")})
    obs = _search(operation="site_search", inputs={"site": site}, ctx=ctx)
    assert obs.ok, obs.error
    assert [row["url"] for row in obs.result["results"]] == [url]
    result_id = obs.result["results"][0]["result_id"]
    assert normalize_http_url(ctx.extras["_web_search_results"][result_id]["url"]) == f"https://{http_host}/park"


def test_deepseek_bounds_and_configuration_errors(monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    assert "DEEPSEEK_API_KEY" in _search(ctx=RuntimeContext()).error
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    oversized = _search(inputs={"query": "桥" * 128, "domains": ["example.com"]}, ctx=RuntimeContext())
    assert oversized.error_code == "invalid_query"
    assert _search(inputs={"time_range": "2024-02-30"}, ctx=RuntimeContext()).error_code == "invalid_time_range"
    monkeypatch.setattr(search_mod.urllib.request, "urlopen", lambda *a, **k: _FakeHttpResponse({"results": []}))
    assert _search(inputs={"query": "桥" * 128}, ctx=RuntimeContext()).result["results"] == []
    monkeypatch.setattr(search_mod.urllib.request, "urlopen", lambda *a, **k: _FakeHttpResponse({}))
    assert _search(ctx=RuntimeContext()).error_code == "engine_unavailable"


@pytest.mark.parametrize("fault", ["handshake", "body", "unproven_eof"])
def test_deepseek_only_replays_an_unsent_post(monkeypatch, fault):
    import http.client
    import ssl
    from unittest.mock import Mock

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(http.client.HTTPConnection, "connect", lambda conn: setattr(conn, "sock", Mock()))
    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", Mock(side_effect=ssl.SSLEOFError()))
    requests = []

    def open_search(request, timeout):
        requests.append(request)
        if fault == "handshake" and len(requests) == 1:
            # Exercise the real stdlib handshake, substituting only TCP and TLS I/O.
            http.client.HTTPSConnection("test.invalid", timeout=timeout).request("POST", "/", body=request.data)
        if fault == "unproven_eof":
            raise ssl.SSLEOFError()
        response = _FakeHttpResponse({"results": []})
        if fault == "body":
            response.read = Mock(side_effect=http.client.IncompleteRead(b"partial"))
        return response

    monkeypatch.setattr(search_mod.urllib.request, "urlopen", open_search)
    obs = _search(inputs={"query": "public park"}, ctx=RuntimeContext())
    if fault == "handshake":
        assert len(requests) == 2
        assert obs.ok and obs.diagnostics["retry_count"] == 1
    else:
        assert len(requests) == 1 and not obs.ok
        assert obs.diagnostics["retry_count"] == 0


def test_deepseek_relative_day_is_rolling_24_hours():
    now = datetime(2024, 3, 1, 12, tzinfo=timezone.utc)
    start, end = search_mod._deepseek_time_window("pd", now)
    assert start == now - timedelta(hours=24)
    assert end == now
    assert not search_mod._published_in_window("2024-02-29T11:59:59Z", start, end)
    assert search_mod._published_in_window("2024-02-29T12:00:00Z", start, end)
