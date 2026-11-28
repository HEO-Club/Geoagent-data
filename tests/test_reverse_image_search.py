"""reverse_image_search 执行器测试；禁止真实付费 API。"""

from __future__ import annotations

import base64
import json
from http.client import HTTPConnection, HTTPSConnection, RemoteDisconnected
from io import BytesIO
from pathlib import Path
from ssl import SSLContext, SSLEOFError
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pytest
from PIL import Image

from tool import execute
from tool._call_control import CallControl, current_call
from tool.contract import Observation, RuntimeContext
from tool.reverse_image_search import _search as search_mod

_JPEG_QUALITY = 95


class FakeSearchEngine:
    """测试替身：记录提交字节并返回预设 Web Detection 载荷。"""

    name = "fake"

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.payload = payload if payload is not None else _sample_payload()
        self.calls: list[dict[str, Any]] = []

    def search(self, image_bytes: bytes, *, top_k: int) -> dict[str, Any]:
        self.calls.append({"image_bytes": image_bytes, "top_k": top_k})
        return self.payload


def _sample_payload() -> dict[str, Any]:
    return {
        "fullMatchingImages": [{"url": "https://cdn.example.com/full.jpg", "score": 0.9}],
        "partialMatchingImages": [{"url": "https://cdn.example.com/part.jpg"}],
        "pagesWithMatchingImages": [
            {
                "url": "https://news.example.com/bridge",
                "pageTitle": "Example Bridge Page",
                "fullMatchingImages": [{"url": "https://cdn.example.com/page-full.jpg"}],
            }
        ],
        "visuallySimilarImages": [{"url": "https://cdn.example.com/similar.jpg"}],
        "webEntities": [
            {"entityId": "/m/bridge", "description": "bridge", "score": 1.2},
        ],
        "bestGuessLabels": [{"label": "cable-stayed bridge", "languageCode": "en"}],
    }


def _gradient(path: Path, width: int = 40, height: int = 24) -> Path:
    image = Image.new("RGB", (width, height))
    pixels = image.load()
    assert pixels is not None
    for x in range(width):
        for y in range(height):
            pixels[x, y] = (x * 6, y * 10, 80)
    image.save(path)
    return path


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


def _jpeg_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=_JPEG_QUALITY)
    return buffer.getvalue()


def _search(
    tmp_path: Path,
    *,
    source: Path | None = None,
    operation: str = "search",
    inputs: dict[str, object] | None = None,
    engine: FakeSearchEngine | None = None,
    ctx: RuntimeContext | None = None,
) -> Observation:
    image = source if source is not None else _gradient(tmp_path / "src.png")
    payload: dict[str, object] = {"image": str(image)}
    if inputs:
        payload.update(inputs)
    runtime = ctx
    if runtime is None:
        runtime = RuntimeContext(
            extras={
                "artifact_dir": str(tmp_path / "out"),
                "reverse_image_search_engine": engine if engine is not None else FakeSearchEngine(),
            }
        )
    elif engine is not None:
        runtime.extras.setdefault("artifact_dir", str(tmp_path / "out"))
        runtime.extras["reverse_image_search_engine"] = engine
    return execute(
        "reverse_image_search",
        operation,
        purpose="以图搜图",
        inputs=payload,
        ctx=runtime,
    )


def test_search_returns_urls_and_match_types_without_location_claim(tmp_path: Path) -> None:
    engine = FakeSearchEngine()
    source = _gradient(tmp_path / "full.png")
    observation = _search(tmp_path, source=source, engine=engine)
    assert observation.ok is True
    assert observation.result is not None
    assert engine.calls and engine.calls[0]["top_k"] == 10
    with Image.open(source) as opened:
        expected = _jpeg_bytes(opened.convert("RGB"))
    assert engine.calls[0]["image_bytes"] == expected

    types = [item["match_type"] for item in observation.result["matches"]]
    assert types == ["full", "partial", "page", "similar"]
    assert observation.result["matches"][0]["image_url"] == "https://cdn.example.com/full.jpg"
    assert observation.result["matches"][2]["page_url"] == "https://news.example.com/bridge"
    assert observation.result["matches"][2]["title"] == "Example Bridge Page"
    assert observation.result["pages"][0]["url"] == "https://news.example.com/bridge"
    assert observation.result["entities"][0]["description"] == "bridge"
    assert observation.result["best_guess_labels"][0]["label"] == "cable-stayed bridge"
    assert observation.result["applied"]["engines"] == ["serpapi"]
    assert observation.result["applied"]["top_k"] == 10
    dumped = str(observation.result)
    assert "确认拍摄于" not in dumped
    assert "confirmed_location" not in _nested_keys(observation.result)
    assert any("地点" in item for item in observation.result["assumptions"])


def test_search_crop_submits_only_cropped_jpeg(tmp_path: Path) -> None:
    engine = FakeSearchEngine()
    source = _gradient(tmp_path / "src.png")
    observation = _search(
        tmp_path,
        source=source,
        operation="search_crop",
        inputs={"region": [10, 4, 20, 14]},
        engine=engine,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["region"] == [10, 4, 20, 14]
    assert observation.result["query_image_id"]
    crop_path = Path(observation.artifacts["image_path"])
    assert crop_path.is_file()
    cropped = Image.open(crop_path)
    assert cropped.size == (10, 10)

    with Image.open(source) as opened:
        expected_crop = _jpeg_bytes(opened.convert("RGB").crop((10, 4, 20, 14)))
        full_jpeg = _jpeg_bytes(opened.convert("RGB"))
    assert engine.calls[0]["image_bytes"] == expected_crop
    assert engine.calls[0]["image_bytes"] != full_jpeg


def test_current_image_named_region_and_default_top_k(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "named.png")
    engine = FakeSearchEngine()
    current = execute(
        "reverse_image_search",
        "search",
        purpose="当前图",
        inputs={"image": "$current_image"},
        ctx=RuntimeContext(
            current_image=str(source),
            extras={
                "artifact_dir": str(tmp_path / "cur"),
                "reverse_image_search_engine": engine,
            },
        ),
    )
    assert current.ok is True
    assert current.result is not None
    assert engine.calls[0]["top_k"] == 10

    named_engine = FakeSearchEngine()
    named = execute(
        "reverse_image_search",
        "search_crop",
        purpose="命名区域",
        inputs={"image": str(source), "region": "bridge_tower_top"},
        ctx=RuntimeContext(
            extras={
                "artifact_dir": str(tmp_path / "named"),
                "named_regions": {"bridge_tower_top": [2, 2, 20, 12]},
                "reverse_image_search_engine": named_engine,
            },
        ),
    )
    assert named.ok is True
    assert named.result is not None
    assert named.result["applied"]["region"] == [2, 2, 20, 12]


def test_top_k_truncates_and_dedupes_urls(tmp_path: Path) -> None:
    engine = FakeSearchEngine(
        {
            "fullMatchingImages": [
                {"url": "https://cdn.example.com/a.jpg"},
                {"url": "https://cdn.example.com/b.jpg"},
            ],
            "partialMatchingImages": [
                {"url": "https://cdn.example.com/a.jpg"},
                {"url": "https://cdn.example.com/c.jpg"},
            ],
            "pagesWithMatchingImages": [{"url": "https://news.example.com/d"}],
            "visuallySimilarImages": [
                {"url": "https://cdn.example.com/e.jpg"},
                {"url": "https://cdn.example.com/f.jpg"},
            ],
        }
    )
    observation = _search(tmp_path, inputs={"top_k": 3}, engine=engine)
    assert observation.ok is True
    assert observation.result is not None
    urls = [item["url"] for item in observation.result["matches"]]
    assert urls == [
        "https://cdn.example.com/a.jpg",
        "https://cdn.example.com/b.jpg",
        "https://cdn.example.com/c.jpg",
    ]
    assert engine.calls[0]["top_k"] == 3


def test_strips_confirmed_location_from_engine_payload(tmp_path: Path) -> None:
    engine = FakeSearchEngine(
        {
            "fullMatchingImages": [
                {
                    "url": "https://cdn.example.com/full.jpg",
                    "confirmed_location": "Paris",
                    "taken_at": "Eiffel Tower",
                }
            ],
            "confirmed_location": "Paris",
            "taken_at": "Eiffel Tower",
        }
    )
    observation = _search(tmp_path, engine=engine)
    assert observation.ok is True
    assert observation.result is not None
    keys = _nested_keys(observation.result)
    assert "confirmed_location" not in keys
    assert "taken_at" not in keys
    evidence = (
        str(observation.result["matches"])
        + str(observation.result["pages"])
        + str(observation.result["entities"])
        + str(observation.result["best_guess_labels"])
    )
    assert "Paris" not in evidence
    assert "Eiffel Tower" not in evidence
    assert observation.result["matches"][0]["url"] == "https://cdn.example.com/full.jpg"


def test_missing_unknown_engine_and_api_gate(tmp_path: Path) -> None:
    missing = execute("reverse_image_search", "search", purpose="缺图", inputs={})
    assert missing.ok is False
    assert missing.error_code == "missing_input"

    missing_region = execute(
        "reverse_image_search",
        "search_crop",
        purpose="缺区域",
        inputs={"image": str(_gradient(tmp_path / "need_region.png"))},
        ctx=RuntimeContext(
            extras={
                "artifact_dir": str(tmp_path / "miss_region"),
                "reverse_image_search_engine": FakeSearchEngine(),
            }
        ),
    )
    assert missing_region.ok is False
    assert missing_region.error_code == "missing_input"

    missing_file = _search(tmp_path, source=tmp_path / "nope.png")
    assert missing_file.ok is False
    assert missing_file.error_code == "image_not_found"

    unknown = _search(tmp_path, inputs={"engines": ["yandex"]})
    assert unknown.ok is False
    assert unknown.error_code == "unsupported_engine"

    mixed = _search(tmp_path, inputs={"engines": ["vision", "serpapi"]})
    assert mixed.ok is False
    assert mixed.error_code == "unsupported_engine"

    baidu = _search(tmp_path, inputs={"engines": ["baidu"]})
    assert baidu.ok is False
    assert baidu.error_code == "unsupported_engine"

    alias = _search(tmp_path, inputs={"engines": ["serpai", "google_lens"]})
    assert alias.ok is True
    assert alias.result is not None
    assert alias.result["applied"]["engines"] == ["serpapi"]

    gated = execute(
        "reverse_image_search",
        "search",
        purpose="禁网",
        inputs={"image": str(_gradient(tmp_path / "gate.png"))},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "gate")}),
    )
    assert gated.ok is False
    assert gated.error_code == "engine_unavailable"


def test_unresolved_named_region(tmp_path: Path) -> None:
    observation = _search(
        tmp_path,
        operation="search_crop",
        inputs={"region": "not_a_region"},
    )
    assert observation.ok is False
    assert observation.error_code == "unresolved_region"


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


def test_baidu_qianfan_crop_uses_seed_image_and_returns_source_pages(tmp_path, monkeypatch):
    def fake_open(_opener, request, *, timeout):
        assert request.full_url == "https://qianfan.baidubce.com/v2/tools/image_similar_info"
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == "Bearer synthetic-baidu-key"
        assert 0 < timeout <= 30
        data = json.loads(request.data)
        assert data["count"] == 50
        with Image.open(BytesIO(base64.b64decode(data["image"], validate=True))) as image:
            assert image.format == "JPEG"
            assert image.size == (10, 10)
        return _FakeHttpResponse({"code": "0", "result": {"err_code": 0, "res_data": {"res_items": [
            {"item_cate": "CATE_SAME", "objurl": "https://img.example.cn/exact.jpg",
             "fromurl": "https://news.example.cn/桥", "title": "桥"},
            {"item_cate": "CATE_SIMI", "objurl": "https://img.example.cn/similar.jpg",
             "fromurl": "https://news.example.cn/similar", "title": "相似场景"},
            {"objurl": "javascript:example", "fromurl": "data:text/html,example"},
        ]}}})

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("REVERSE_IMAGE_SEARCH_PROVIDER", "baidu_qianfan")
    monkeypatch.setenv("BAIDU_IMAGE_SEARCH_API_KEY", "synthetic-baidu-key")
    monkeypatch.setenv("BAIDU_IMAGE_SEARCH_TIMEOUT_SEC", "")
    monkeypatch.setattr(search_mod.urllib.request.OpenerDirector, "open", fake_open)
    result = execute(
        "reverse_image_search", "search_crop", purpose="mock Baidu crop",
        inputs={"image": str(_gradient(tmp_path / "baidu.png")), "region": [10, 4, 20, 14], "top_k": 100},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "crop")}),
    )
    assert result.ok, result.error
    assert result.result["applied"]["engine"] == "baidu_qianfan"
    assert result.result["applied"]["engines"] == ["baidu_qianfan"]
    assert result.result["pages"] == [
        {"url": "https://news.example.cn/%E6%A1%A5", "title": "桥", "image_urls": ["https://img.example.cn/exact.jpg"]},
        {"url": "https://news.example.cn/similar", "title": "相似场景", "image_urls": ["https://img.example.cn/similar.jpg"]},
    ]
    assert [row["match_type"] for row in result.result["matches"]] == ["full", "page", "page", "similar"]


@pytest.mark.parametrize(("http_status", "error_code"), [(401, "authentication_failed"), (429, "rate_limited")])
def test_baidu_qianfan_http_errors_omit_remote_body(tmp_path, monkeypatch, http_status, error_code):
    calls = []

    def fake_open(_opener, request, *, timeout):
        calls.append(timeout)
        raise HTTPError(request.full_url, http_status, "failure", {}, BytesIO(b"reflected-secret"))

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("REVERSE_IMAGE_SEARCH_PROVIDER", "baidu_qianfan")
    monkeypatch.setenv("BAIDU_IMAGE_SEARCH_API_KEY", "synthetic-baidu-key")
    monkeypatch.setattr(search_mod.urllib.request.OpenerDirector, "open", fake_open)
    observation = execute("reverse_image_search", "search", purpose="mock Baidu HTTP error",
                          inputs={"image": str(_gradient(tmp_path / "error.png"))})
    assert not observation.ok
    assert observation.error_code == error_code
    assert str(http_status) in observation.error
    assert "reflected-secret" not in observation.error
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("disconnect", "error_code"),
    [(lambda: URLError(SSLEOFError()), "tls_eof"), (RemoteDisconnected, "remote_disconnected")],
)
@pytest.mark.parametrize("recovers", [True, False])
def test_baidu_qianfan_reconnects_once_with_remaining_timeout(tmp_path, monkeypatch, disconnect, error_code, recovers):
    from tool import _http_retry
    now = [100.0]
    waits = []
    calls = []

    def fake_sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    def fail_handshake(*args, **kwargs):
        raise disconnect()

    def fake_open(opener, request, *, timeout):
        calls.append((opener, request, timeout))
        if len(calls) == 1 or not recovers:
            now[0] += 5
            HTTPSConnection("test.invalid").request("POST", "/", body=request.data)
        return _FakeHttpResponse({"code": "0", "result": {"err_code": 0, "res_data": {"res_items": [
            {"item_cate": "CATE_SIMI", "objurl": "https://img.example.cn/similar.jpg"},
        ]}}})

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("REVERSE_IMAGE_SEARCH_PROVIDER", "baidu_qianfan")
    monkeypatch.setenv("BAIDU_IMAGE_SEARCH_API_KEY", "synthetic-baidu-key")
    monkeypatch.setenv("BAIDU_IMAGE_SEARCH_TIMEOUT_SEC", "30")
    monkeypatch.setattr(HTTPConnection, "connect", lambda conn: setattr(conn, "sock", Mock()))
    monkeypatch.setattr(SSLContext, "wrap_socket", fail_handshake)
    monkeypatch.setattr(_http_retry, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=fake_sleep))
    monkeypatch.setattr(search_mod.urllib.request.OpenerDirector, "open", fake_open)
    observation = execute("reverse_image_search", "search", purpose="mock Baidu reconnection",
                          inputs={"image": str(_gradient(tmp_path / "reconnect.png"))})

    assert waits == [1.0]
    first, second = calls
    assert first[0] is not second[0]
    assert first[1] is not second[1]
    assert first[1].full_url == second[1].full_url
    assert first[1].data == second[1].data
    assert first[2] == 30
    assert second[2] == 24
    if recovers:
        assert observation.ok, observation.error
        assert observation.result["matches"][0]["image_url"] == "https://img.example.cn/similar.jpg"
    else:
        assert not observation.ok
        assert observation.error_code == error_code


def test_baidu_qianfan_cancels_during_reconnect_delay(tmp_path, monkeypatch):
    control = CallControl()
    calls = []
    waits = []

    def fake_open(_opener, request, *, timeout):
        calls.append(request.full_url)
        HTTPSConnection("test.invalid").request("POST", "/", body=request.data)

    def cancel_during_wait(seconds):
        waits.append(seconds)
        control.cancelled.set()
        return True

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("REVERSE_IMAGE_SEARCH_PROVIDER", "baidu_qianfan")
    monkeypatch.setenv("BAIDU_IMAGE_SEARCH_API_KEY", "synthetic-baidu-key")
    monkeypatch.setattr(HTTPConnection, "connect", lambda conn: setattr(conn, "sock", Mock()))
    monkeypatch.setattr(SSLContext, "wrap_socket", Mock(side_effect=RemoteDisconnected))
    monkeypatch.setattr(control.cancelled, "wait", cancel_during_wait)
    monkeypatch.setattr(search_mod.urllib.request.OpenerDirector, "open", fake_open)
    token = current_call.set(control)
    try:
        observation = execute("reverse_image_search", "search", purpose="mock Baidu cancellation",
                              inputs={"image": str(_gradient(tmp_path / "cancel.png"))})
    finally:
        current_call.reset(token)

    assert not observation.ok
    assert observation.error_code == "cancelled"
    assert waits == [1.0]
    assert len(calls) == 1


def test_baidu_qianfan_does_not_resubmit_after_response_loss(tmp_path, monkeypatch):
    response = _FakeHttpResponse({})
    response.read = Mock(side_effect=RemoteDisconnected())
    open_request = Mock(return_value=response)
    monkeypatch.setattr(search_mod.urllib.request.OpenerDirector, "open", open_request)
    engine = search_mod.BaiduQianfanImageSearchEngine(api_key="test-key", timeout_sec=5)
    with pytest.raises(search_mod.EngineUnavailableError) as error:
        engine.search((_gradient(tmp_path / "sample.png")).read_bytes(), top_k=1)
    assert error.value.error_code == "remote_disconnected" and open_request.call_count == 1


def test_serpapi_lens_payload_maps_to_urls_and_labels(tmp_path: Path) -> None:
    lens = {
        "exact_matches": [
            {
                "title": "Example Bridge",
                "link": "https://news.example.com/bridge",
                "thumbnail": "https://cdn.example.com/full.jpg",
            }
        ],
        "visual_matches": [
            {
                "title": "Similar span",
                "link": "https://photos.example.com/span",
                "image": "https://cdn.example.com/similar.jpg",
            }
        ],
        "knowledge_graph": {"title": "cable-stayed bridge", "kgmid": "/m/bridge"},
    }
    engine = FakeSearchEngine(search_mod._lens_to_web_detection(lens))
    observation = _search(tmp_path, engine=engine)
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["matches"][0]["match_type"] == "full"
    assert observation.result["matches"][0]["url"] == "https://cdn.example.com/full.jpg"
    types = [item["match_type"] for item in observation.result["matches"]]
    assert "page" in types
    assert "similar" in types
    assert observation.result["pages"][0]["url"] == "https://news.example.com/bridge"
    assert observation.result["best_guess_labels"][0]["label"] == "cable-stayed bridge"
    assert observation.result["entities"][0]["entity_id"] == "/m/bridge"


def test_serpapi_engine_uploads_then_searches(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    calls: list[str] = []

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        url = str(request.full_url)
        calls.append(url)
        if "search.json" in url:
            assert "engine=google_lens" in url
            assert "image_id=img_test_1" in url
            assert "api_key=test-serpapi-key" in url
            return _FakeHttpResponse(
                {
                    "visual_matches": [
                        {
                            "title": "Source page",
                            "link": "https://news.example.com/found",
                            "image": "https://cdn.example.com/hit.jpg",
                        }
                    ],
                    "knowledge_graph": {"title": "found object"},
                }
            )
        body = request.data or b""
        assert b'name="api_key"' in body
        assert b"test-serpapi-key" in body
        assert b"query.jpg" in body
        return _FakeHttpResponse({"image_id": "img_test_1"})

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("SERPAPI_API_KEY", "test-serpapi-key")
    monkeypatch.setenv("SERPAPI_KEY", "")
    monkeypatch.setattr(search_mod.urllib.request, "urlopen", fake_urlopen)

    observation = execute(
        "reverse_image_search",
        "search",
        purpose="mock lens",
        inputs={"image": str(_gradient(tmp_path / "lens.png"))},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "lens_out")}),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["engine"] == "serpapi"
    assert observation.result["pages"][0]["url"] == "https://news.example.com/found"
    assert observation.result["best_guess_labels"][0]["label"] == "found object"
    assert len(calls) == 2


def test_serpapi_missing_key_is_engine_unavailable(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("SERPAPI_API_KEY", "")
    monkeypatch.setenv("SERPAPI_KEY", "")
    monkeypatch.setenv("GOOGLE_VISION_API_KEY", "")
    observation = execute(
        "reverse_image_search",
        "search",
        purpose="缺钥匙",
        inputs={"image": str(_gradient(tmp_path / "nokey.png")), "engines": ["serpapi"]},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "nokey")}),
    )
    assert observation.ok is False
    assert observation.error_code == "engine_unavailable"
    assert observation.error is not None
    assert "SERPAPI" in observation.error


def test_real_engine_rejects_http_and_unapproved_hosts(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    source = _gradient(tmp_path / "endpoint.png")

    monkeypatch.setenv("SERPAPI_ENDPOINT", "http://serpapi.com/search.json")
    http_result = execute(
        "reverse_image_search",
        "search",
        purpose="拒绝 HTTP",
        inputs={"image": str(source)},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "http")}),
    )
    assert http_result.ok is False
    assert http_result.error_code == "engine_unavailable"
    assert http_result.error is not None and "HTTPS" in http_result.error

    monkeypatch.setenv("SERPAPI_ENDPOINT", "https://example.com/search.json")
    host_result = execute(
        "reverse_image_search",
        "search",
        purpose="拒绝未知主机",
        inputs={"image": str(source)},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "host")}),
    )
    assert host_result.ok is False
    assert host_result.error_code == "engine_unavailable"
    assert host_result.error is not None and "白名单" in host_result.error


class _FakeBaiduSession:
    """测试替身：不启动浏览器，返回预设 similar / guess。"""

    def __init__(self, payload: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        self.payload = payload if payload is not None else {
            "guess": ["图中可能是铁路桥"],
            "similar": [
                {
                    "thumb": "https://img.example.cn/t1.jpg",
                    "from": "https://news.example.cn/bridge",
                },
                {
                    "thumb": "https://img.example.cn/t2.jpg",
                    "from": "",
                },
            ],
        }
        self.error = error
        self.calls: list[bytes] = []

    def run(self, image_bytes: bytes) -> dict[str, Any]:
        self.calls.append(image_bytes)
        if self.error is not None:
            raise self.error
        return self.payload


def test_legacy_baidu_browser_is_not_selectable(tmp_path: Path, monkeypatch: Any) -> None:
    session = _FakeBaiduSession()
    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    observation = execute(
        "reverse_image_search",
        "search",
        purpose="不再提供百度识图",
        inputs={"image": str(_gradient(tmp_path / "baidu.png")), "engines": ["baidu"]},
        ctx=RuntimeContext(
            extras={
                "artifact_dir": str(tmp_path / "baidu_out"),
                "baidu_graph_session": session,
            }
        ),
    )
    assert observation.ok is False
    assert observation.error_code == "unsupported_engine"
    assert session.calls == []

    captcha = execute(
        "reverse_image_search",
        "search",
        purpose="不再提供百度识图",
        inputs={"image": str(_gradient(tmp_path / "cap.png")), "engines": ["baidu_graph"]},
        ctx=RuntimeContext(
            extras={
                "artifact_dir": str(tmp_path / "cap"),
                "baidu_graph_session": session,
            }
        ),
    )
    assert captcha.ok is False
    assert captcha.error_code == "unsupported_engine"
    assert session.calls == []


def test_default_engines_do_not_build_baidu_graph(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    built: list[str] = []
    original = search_mod._build_engine

    def spy(name: str, extras: dict[str, Any] | None = None) -> Any:
        built.append(name)
        return original(name, extras)

    monkeypatch.setenv("ALLOW_REAL_TOOL_API", "true")
    monkeypatch.setenv("SERPAPI_API_KEY", "test-serpapi-key")
    monkeypatch.setattr(search_mod, "_build_engine", spy)

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeHttpResponse:
        del timeout
        url = str(request.full_url)
        if "search.json" in url:
            return _FakeHttpResponse({"visual_matches": []})
        return _FakeHttpResponse({"image_id": "img_1"})

    monkeypatch.setattr(search_mod.urllib.request, "urlopen", fake_urlopen)
    observation = execute(
        "reverse_image_search",
        "search",
        purpose="默认不走百度",
        inputs={"image": str(_gradient(tmp_path / "def.png"))},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "def")}),
    )
    assert observation.ok is True
    assert built == ["serpapi"]
    assert "baidu_graph" not in built
