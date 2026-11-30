"""web_search 共享执行器，支持 SerpAPI 和 DeepSeek 网页搜索。"""

from __future__ import annotations

import json
from http.client import IncompleteRead
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Protocol, runtime_checkable

from tool._gate import allow_real_api as _allow_real_api
from tool._gate import load_tool_dotenv as _load_dotenv
from tool._http_retry import read_with_retry
from tool._http_safety import ascii_hostname
from tool._network_errors import classify_network_error
from tool._serpapi_budget import BudgetError, quota_exhausted, run_search
from tool.contract import Observation, RuntimeContext, declared_inputs

_DEFAULT_TOP_K = 10
_TOP_K_MIN = 1
_TOP_K_MAX = 100
_SERP_MAX_TOP_K = 10
_ENGINE_SERPAPI_BAIDU = "serpapi_baidu"
_ENGINE_SERPAPI_GOOGLE = "serpapi_google"
_DEFAULT_SERPAPI_ENDPOINT = "https://serpapi.com/search.json"
_DEEPSEEK_ENDPOINT = "https://api.deepseek.com/v1/tools/search"
_GOOGLE_HL = {
    "en": "en",
    "ja": "ja",
    "ko": "ko",
    "zh-hans": "zh-CN",
    "zh-hant": "zh-TW",
}
_GOOGLE_QDR = {"pd": "qdr:d", "pw": "qdr:w", "pm": "qdr:m", "py": "qdr:y"}
_DEFAULT_TIMEOUT_SEC = 30.0
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_CHINESE_LANGS = frozenset({"zh-hans", "zh-hant"})
_RELATIVE_FRESHNESS = frozenset({"pd", "pw", "pm", "py"})
_YEAR_RE = re.compile(r"^(\d{4})$")
_YEAR_RANGE_RE = re.compile(r"^(\d{4})\s*[-–—至到]\s*(\d{4})$")
_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})$")
_DATE_RANGE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})\s*to\s*(\d{4}-\d{2}-\d{2})$",
    re.IGNORECASE,
)
_LANGUAGE_CODE_RE = re.compile(r"^[a-z]{2}(?:-[a-z0-9]{2,8})?$")
_LANGUAGE_ALIASES = {
    "zh": "zh-hans",
    "zh-cn": "zh-hans",
    "zh-hans": "zh-hans",
    "zh-sg": "zh-hans",
    "cmn": "zh-hans",
    "zh-tw": "zh-hant",
    "zh-hk": "zh-hant",
    "zh-mo": "zh-hant",
    "zh-hant": "zh-hant",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "ja": "ja",
    "jp": "ja",
    "ko": "ko",
    "kr": "ko",
    "中文": "zh-hans",
    "简体": "zh-hans",
    "简体中文": "zh-hans",
    "繁体": "zh-hant",
    "繁體": "zh-hant",
    "繁体中文": "zh-hant",
    "英文": "en",
    "英语": "en",
    "english": "en",
    "chinese": "zh-hans",
    "日文": "ja",
    "日语": "ja",
    "韩文": "ko",
    "韩语": "ko",
}
_FORBIDDEN_KEYS = frozenset(
    {
        "answer",
        "body",
        "confirmed_location",
        "confirmed_place",
        "content",
        "full_text",
        "location_confirmed",
        "markdown",
        "raw_content",
        "taken_at",
    }
)
_ASSUMPTIONS = [
    "结果仅为标题、链接与摘要，不表示已阅读全文",
    "正文证据需继续调用 web_page_read",
]

class SearchInputError(Exception):
    """query / site / top_k 等输入无法按合同解析。"""

    def __init__(self, message: str, error_code: str) -> None:
        super().__init__(message)
        self.error_code = error_code

class EngineUnavailableError(Exception):
    """真实网页搜索引擎未配置、被闸门拒绝或调用失败。"""

    def __init__(
        self, message: str, error_code: str = "engine_unavailable", *,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.diagnostics = diagnostics or {}

@dataclass(frozen=True)
class WebSearchRequest:
    """组装后的网页检索请求；`query` 已含 site: 约束。"""

    query: str
    top_k: int
    language: str | None = None
    freshness: str | None = None
    domains: tuple[str, ...] = ()

@runtime_checkable
class WebSearchEngine(Protocol):
    """可注入的网页搜索引擎；测试用 extras['web_search_engine'] 替换。"""

    def search(self, request: WebSearchRequest) -> dict[str, Any]:
        """提交检索请求，返回 Brave 风格 `{web: {results: [...]}}` 载荷。"""


def _deepseek_time_window(freshness: str, now: datetime) -> tuple[datetime, datetime]:
    relative_days = {"pd": 1, "pw": 7, "pm": 30, "py": 365}
    if freshness in relative_days:
        return now - timedelta(days=relative_days[freshness]), now
    try:
        first, last = (date.fromisoformat(part) for part in freshness.split("to"))
        if first > last:
            raise ValueError
    except ValueError as exc:
        raise SearchInputError("time_range 必须为有效且先后有序的日期范围", "invalid_time_range") from exc
    return datetime.combine(first, time.min, timezone.utc), datetime.combine(last, time.max, timezone.utc)


def _published_in_window(value: Any, start: datetime, end: datetime) -> bool:
    if not isinstance(value, str):
        return False
    try:
        published = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return published.tzinfo is not None and start <= published <= end
    except ValueError:
        return False


class DeepSeekSearchEngine:
    """调用独立 Search API，查询和回执均不经过聊天模型。"""

    name = "deepseek"
    max_top_k = 50

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    def search(self, request: WebSearchRequest, *, diagnostics: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            domain_keys = tuple(ascii_hostname(domain).removesuffix(".") for domain in request.domains)
        except UnicodeError as exc:
            raise SearchInputError("站点域名无效", "invalid_query") from exc
        terms = [request.query]
        if request.language:
            terms.append(f"lang:{request.language}")
        window = None
        if request.freshness:
            window = _deepseek_time_window(request.freshness, datetime.now(timezone.utc))
            start, end = (bound.date() for bound in window)
            # Widen the provider's day-level bounds, then check exact UTC dates.
            if start > date.min:
                terms.append(f"after:{start - timedelta(days=1)}")
            if end < date.max:
                terms.append(f"before:{end + timedelta(days=1)}")
        query = " ".join(terms)
        if len(query) > 128:
            raise SearchInputError("DeepSeek 查询含筛选条件最多 128 个字符，请缩短检索词", "invalid_query")
        raw = _http_json(
            _DEEPSEEK_ENDPOINT,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"},
            timeout_sec=_DEFAULT_TIMEOUT_SEC,
            error_prefix="DeepSeek Search",
            json_body={"query": query, "count": request.top_k, "need_content": False},
            diagnostics=diagnostics,
        )
        if not isinstance(raw, dict) or not isinstance(raw.get("results"), list):
            raise EngineUnavailableError("DeepSeek Search 回执缺少 results 数组")
        rows = []
        for item in raw["results"]:
            if not isinstance(item, dict):
                continue
            if window and not _published_in_window(item.get("date"), *window):
                continue
            url = _clean_url(item.get("url"))
            if not url:
                continue
            if domain_keys:
                try:
                    host = ascii_hostname(urllib.parse.urlsplit(url).hostname or "").removesuffix(".")
                except UnicodeError:
                    continue
                if not any(host == domain or host.endswith("." + domain) for domain in domain_keys):
                    continue
            rows.append({"url": url, "title": item.get("title"), "description": item.get("snippet")})
        return {"web": {"results": rows}}


class SerpApiGoogleSearchEngine:
    """SerpAPI Google 网页搜索适配器；英文及其他非中文查询使用。"""

    name = _ENGINE_SERPAPI_GOOGLE
    max_top_k = _SERP_MAX_TOP_K

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str,
        timeout_sec: float,
    ) -> None:
        self._api_key = api_key
        self._endpoint = endpoint
        self._timeout_sec = timeout_sec

    def search(self, request: WebSearchRequest, *, diagnostics: dict[str, Any] | None = None) -> dict[str, Any]:
        params: dict[str, str] = {
            "engine": "google",
            "q": request.query,
            "num": str(request.top_k),
            "api_key": self._api_key,
        }
        hl = _google_hl(request.language)
        if hl:
            params["hl"] = hl
        tbs = _google_tbs(request.freshness)
        if tbs:
            params["tbs"] = tbs
        url = _append_query(self._endpoint, urllib.parse.urlencode(params))
        raw = _http_json(
            url,
            headers={"Accept": "application/json"},
            timeout_sec=self._timeout_sec,
            error_prefix="SerpAPI Google",
            diagnostics=diagnostics,
        )
        if not isinstance(raw, dict):
            raise EngineUnavailableError("SerpAPI Google 回执不是 JSON 对象")
        return _serp_organic_to_web(raw, include_social=False)


class SerpApiBaiduSearchEngine:
    """SerpAPI 百度网页搜索适配器；密钥与端点只读环境变量。"""

    name = _ENGINE_SERPAPI_BAIDU
    max_top_k = _SERP_MAX_TOP_K

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str,
        timeout_sec: float,
    ) -> None:
        self._api_key = api_key
        self._endpoint = endpoint
        self._timeout_sec = timeout_sec

    def search(self, request: WebSearchRequest, *, diagnostics: dict[str, Any] | None = None) -> dict[str, Any]:
        params: dict[str, str] = {
            "engine": "baidu",
            "q": request.query,
            "api_key": self._api_key,
        }
        url = _append_query(self._endpoint, urllib.parse.urlencode(params))
        raw = _http_json(
            url,
            headers={"Accept": "application/json"},
            timeout_sec=self._timeout_sec,
            error_prefix="SerpAPI Baidu",
            diagnostics=diagnostics,
        )
        if not isinstance(raw, dict):
            raise EngineUnavailableError("SerpAPI Baidu 回执不是 JSON 对象")
        return _serp_organic_to_web(raw, include_social=True)

def execute_keyword_search(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """按关键词和可选域名白名单检索网页，只返回标题、链接与摘要。"""

    del purpose
    return _run_search("keyword_search", inputs, ctx)

def execute_site_search(
    *,
    purpose: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None = None,
) -> Observation:
    """在指定站点内检索网页，只返回标题、链接与摘要。"""

    del purpose
    return _run_search("site_search", inputs, ctx)

def _run_search(
    operation: str,
    inputs: dict[str, Any],
    ctx: RuntimeContext | None,
) -> Observation:
    if operation == "site_search":
        inputs = declared_inputs(inputs, "query", "site", "time_range", "top_k")
    else:
        inputs = declared_inputs(
            inputs, "query", "domains", "language", "time_range", "top_k"
        )
    diagnostics = {"stage": "configuration"}
    try:
        query = _parse_query(inputs.get("query"))
        domains, site = _parse_scope(operation, inputs)
        language, unsupported_language = _parse_language(
            inputs.get("language") if operation == "keyword_search" else None,
        )
        freshness, unsupported_time = _parse_freshness(inputs.get("time_range"))
        requested_top_k = _parse_top_k(inputs.get("top_k"))
        engine = _resolve_engine(ctx, query=query, language=language)
        engine_name = str(getattr(engine, "name", "injected"))
        diagnostics = {"provider": engine_name, "stage": "search"}
        assembled = _with_site_operators(query, domains, grouped=engine_name != "deepseek")
        # 百度网页搜索没有 freshness 对应参数，已解析的时间范围只记不支持。
        if engine_name == _ENGINE_SERPAPI_BAIDU and freshness is not None:
            if unsupported_time is None:
                unsupported_time = freshness
            freshness = None
        max_top_k = _engine_max_top_k(engine)
        top_k = min(requested_top_k, max_top_k)
        request = WebSearchRequest(
            query=assembled,
            top_k=top_k,
            language=language,
            freshness=freshness,
            domains=tuple(domains),
        )
        budget = None
        transport = {}
        if isinstance(engine, (SerpApiGoogleSearchEngine, SerpApiBaiduSearchEngine)):
            payload, budget = run_search(
                ctx, service="web", api_key=engine._api_key,
                request_key=[engine_name, engine._endpoint, asdict(request)],
                fetch=lambda: engine.search(request, diagnostics=transport),
            )
        elif isinstance(engine, DeepSeekSearchEngine):
            payload = engine.search(request, diagnostics=transport)
        else:
            payload = engine.search(request)
    except SearchInputError as exc:
        return _fail(str(exc), exc.error_code)
    except (EngineUnavailableError, BudgetError) as exc:
        if isinstance(exc, EngineUnavailableError):
            diagnostics.update(exc.diagnostics)
        return Observation(ok=False, error=str(exc), error_code=exc.error_code, diagnostics=diagnostics)

    if transport.get("retry_count"):
        diagnostics.update(transport)
    results = _normalize_results(payload, top_k=top_k)
    # A search handle must survive intervening page/map calls and later searches.
    # Keep first-search ws_1 compatibility, but never reuse it for another URL.
    if ctx is not None:
        generation = ctx.extras.get('_web_search_generation', 0) + 1
        ctx.extras['_web_search_generation'] = generation
        registry = ctx.extras.setdefault('_web_search_results', {})
        for rank, row in enumerate(results, 1):
            row['result_id'] = f'ws_{rank}' if generation == 1 else f'ws_{generation}_{rank}'
            registry[row['result_id']] = dict(row)
    applied: dict[str, Any] = {
        "engine": engine_name,
        "query": assembled,
        "top_k": top_k,
    }
    if budget:
        applied["serpapi_budget"] = budget
    if site is not None:
        applied["site"] = site
    elif domains:
        applied["domains"] = list(domains)
    if language:
        applied["language"] = language
    if freshness:
        applied["time_range"] = freshness
    unsupported: dict[str, Any] = {}
    if unsupported_language is not None:
        unsupported["language"] = unsupported_language
    if unsupported_time is not None:
        unsupported["time_range"] = unsupported_time
    if unsupported:
        applied["unsupported"] = unsupported

    result: dict[str, Any] = {
        "operation": operation,
        "results": results,
        "applied": applied,
        "assumptions": list(_ASSUMPTIONS),
    }
    return Observation(ok=True, result=_strip_forbidden(result), diagnostics=diagnostics)

def _parse_query(raw: Any) -> str:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise SearchInputError("缺少必填输入 query", "missing_input")
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                raise SearchInputError("query 必须是字符串或字符串列表", "invalid_query")
            stripped = item.strip()
            if stripped:
                parts.append(stripped)
        if not parts:
            raise SearchInputError("缺少必填输入 query", "missing_input")
        return " ".join(parts)
    raise SearchInputError("query 必须是字符串或字符串列表", "invalid_query")

def _parse_scope(
    operation: str,
    inputs: dict[str, Any],
) -> tuple[list[str], str | None]:
    if operation == "site_search":
        site = _parse_site(inputs.get("site"))
        return [site], site
    domains = _parse_domains(inputs.get("domains"))
    return domains, None

def _parse_site(raw: Any) -> str:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise SearchInputError("缺少必填输入 site", "missing_input")
    if not isinstance(raw, str):
        raise SearchInputError("site 必须是字符串", "invalid_query")
    site = _normalize_site(raw)
    if not site:
        raise SearchInputError("缺少必填输入 site", "missing_input")
    return site

def _parse_domains(raw: Any) -> list[str]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        return [_normalize_site(stripped)] if stripped else []
    if not isinstance(raw, list):
        raise SearchInputError("domains 必须是字符串列表", "invalid_query")
    domains: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise SearchInputError("domains 必须是字符串列表", "invalid_query")
        site = _normalize_site(item)
        if site and site not in seen:
            domains.append(site)
            seen.add(site)
    return domains

def _normalize_site(value: str) -> str:
    text = value.strip()
    if not text:
        return ""
    parsed = urllib.parse.urlparse(text if "://" in text else f"https://{text}")
    host = (parsed.hostname or "").lower()
    host = host.removeprefix("www.")
    if host:
        return host
    return text.split("/")[0].strip().lower()

def _with_site_operators(query: str, domains: list[str], *, grouped: bool = True) -> str:
    if not domains:
        return query
    if len(domains) == 1:
        constraint = f"site:{domains[0]}"
    else:
        joined = " OR ".join(f"site:{item}" for item in domains)
        constraint = f"({joined})" if grouped else joined
    return f"{query} {constraint}".strip()

def _parse_language(raw: Any) -> tuple[str | None, Any | None]:
    if raw is None or raw == "":
        return None, None
    if not isinstance(raw, str):
        return None, raw
    text = raw.strip()
    if not text:
        return None, None
    aliased = _LANGUAGE_ALIASES.get(text.lower()) or _LANGUAGE_ALIASES.get(text)
    if aliased:
        return aliased, None
    code = text.lower()
    if _LANGUAGE_CODE_RE.fullmatch(code):
        return code, None
    return None, raw

def _parse_freshness(raw: Any) -> tuple[str | None, Any | None]:
    if raw is None or raw == "":
        return None, None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None, None
        lower = text.lower()
        if lower in _RELATIVE_FRESHNESS:
            return lower, None
        date_range = _DATE_RANGE_RE.fullmatch(re.sub(r"\s+", "", text))
        if date_range:
            return f"{date_range.group(1)}to{date_range.group(2)}", None
        year = _YEAR_RE.fullmatch(text)
        if year:
            value = year.group(1)
            return f"{value}-01-01to{value}-12-31", None
        year_range = _YEAR_RANGE_RE.fullmatch(text)
        if year_range:
            start, end = year_range.group(1), year_range.group(2)
            return f"{start}-01-01to{end}-12-31", None
        day = _DATE_RE.fullmatch(text)
        if day:
            value = day.group(1)
            return f"{value}to{value}", None
        return None, raw
    if isinstance(raw, dict):
        start = _bound_to_range(raw.get("start"))
        end = _bound_to_range(raw.get("end"))
        if start is not None and end is not None:
            return f"{start[0]}to{end[1]}", None
        return None, raw
    return None, raw

def _bound_to_range(raw: Any) -> tuple[str, str] | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int) and 1000 <= raw <= 9999:
        return f"{raw}-01-01", f"{raw}-12-31"
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if _YEAR_RE.fullmatch(text):
        return f"{text}-01-01", f"{text}-12-31"
    if _DATE_RE.fullmatch(text):
        return text, text
    return None

def _parse_top_k(raw: Any) -> int:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return _DEFAULT_TOP_K
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise SearchInputError("top_k 必须是整数", "invalid_top_k") from exc
    return max(_TOP_K_MIN, min(_TOP_K_MAX, value))

def _engine_max_top_k(engine: WebSearchEngine) -> int:
    raw = getattr(engine, "max_top_k", _SERP_MAX_TOP_K)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return _SERP_MAX_TOP_K
    if value < _TOP_K_MIN:
        return _SERP_MAX_TOP_K
    return min(value, _TOP_K_MAX)

def _wants_baidu(query: str, language: str | None) -> bool:
    """中文语言或未指定语言且查询含汉字时走百度。"""

    if language in _CHINESE_LANGS:
        return True
    if language is None and _HAN_RE.search(query) is not None:
        return True
    return False


def _resolve_engine(
    ctx: RuntimeContext | None,
    *,
    query: str,
    language: str | None,
) -> WebSearchEngine:
    extras = ctx.extras if ctx is not None else {}
    injected = extras.get("web_search_engine")
    if injected is not None:
        if not isinstance(injected, WebSearchEngine):
            raise EngineUnavailableError(
                "web_search_engine 必须提供 search(request)",
            )
        return injected
    _load_dotenv()
    if not _allow_real_api():
        raise EngineUnavailableError(
            "ALLOW_REAL_TOOL_API=false，禁止调用真实网页搜索 API",
        )
    provider = _env_value("WEB_SEARCH_PROVIDER", "serpapi").lower()
    if provider == "deepseek":
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise EngineUnavailableError("未配置 DEEPSEEK_API_KEY", diagnostics={"provider": "deepseek"})
        return DeepSeekSearchEngine(key)
    if provider != "serpapi":
        raise EngineUnavailableError("WEB_SEARCH_PROVIDER 必须为 serpapi 或 deepseek")
    api_key = _serpapi_api_key()
    if not api_key:
        raise EngineUnavailableError("未配置 SERPAPI_API_KEY 或 SERPAPI_KEY", diagnostics={"provider": "serpapi"})
    endpoint = _validated_https_endpoint(
        "SERPAPI_ENDPOINT",
        _DEFAULT_SERPAPI_ENDPOINT,
        allowed_hosts={"serpapi.com"},
    )
    timeout_sec = _env_timeout()
    if _wants_baidu(query, language):
        return SerpApiBaiduSearchEngine(
            api_key=api_key,
            endpoint=endpoint,
            timeout_sec=timeout_sec,
        )
    return SerpApiGoogleSearchEngine(
        api_key=api_key,
        endpoint=endpoint,
        timeout_sec=timeout_sec,
    )


def _serpapi_api_key() -> str:
    return (
        os.environ.get("SERPAPI_API_KEY", "").strip()
        or os.environ.get("SERPAPI_KEY", "").strip()
    )


def _validated_https_endpoint(
    name: str,
    default: str,
    *,
    allowed_hosts: set[str],
) -> str:
    endpoint = _env_value(name, default)
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise EngineUnavailableError(f"{name} 必须是有效 HTTPS 地址")
    allow_custom = os.environ.get("ALLOW_CUSTOM_TOOL_ENDPOINTS", "false").strip().lower()
    if parsed.hostname.lower() not in allowed_hosts and allow_custom not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        hosts = ", ".join(sorted(allowed_hosts))
        raise EngineUnavailableError(
            f"{name} 主机不在白名单（{hosts}）；自定义 HTTPS 端点需显式开启 ALLOW_CUSTOM_TOOL_ENDPOINTS",
        )
    return endpoint

def _env_value(name: str, default: str) -> str:
    raw = os.environ.get(name, "").strip()
    return raw or default

def _env_timeout() -> float:
    for name in ("SERPAPI_TIMEOUT_SEC",):
        raw = os.environ.get(name, "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        if value > 0:
            return value
    return _DEFAULT_TIMEOUT_SEC


def _google_hl(language: str | None) -> str | None:
    if not language:
        return None
    return _GOOGLE_HL.get(language)


def _google_tbs(freshness: str | None) -> str | None:
    """把已解析的时间范围写成 Google 的 tbs 参数。"""

    if not freshness:
        return None
    relative = _GOOGLE_QDR.get(freshness)
    if relative:
        return relative
    if "to" not in freshness:
        return None
    start, end = freshness.split("to", 1)

    def _us(iso: str) -> str | None:
        parts = iso.split("-")
        if len(parts) != 3:
            return None
        year, month, day = parts
        return f"{month}/{day}/{year}"

    start_us = _us(start)
    end_us = _us(end)
    if not start_us or not end_us:
        return None
    return f"cdr:1,cd_min:{start_us},cd_max:{end_us}"


def _serp_organic_to_web(raw: dict[str, Any], *, include_social: bool) -> dict[str, Any]:
    """把 SerpAPI organic（及可选社交媒体卡片）收成统一结果列表。"""

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _append(url: Any, title: Any, snippet: Any) -> None:
        cleaned = _clean_url(url)
        if not cleaned or cleaned in seen:
            return
        seen.add(cleaned)
        title_text = str(title).strip() if title is not None else ""
        snippet_text = snippet.strip() if isinstance(snippet, str) else ""
        rows.append(
            {
                "title": title_text,
                "url": cleaned,
                "description": snippet_text,
            }
        )

    organic = raw.get("organic_results")
    if isinstance(organic, list):
        for item in organic:
            if isinstance(item, dict):
                _append(item.get("link"), item.get("title"), item.get("snippet"))
    social = raw.get("social_media_results") if include_social else None
    if isinstance(social, list):
        for item in social:
            if not isinstance(item, dict):
                continue
            title = item.get("nickname") or item.get("source")
            _append(item.get("link"), title, item.get("snippet"))
    return {"web": {"results": rows}}

def _http_json(
    url: str,
    *,
    headers: dict[str, str],
    timeout_sec: float,
    error_prefix: str,
    json_body: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> Any:
    data = None if json_body is None else json.dumps(json_body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data)
    for key, value in headers.items():
        request.add_unredirected_header(key, value)
    transport = diagnostics if diagnostics is not None else {}
    try:
        raw = read_with_retry(
            request, timeout=min(timeout_sec, 30), read=lambda response: json.loads(response.read().decode("utf-8")),
            replay_after_send=False, diagnostics=transport,
        )
    except urllib.error.HTTPError as exc:
        error_diagnostics = {"http_status": exc.code, "retry_count": transport.get("retry_count", 0)}
        try:
            detail = exc.read(4096).decode("utf-8", errors="replace") if exc.fp else ""
        except (IncompleteRead, OSError):
            detail = ""
        finally:
            exc.close()
        if error_prefix.startswith("SerpAPI") and quota_exhausted(detail):
            raise EngineUnavailableError(
                f"SerpAPI HTTP {exc.code}：账户搜索额度已耗尽", "quota_exhausted", diagnostics=error_diagnostics,
            ) from exc
        if exc.code == 429:
            raise EngineUnavailableError(
                f"{error_prefix} HTTP 429：请求受限，账户余额需另行核实", "rate_limited", diagnostics=error_diagnostics,
            ) from exc
        raise EngineUnavailableError(
            f"{error_prefix} HTTP {exc.code}（检查权限/额度或服务状态）", diagnostics=error_diagnostics,
        ) from exc
    except (IncompleteRead, OSError) as exc:
        code, reason = classify_network_error(exc)
        raise EngineUnavailableError(f"{error_prefix}：{reason}", code, diagnostics=transport) from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise EngineUnavailableError(f"{error_prefix} 返回无效 JSON", diagnostics=transport) from exc
    if isinstance(raw, dict) and raw.get("error"):
        if error_prefix.startswith("SerpAPI") and quota_exhausted(raw["error"]):
            raise EngineUnavailableError("SerpAPI 账户搜索额度已耗尽", "quota_exhausted")
        if isinstance(raw["error"], dict):
            raise EngineUnavailableError(f"{error_prefix} 返回了 API 错误")
        empty = raw.get('error') in (
            "Google hasn't returned any results for this query.",
            "Baidu hasn't returned any results for this query.",
        )
        if not empty or raw.get('search_metadata', {}).get('status') == 'Error':
            raise EngineUnavailableError(f"{error_prefix} 失败: {raw['error']}")
    return raw

def _append_query(endpoint: str, query: str) -> str:
    separator = "&" if urllib.parse.urlparse(endpoint).query else "?"
    return f"{endpoint}{separator}{query}"

def _normalize_results(payload: dict[str, Any], *, top_k: int) -> list[dict[str, Any]]:
    web = payload.get("web") if isinstance(payload, dict) else None
    rows = web.get("results") if isinstance(web, dict) else None
    if not isinstance(rows, list):
        return []
    results: list[dict[str, Any]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        url = _clean_url(item.get("url"))
        if not url:
            continue
        title = item.get("title")
        snippet = _snippet_from(item)
        result_id = f"ws_{len(results) + 1}"
        results.append(
            {
                "result_id": result_id,
                "title": str(title).strip() if title is not None else "",
                "url": url,
                "snippet": snippet,
            }
        )
        if len(results) >= top_k:
            break
    return results

def _snippet_from(item: dict[str, Any]) -> str:
    parts: list[str] = []
    description = item.get("description")
    if isinstance(description, str) and description.strip():
        parts.append(description.strip())
    extras = item.get("extra_snippets")
    if isinstance(extras, list):
        for extra in extras:
            if isinstance(extra, str) and extra.strip() and extra.strip() not in parts:
                parts.append(extra.strip())
    return " ".join(parts)

def _clean_url(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    if not text:
        return ""
    try:
        parsed = urllib.parse.urlparse(text)
        hostname = parsed.hostname
    except ValueError:
        return ""
    if parsed.scheme not in {"http", "https"} or not hostname:
        return ""
    return text

def _strip_forbidden(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_forbidden(item)
            for key, item in value.items()
            if key not in _FORBIDDEN_KEYS
        }
    if isinstance(value, list):
        return [_strip_forbidden(item) for item in value]
    return value

def _fail(message: str, error_code: str) -> Observation:
    return Observation(ok=False, result=None, error=message, error_code=error_code)
