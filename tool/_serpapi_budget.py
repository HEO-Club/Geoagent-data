"""SerpAPI request budgets shared by Maps, Web and Lens. Cache evidence only in its session."""

import hashlib
import json
import os
import sqlite3
import threading
from collections import OrderedDict

from tool._call_control import current_call
from tool.contract import RuntimeContext


class BudgetError(Exception):
    def __init__(self, message: str, error_code: str):
        super().__init__(message)
        self.error_code = error_code


def quota_exhausted(message) -> bool:
    text = str(message).lower()
    if " or " in text and ("throughput" in text or "hourly" in text):
        return False
    return any(fragment in text for fragment in (
        "run out of searches", "no searches left", "no searches remaining",
        "no credits left", "insufficient credits", "insufficient balance",
        "monthly searches exhausted", "exceeded your monthly", "quota exhausted",
    ))


_LOCK = threading.RLock()
_MEMORY = sqlite3.connect(":memory:", check_same_thread=False)


def _limit(name):
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    if not value.isascii() or not value.isdecimal() or len(value) > 12:
        raise BudgetError(f"{name} 必须为非负整数", "invalid_budget")
    return int(value)


def _check_call():
    control = current_call.get()
    if control and (reason := control.stop_reason()):
        raise BudgetError(*reason)


def _ledger(account, service, *, exhausted=False):
    # Only counters and a hash of the account key are persisted, even across processes.
    path = (os.environ.get("SERPAPI_BUDGET_DB", "").strip()
            or os.environ.get("GEOAGENT_DEFAULT_SERPAPI_BUDGET_DB", "").strip())
    total_limit = _limit("SERPAPI_MAX_REQUESTS")
    web_limit = _limit("SERPAPI_MAX_WEB_REQUESTS") if service == "web" else None
    try:
        with _LOCK:
            conn = sqlite3.connect(path, timeout=10) if path else _MEMORY
            try:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute("""CREATE TABLE IF NOT EXISTS serpapi_budget (
                        account TEXT, service TEXT, attempts INTEGER DEFAULT 0, exhausted INTEGER DEFAULT 0,
                        PRIMARY KEY(account, service))""")
                    conn.execute("INSERT OR IGNORE INTO serpapi_budget(account,service) VALUES (?,?)", (account, service))
                    if exhausted:
                        conn.execute("UPDATE serpapi_budget SET exhausted=1 WHERE account=? AND service=?", (account, service))
                        return
                    total, blocked = conn.execute(
                        "SELECT sum(attempts), max(exhausted) FROM serpapi_budget WHERE account=?", (account,)
                    ).fetchone()
                    used, = conn.execute(
                        "SELECT attempts FROM serpapi_budget WHERE account=? AND service=?", (account, service)
                    ).fetchone()
                    if blocked:
                        raise BudgetError("SerpAPI 已报告账户额度耗尽，本批次停止远程检索", "quota_exhausted")
                    if total_limit is not None and total >= total_limit:
                        raise BudgetError(f"SerpAPI 批次请求预算已用完 ({total}/{total_limit})", "budget_exhausted")
                    if web_limit is not None and used >= web_limit:
                        raise BudgetError(f"SerpAPI 网页检索预算已用完 ({used}/{web_limit})", "budget_exhausted")
                    conn.execute("UPDATE serpapi_budget SET attempts=attempts+1 WHERE account=? AND service=?", (account, service))
                return {"service": service, "attempt": total + 1, "service_attempt": used + 1, "limit": total_limit}
            finally:
                if path:
                    conn.close()
    except sqlite3.Error as exc:
        raise BudgetError("无法访问 SERPAPI_BUDGET_DB，请检查路径及写入权限", "budget_unavailable") from exc


def run_search(ctx: RuntimeContext | None, *, service, api_key, request_key, fetch):
    account = hashlib.sha256(api_key.encode()).hexdigest()
    scope = ctx.extras if ctx is not None else {}
    with _LOCK:
        session_lock = scope.setdefault("_serpapi_lock", threading.RLock())
    with session_lock:
        _check_call()
        cache = scope.setdefault("_serpapi_cache", OrderedDict())
        signature = json.dumps(request_key, sort_keys=True, ensure_ascii=False)
        key = (account, service, signature)
        if key in cache:
            payload, trace = cache[key]
            cache.move_to_end(key)
            return payload, {**trace, "cache_hit": True}
        trace = _ledger(account, service)
        try:
            _check_call()
            payload = fetch()
        except Exception as exc:
            if getattr(exc, "error_code", None) == "quota_exhausted":
                _ledger(account, service, exhausted=True)
            raise
        _check_call()
        cache[key] = (payload, trace)
        if len(cache) > 64:
            cache.popitem(last=False)
        return payload, {**trace, "cache_hit": False}
