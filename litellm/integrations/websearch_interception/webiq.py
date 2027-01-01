"""Server-selected Web IQ transport for the Responses web-search interceptor."""

import logging
import os
import re
from contextvars import ContextVar
from datetime import date
from urllib.parse import urlsplit

import httpx
from fastapi import Depends, HTTPException, Request

from litellm._logging import verbose_logger, verbose_proxy_logger, verbose_router_logger
from litellm.constants import LITELLM_WEB_SEARCH_TOOL_NAME
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

ENDPOINT = "https://api.microsoft.ai/v3/search/web"
SOURCES = "web_search_call.action.sources"
active_webiq: ContextVar[dict | None] = ContextVar("active_webiq", default=None)
_DOMAIN = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")


def _no_debug_payloads(record: logging.LogRecord) -> bool:
    """DEBUG records dump raw request and response bodies, which carry the search query."""
    return record.levelno > logging.DEBUG or active_webiq.get() is None


for _logger in (verbose_logger, verbose_proxy_logger, verbose_router_logger):
    _logger.addFilter(_no_debug_payloads)


def _invalid():
    return HTTPException(400, "Unsupported or mixed Web IQ search conditions")


def parse_options(data: dict, tools: list) -> dict:
    if len(tools) != 1 or tools[0].get("type") != "web_search":
        raise _invalid()
    if any(
        data.get(k)
        for k in ("stream", "background", "previous_response_id", "conversation", "tool_choice", "extra_body", "prompt")
    ):
        raise _invalid()
    include = data.get("include", [])
    if include not in ([], [SOURCES]):
        raise _invalid()
    tool = tools[0]
    if set(tool) - {"type", "filters", "max_results", "freshness", "language", "region"}:
        raise _invalid()
    filters = tool.get("filters", {})
    if not isinstance(filters, dict) or set(filters) - {"allowed_domains", "blocked_domains"}:
        raise _invalid()
    params = {"maxResults": 5, "contentFormat": "passage", "maxLength": 3000, "safeSearch": "strict"}
    for field, target in (("allowed_domains", "includeSites"), ("blocked_domains", "excludeSites")):
        if field not in filters:
            continue
        domains = filters[field]
        if (
            not isinstance(domains, list)
            or not 1 <= len(domains) <= 100
            or not all(isinstance(d, str) and len(d) <= 253 and _DOMAIN.fullmatch(d.lower()) for d in domains)
        ):
            raise _invalid()
        params[target] = [d.lower() for d in domains]
    if "max_results" in tool:
        count = tool["max_results"]
        if type(count) is not int or not 1 <= count <= 50:
            raise _invalid()
        params["maxResults"] = count
    for field, pattern in (("language", r"[a-z]{2}"), ("region", r"[A-Z]{2}")):
        if field in tool:
            value = tool[field]
            if not isinstance(value, str) or not re.fullmatch(pattern, value):
                raise _invalid()
            params[field] = value
    if "freshness" in tool:
        value = tool["freshness"]
        if not isinstance(value, str):
            raise _invalid()
        if value not in ("day", "week", "month", "year"):
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}/\d{4}-\d{2}-\d{2}", value):
                raise _invalid()
            try:
                start, end = map(date.fromisoformat, value.split("/"))
            except ValueError:
                raise _invalid() from None
            if start > end:
                raise _invalid()
        params["freshness"] = value
    if include == [SOURCES]:
        raise HTTPException(501, "Web IQ cannot supply the required Responses search-call evidence")
    return {"params": params}


async def prepare_webiq_request(request: Request, user: UserAPIKeyAuth = Depends(user_api_key_auth)):
    """Bind opt-in state after authentication and reset it at request completion."""
    from litellm import callbacks
    from litellm.integrations.websearch_interception.handler import WebSearchInterceptionLogger
    from litellm.proxy.proxy_server import llm_router

    handlers = [h for h in callbacks if isinstance(h, WebSearchInterceptionLogger) and h.search_tool_name == "webiq"]
    if not handlers:
        yield
        return
    if len(handlers) != 1:
        raise HTTPException(503, "Web IQ interception configuration is ambiguous")
    from litellm.proxy.common_utils.http_parsing_utils import _read_request_body

    # Only keys explicitly granted the "webiq" search tool are redirected.
    permission = user.object_permission
    if "webiq" not in ((permission.search_tools if permission else None) or []):
        yield
        return
    data = await _read_request_body(request)
    tools = data.get("tools") or []
    if not isinstance(tools, list):
        raise _invalid()
    if any(
        isinstance(t, dict) and t.get("type") == "function" and t.get("name") == LITELLM_WEB_SEARCH_TOOL_NAME
        for t in tools
    ):
        raise _invalid()
    searches = [t for t in tools if isinstance(t, dict) and str(t.get("type", "")).startswith("web_search")]
    if not searches:
        yield
        return
    options = parse_options(data, tools)
    if request.headers.get("litellm-disable-message-redaction"):
        raise _invalid()
    if not os.environ.get("WEBIQ_API_KEY"):
        raise HTTPException(503, "Web IQ is not configured")
    configured = [t for t in (getattr(llm_router, "search_tools", None) or []) if t.get("search_tool_name") == "webiq"]
    if len(configured) != 1 or (configured[0].get("litellm_params") or {}).get("search_provider") != "webiq":
        raise HTTPException(503, "Web IQ search tool is not configured")
    if not user.api_key:
        raise HTTPException(403, "Authenticated key required for Web IQ")
    await handlers[0]._authorize_search_tool(configured[0], {"metadata": {"user_api_key_auth": user}})
    options["handler"] = handlers[0]
    token = active_webiq.set(options)
    try:
        yield
    finally:
        active_webiq.reset(token)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=15, follow_redirects=False, trust_env=False)


async def search(query: str, params: dict) -> list[dict]:
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        raise HTTPException(502, "Invalid Web IQ search query from model")
    key = os.environ.get("WEBIQ_API_KEY")
    if not key:
        raise HTTPException(503, "Web IQ is not configured")
    try:
        async with _client() as client:
            response = await client.post(ENDPOINT, headers={"x-apikey": key}, json={**params, "query": query})
            response.raise_for_status()
            rows = response.json()["webResults"]
        if not isinstance(rows, list) or len(rows) > params["maxResults"]:
            raise ValueError
        results = []
        for row in rows:
            url, title, content = row["url"], row["title"], row["content"]
            if not all(isinstance(v, str) for v in (url, title, content)) or row.get("isAdult") is True:
                raise ValueError
            parsed = urlsplit(url)
            hostname = parsed.hostname
            if parsed.scheme not in ("https", "http") or not hostname or parsed.username is not None:
                raise ValueError
            if "includeSites" in params and not any(_in_domain(hostname, d) for d in params["includeSites"]):
                raise ValueError
            if any(_in_domain(hostname, d) for d in params.get("excludeSites", [])):
                raise ValueError
            results.append({"url": url, "title": title, "content": content})
        return results
    except (httpx.HTTPError, KeyError, ValueError, TypeError):
        raise HTTPException(502, "Web IQ search failed or returned invalid evidence") from None


def validate_citations(response, sources: set[tuple[str, str]]) -> None:
    for item in response.model_dump().get("output", []):
        for content in item.get("content") or []:
            text = content.get("text", "")
            for annotation in content.get("annotations") or []:
                if annotation.get("type") != "url_citation":
                    continue
                start, end = annotation.get("start_index"), annotation.get("end_index")
                if (
                    (annotation.get("url"), annotation.get("title")) not in sources
                    or type(start) is not int
                    or type(end) is not int
                    or not isinstance(text, str)
                    or not 0 <= start < end <= len(text)
                ):
                    raise HTTPException(502, "Unsupported Web IQ citation evidence")


def _in_domain(hostname: str, domain: str) -> bool:
    hostname = hostname.rstrip(".").lower()
    return hostname == domain or hostname.endswith("." + domain)
