"""Server-selected Web IQ transport for the Responses web-search interceptor."""

import logging
import os
import re
from contextvars import ContextVar
from datetime import date
from urllib.parse import urlsplit

import httpx

from litellm._logging import verbose_logger, verbose_proxy_logger, verbose_router_logger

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
    from fastapi import HTTPException

    return HTTPException(400, "Unsupported or mixed Web IQ search conditions")


def parse_options(data: dict, tools: list) -> dict:
    if len(tools) != 1 or tools[0].get("type") != "web_search":
        raise _invalid()
    if any(
        data.get(k)
        for k in (
            "stream",
            "background",
            "previous_response_id",
            "conversation",
            "tool_choice",
            "extra_body",
            "prompt",
            "litellm_request_debug",
        )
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
        from fastapi import HTTPException

        raise HTTPException(501, "Web IQ cannot supply the required Responses search-call evidence")
    return {"params": params}


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=15, follow_redirects=False, trust_env=False)


async def search(query: str, params: dict) -> list[dict]:
    from fastapi import HTTPException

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
            if "\\" in url:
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
        from fastapi import HTTPException

        raise HTTPException(502, "Web IQ search failed or returned invalid evidence") from None


def validate_citations(response, sources: set[tuple[str, str]]) -> None:
    from fastapi import HTTPException

    for item in response.model_dump().get("output", []):
        for content in item.get("content") or []:
            text = content.get("text", "")
            for annotation in content.get("annotations") or []:
                if annotation.get("type") != "url_citation":
                    continue
                start, end = annotation.get("start_index"), annotation.get("end_index")
                url_val = annotation.get("url")
                title_val = annotation.get("title")
                if (
                    not isinstance(url_val, str)
                    or not isinstance(title_val, str)
                    or (url_val, title_val) not in sources
                    or type(start) is not int
                    or type(end) is not int
                    or not isinstance(text, str)
                    or not 0 <= start < end <= len(text)
                ):
                    raise HTTPException(502, "Unsupported Web IQ citation evidence")


def _in_domain(hostname: str, domain: str) -> bool:
    hostname = hostname.rstrip(".").lower()
    return hostname == domain or hostname.endswith("." + domain)
