import asyncio
import json
import logging
from unittest.mock import AsyncMock

import httpx
import pytest

import litellm
from litellm._logging import verbose_logger, verbose_proxy_logger, verbose_router_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.websearch_interception import webiq
from litellm.integrations.websearch_interception.handler import WebSearchInterceptionLogger
from litellm.llms.custom_httpx import llm_http_handler
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.setenv("WEBIQ_API_KEY", "dummy-provider-key")
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(["openai"], "webiq")])
    router = litellm.Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "api_key": "dummy-model-key",
                },
            }
        ],
        num_retries=2,
    )
    router.search_tools = [{"search_tool_name": "webiq", "litellm_params": {"search_provider": "webiq"}}]
    monkeypatch.setattr(proxy_server, "llm_router", router)
    auth = UserAPIKeyAuth(
        api_key="test-auth",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="fixture", search_tools=["webiq"]),
    )
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: auth)
    model_calls = []
    query = "unique-search-query"
    state = {
        "status": 200,
        "rows": [
            {
                "url": "https://good.example.org/article",
                "title": "Real title",
                "content": "Source passage",
                "isAdult": False,
            }
        ],
        "annotations": [],
    }

    async def model_post(**kwargs):
        body = kwargs.get("json") or json.loads(kwargs["data"])
        model_calls.append(body)
        output = (
            [
                {
                    "type": "function_call",
                    "name": "litellm_web_search",
                    "arguments": json.dumps({"query": query}),
                    "call_id": "call_test",
                    "id": "fc_test",
                    "status": "completed",
                }
            ]
            if len(model_calls) == 1
            else [
                {
                    "type": "message",
                    "id": "msg_test",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Answer", "annotations": state["annotations"]}],
                }
            ]
        )
        if len(model_calls) > 1:
            output = [*state.get("extra_output", []), *output]
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "output": output,
                "created_at": 100,
                "model": "gpt-4o",
                "status": "completed",
            },
            request=httpx.Request("POST", kwargs["url"]),
        )

    model = AsyncMock()
    model.post.side_effect = model_post
    monkeypatch.setattr(llm_http_handler, "get_async_httpx_client", lambda **_: model)
    web_calls = []

    def upstream(request):
        assert str(request.url) == webiq.ENDPOINT
        assert request.headers["x-apikey"] == "dummy-provider-key"
        web_calls.append(json.loads(request.content))
        return httpx.Response(state["status"], json={"webResults": state["rows"], "diagnostic": query})

    original = httpx.AsyncClient
    monkeypatch.setattr(webiq, "_client", lambda: original(transport=httpx.MockTransport(upstream)))
    return auth, model_calls, web_calls, state


async def request(**overrides):
    body = {"model": "test-model", "input": "Search for information", "tools": [{"type": "web_search"}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://test") as client:
        return await client.post("/v1/responses", json={**body, **overrides})


@pytest.mark.asyncio
async def test_real_responses_route_preserves_request_without_synthetic_output(gateway):
    _, models, searches, _ = gateway
    r = await request(
        tools=[
            {
                "type": "web_search",
                "max_results": 2,
                "freshness": "week",
                "language": "ko",
                "region": "KR",
                "filters": {"allowed_domains": ["example.org"], "blocked_domains": ["blocked.example.org"]},
            }
        ],
    )
    assert r.status_code == 200, r.text
    assert searches == [
        {
            "query": "unique-search-query",
            "maxResults": 2,
            "language": "ko",
            "region": "KR",
            "freshness": "week",
            "contentFormat": "passage",
            "maxLength": 3000,
            "safeSearch": "strict",
            "includeSites": ["example.org"],
            "excludeSites": ["blocked.example.org"],
        }
    ]
    assert len(models) == 2
    assert models[0]["tools"][0]["type"] == "function"
    assert models[1]["tool_choice"] == {"type": "none"}
    assert "Source passage" in str(models[1]["input"])
    (message,) = r.json()["output"]
    assert message["id"] == "msg_test"
    assert message["content"][0]["annotations"] == []
    assert "unique-search-query" not in r.text


@pytest.mark.asyncio
async def test_required_native_search_evidence_is_rejected_before_provider_calls(gateway):
    _, models, searches, _ = gateway
    r = await request(include=[webiq.SOURCES])
    assert r.status_code == 501, r.text
    assert "cannot supply the required Responses search-call evidence" in r.text
    assert "output" not in r.json()
    assert models == searches == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools",
    [
        [{"type": "web_search", "max_results": 2, "user_location": {"city": "Seoul"}}],
        [{"type": "web_search"}, {"type": "file_search"}],
    ],
)
async def test_mixed_conditions_rejected(gateway, tools):
    _, models, searches, _ = gateway
    assert (await request(tools=tools)).status_code == 400
    assert models == searches == []


@pytest.mark.asyncio
async def test_team_permission_denial_precedes_both_providers(gateway, monkeypatch):
    auth, models, searches, _ = gateway
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth import auth_checks

    auth.team_id = "team-fixture"
    team = LiteLLM_TeamTable(
        team_id="team-fixture",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="team", search_tools=["another-tool"]),
    )
    monkeypatch.setattr(auth_checks, "get_team_object", AsyncMock(return_value=team))
    r = await request()
    assert r.status_code == 403, r.text
    assert models == searches == []


@pytest.mark.asyncio
async def test_key_without_grant_keeps_existing_behaviour(gateway):
    auth, models, searches, _ = gateway
    auth.object_permission = None
    r = await request(tools=[{"type": "web_search", "user_location": {"type": "approximate", "country": "KR"}}])
    assert r.status_code == 200, r.text
    assert searches == []
    assert models[0]["tools"][0]["type"] == "web_search"


@pytest.mark.asyncio
async def test_smuggled_tools_are_rejected(gateway):
    _, models, searches, _ = gateway
    assert (await request(extra_body={"tools": [{"type": "web_search"}]})).status_code == 400
    assert models == searches == []


@pytest.mark.asyncio
async def test_reasoning_item_without_content_is_accepted(gateway):
    _, _, _, state = gateway
    state["extra_output"] = [{"type": "reasoning", "id": "rs_test", "summary": [], "content": None}]
    r = await request()
    assert r.status_code == 200, r.text


@pytest.mark.asyncio
async def test_success_callbacks_do_not_receive_the_search_query(gateway, monkeypatch):
    payloads: list[str] = []

    class Capture(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            payloads.append(str(kwargs.get("standard_logging_object")) + str(response_obj))

    monkeypatch.setattr(litellm, "callbacks", [*litellm.callbacks, Capture()])
    assert (await request()).status_code == 200
    for _ in range(50):
        if payloads:
            break
        await asyncio.sleep(0.1)
    assert payloads
    assert not [p for p in payloads if "unique-search-query" in p]


@pytest.mark.asyncio
async def test_upstream_failure_is_not_fallback_or_payload_disclosure(gateway, caplog):
    _, models, searches, state = gateway
    state["status"] = 429
    r = await request()
    assert r.status_code == 502, r.text
    assert "unique-search-query" not in r.text + caplog.text
    assert "dummy-provider-key" not in r.text + caplog.text
    assert len(models) == len(searches) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://good.example.org/article", 200),
        ("https://invented.example.org/", 502),
    ],
)
async def test_only_supplied_citations_are_returned(gateway, url, expected):
    _, _, _, state = gateway
    state["annotations"] = [
        {"type": "url_citation", "url": url, "title": "Real title", "start_index": 0, "end_index": 6}
    ]
    r = await request()
    assert r.status_code == expected, r.text
    if expected == 200:
        assert r.json()["output"][-1]["content"][0]["annotations"] == state["annotations"]
    else:
        assert "Unsupported Web IQ citation evidence" in r.text


@pytest.mark.asyncio
async def test_private_tool_name_cannot_bypass_conditions(gateway):
    _, models, searches, _ = gateway
    r = await request(tools=[{"type": "function", "name": "litellm_web_search", "parameters": {}}])
    assert r.status_code == 400, r.text
    assert models == searches == []


@pytest.mark.asyncio
async def test_backslash_url_is_rejected(gateway):
    """backslashを含む URL은 도메인 확인 전에 거부되어야 함 (P2: 웹백슬래시 거부)."""
    _, _, _, state = gateway
    state["rows"] = [
        {
            "url": "https://good.example.org/evil\\payload",
            "title": "Evil",
            "content": "x",
            "isAdult": False,
        }
    ]
    r = await request()
    assert r.status_code == 502, r.text


@pytest.mark.asyncio
async def test_streaming_is_rejected_before_model_call(gateway):
    """스트리밍 요청은 parse_options에서 400으로 거부되며 모델 호출 전에 차단됨 (P2: 스트리밍 거부)."""
    _, models, searches, _ = gateway
    r = await request(stream=True)
    assert r.status_code == 400, r.text
    assert models == searches == []



@pytest.mark.asyncio
async def test_request_debug_warning_redacts_raw_responses(gateway, caplog, monkeypatch):
    from litellm.litellm_core_utils.litellm_logging import Logging

    update_environment = Logging.update_environment_variables

    def enable_request_debug(self, litellm_params, *args, **kwargs):
        return update_environment(self, {**litellm_params, "litellm_request_debug": True}, *args, **kwargs)

    observed = []
    callback = Logging.post_call

    def capture_post_call(self, original_response, *args, **kwargs):
        observed.append(original_response)
        return callback(self, original_response, *args, **kwargs)

    monkeypatch.setattr(Logging, "post_call", capture_post_call)
    monkeypatch.setattr(Logging, "update_environment_variables", enable_request_debug)
    caplog.set_level(logging.WARNING, logger=verbose_logger.name)
    verbose_logger.addHandler(caplog.handler)
    try:
        r = await request()
    finally:
        verbose_logger.removeHandler(caplog.handler)
    assert r.status_code == 200, r.text
    raw_warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and record.getMessage().startswith("RAW RESPONSE:")
    ]
    assert raw_warnings
    assert len(observed) == 2
    assert observed == ["[Web IQ response redacted]"] * 2
    assert all("[Web IQ response redacted]" in message for message in raw_warnings)
    assert "unique-search-query" not in caplog.text


@pytest.mark.asyncio
async def test_debug_logs_do_not_carry_the_search_query(gateway):
    records: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    loggers = [verbose_logger, verbose_proxy_logger, verbose_router_logger]
    levels = [logger.level for logger in loggers]
    capture = Capture()
    for logger in loggers:
        logger.addHandler(capture)
        logger.setLevel(logging.DEBUG)
    try:
        assert (await request()).status_code == 200
    finally:
        for logger, level in zip(loggers, levels):
            logger.removeHandler(capture)
            logger.setLevel(level)
    assert records
    leaked = [line[:160] for line in records if "unique-search-query" in line]
    assert leaked == []
