"""Tests for A2A client request URL construction."""

from services.multi_agent_service.a2a.client import A2AClient


def test_agent_rpc_url_uses_starlette_root_endpoint():
    client = A2AClient()

    assert client._get_agent_rpc_url("http://travel-assistant:9101") == "http://travel-assistant:9101/"
    assert client._get_agent_rpc_url("http://charging-manager:9002/") == "http://charging-manager:9002/"


def test_message_request_uses_current_a2a_sdk_method_and_shape():
    client = A2AClient()

    request = client._build_message_request(
        task_id="task-1",
        method="message/send",
        message="物流超时且退款有争议",
        context=[{"role": "user", "content": "history"}],
        session_id="session-1",
    )

    assert request["method"] == "message/send"
    assert request["params"]["message"]["messageId"] == "task-1"
    assert request["params"]["message"]["contextId"] == "session-1"
    assert request["params"]["message"]["parts"] == [{"kind": "text", "text": "物流超时且退款有争议"}]
    assert request["params"]["configuration"]["blocking"] is True
    assert request["params"]["configuration"]["historyLength"] == 1


def test_extract_result_supports_current_message_part_shape():
    client = A2AClient()

    result = client._extract_result({
        "kind": "message",
        "role": "agent",
        "parts": [{"kind": "text", "text": "已查询到退款争议记录。"}],
    })

    assert result == "已查询到退款争议记录。"
