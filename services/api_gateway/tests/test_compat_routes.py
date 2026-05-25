"""Tests for frontend compatibility routes exposed by the API Gateway."""

import httpx
import pytest
from fastapi.testclient import TestClient

from services.api_gateway.app import create_app
from services.common.config import ServiceConfig
from services.common.fastapi_nacos import ServiceNames


class FakeServiceClient:
    """Small async service client fake that records gateway forwarding calls."""

    def __init__(self):
        self.calls = []

    async def get(self, service_name: str, path: str, **kwargs):
        return await self.request(service_name, "GET", path, **kwargs)

    async def request(self, service_name: str, method: str, path: str, **kwargs):
        self.calls.append({
            "service_name": service_name,
            "method": method,
            "path": path,
            "kwargs": kwargs,
        })
        return httpx.Response(
            200,
            json=self._payload(service_name, method, path),
            request=httpx.Request(method, f"http://{service_name}{path}"),
        )

    def _payload(self, service_name: str, method: str, path: str):
        if path == "/health":
            if service_name == ServiceNames.MULTI_AGENT_SERVICE:
                return {
                    "status": "healthy",
                    "online_agents": 1,
                    "total_agents": 1,
                }
            return {
                "status": "healthy",
                "service": service_name,
                "message": f"{service_name} is running",
            }

        if service_name == ServiceNames.RAG_SERVICE:
            if method == "POST" and path == "/api/retrieve":
                return {
                    "documents": [],
                    "original_query": "pricing",
                    "latency_ms": 1,
                }
            if method == "GET" and path == "/api/stats":
                return {
                    "total_documents": 0,
                    "total_chunks": 0,
                    "index_size_bytes": 0,
                }

        if service_name == ServiceNames.MCP_SERVICE:
            if method == "GET" and path == "/api/tools":
                return {
                    "tools": [
                        {
                            "name": "lookup_order",
                            "description": "Lookup an order",
                            "inputSchema": {},
                        }
                    ]
                }
            if method == "GET" and path == "/api/tools/lookup_order/schema":
                return {
                    "name": "lookup_order",
                    "description": "Lookup an order",
                    "inputSchema": {},
                }
            if method == "POST" and path == "/api/tools/execute":
                return {"success": True, "result": {"order_id": "A-1"}}

        if service_name == ServiceNames.MEMORY_SERVICE:
            if method == "GET" and path == "/api/conversations":
                return {
                    "conversations": [],
                    "total": 0,
                    "page": 1,
                    "page_size": 20,
                }
            if method == "GET" and path == "/api/stats":
                return {
                    "total_conversations": 0,
                    "total_messages": 0,
                    "total_memories": 0,
                    "namespaces": [],
                    "memory_types": {},
                }

        if service_name == ServiceNames.MULTI_AGENT_SERVICE:
            if method == "GET" and path == "/api/agents":
                return {
                    "agents": [
                        {
                            "id": "billing-advisor",
                            "description": "Billing support",
                            "endpoint": "http://billing-advisor:9003",
                            "capabilities": ["billing"],
                            "status": "online",
                        }
                    ],
                    "total": 1,
                }
            if method == "POST" and path == "/api/query":
                return {"message": "Billing answer", "sources": ["billing-advisor"]}

        if service_name == ServiceNames.MONITORING_SERVICE:
            if method == "GET" and path == "/api/metrics":
                return {
                    "counters": {
                        "gateway_requests": {
                            "api_gateway": 3,
                        }
                    },
                    "gauges": {},
                }

        return {"ok": True}


@pytest.fixture
def fake_client():
    return FakeServiceClient()


@pytest.fixture
def api_client(fake_client):
    config = ServiceConfig(
        service_name="api-gateway",
        nacos_enabled=False,
        log_to_file=False,
    )
    app = create_app(config)
    app.state.service_client = fake_client
    app.state.llm_config = {
        "provider": "ollama",
        "model": "qwen2.5:7b",
        "base_url": "http://localhost:11434",
        "temperature": 0.7,
        "max_tokens": 4096,
        "supports_tools": True,
    }
    return TestClient(app)


def test_frontend_health_routes_forward_to_backend_services(api_client, fake_client):
    expected_routes = {
        "/api/mcp/health": ServiceNames.MCP_SERVICE,
        "/api/rag/health": ServiceNames.RAG_SERVICE,
        "/api/agent/health": ServiceNames.SINGLE_AGENT_SERVICE,
        "/api/monitoring/health": ServiceNames.MONITORING_SERVICE,
    }

    for route, service_name in expected_routes.items():
        response = api_client.get(route)

        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
        assert fake_client.calls[-1]["service_name"] == service_name
        assert fake_client.calls[-1]["path"] == "/health"


def test_rag_compatibility_routes_forward_to_native_rag_api(api_client, fake_client):
    retrieve_response = api_client.post("/api/rag/retrieve", json={"query": "pricing"})
    stats_response = api_client.get("/api/rag/stats")

    assert retrieve_response.status_code == 200
    assert retrieve_response.json()["original_query"] == "pricing"
    assert stats_response.status_code == 200
    assert stats_response.json()["total_documents"] == 0
    assert fake_client.calls[-2]["service_name"] == ServiceNames.RAG_SERVICE
    assert fake_client.calls[-2]["method"] == "POST"
    assert fake_client.calls[-2]["path"] == "/api/retrieve"
    assert fake_client.calls[-1]["path"] == "/api/stats"


def test_mcp_compatibility_routes_map_schema_and_execution(api_client, fake_client):
    tools_response = api_client.get("/api/mcp/tools")
    schema_response = api_client.get("/api/mcp/tools/lookup_order")
    execute_response = api_client.post(
        "/api/mcp/tools/lookup_order/execute",
        json={"arguments": {"order_id": "A-1"}},
    )

    assert tools_response.status_code == 200
    assert tools_response.json()["tools"][0]["name"] == "lookup_order"
    assert schema_response.status_code == 200
    assert schema_response.json()["name"] == "lookup_order"
    assert execute_response.status_code == 200
    assert execute_response.json()["success"] is True
    assert fake_client.calls[-2]["path"] == "/api/tools/lookup_order/schema"
    assert fake_client.calls[-1]["path"] == "/api/tools/execute"
    assert fake_client.calls[-1]["kwargs"]["json"]["tool_name"] == "lookup_order"


def test_memory_and_monitoring_compatibility_routes(api_client, fake_client):
    conversations_response = api_client.get("/api/memory/conversations")
    memory_stats_response = api_client.get("/api/memory/stats")
    monitoring_stats_response = api_client.get("/api/monitoring/stats")

    assert conversations_response.status_code == 200
    assert conversations_response.json()["conversations"] == []
    assert memory_stats_response.status_code == 200
    assert memory_stats_response.json()["total_memories"] == 0
    assert monitoring_stats_response.status_code == 200
    assert monitoring_stats_response.json()["total_requests"] == 3
    assert fake_client.calls[-1]["service_name"] == ServiceNames.MONITORING_SERVICE
    assert fake_client.calls[-1]["path"] == "/api/metrics"


def test_a2a_compatibility_routes_adapt_multi_agent_responses(api_client, fake_client):
    agents_response = api_client.get("/api/a2a/agents")
    chat_response = api_client.post("/api/a2a/chat", json={"message": "billing help"})

    assert agents_response.status_code == 200
    assert agents_response.json()["agents"][0]["name"] == "billing_advisor"
    assert agents_response.json()["agents"][0]["connected"] is True
    assert chat_response.status_code == 200
    assert chat_response.json()["response_text"] == "Billing answer"
    assert chat_response.json()["agent"] == "billing-advisor"
    assert fake_client.calls[-1]["service_name"] == ServiceNames.MULTI_AGENT_SERVICE
    assert fake_client.calls[-1]["path"] == "/api/query"


def test_system_and_llm_routes_return_frontend_shapes(api_client):
    system_response = api_client.get("/api/system/info")
    providers_response = api_client.get("/api/llm/providers")
    llm_health_response = api_client.get("/api/llm/health")

    assert system_response.status_code == 200
    assert system_response.json()["app_name"] == "Intelligent Customer Service"
    assert providers_response.status_code == 200
    assert providers_response.json()[0]["id"] == "ollama"
    assert llm_health_response.status_code == 200
    assert llm_health_response.json()["status"] == "healthy"
