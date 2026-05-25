"""API Gateway FastAPI application."""

import os
import json
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request, Depends, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from services.common.config import get_service_config
from services.common.logging import setup_logging, get_logger
from services.common.fastapi_nacos import (
    NacosServiceConfig,
    NacosServiceManager,
    create_nacos_lifespan,
    get_nacos_manager,
    ServiceRegistry,
    ServiceNames,
)
from services.common.service_client import (
    ServiceClient,
    ServiceClientConfig,
    LLMServiceClient,
    RAGServiceClient,
    MCPServiceClient,
    AgentServiceClient,
    MemoryServiceClient,
    MonitoringServiceClient,
)

from .routes import chat_router, knowledge_router, tools_router, evaluation_router

logger = get_logger(__name__)


SERVICE_HEALTH_PATHS = {
    "api-gateway": None,
    "mcp-service": (ServiceNames.MCP_SERVICE, "/health"),
    "rag-service": (ServiceNames.RAG_SERVICE, "/health"),
    "evaluation-service": (ServiceNames.EVALUATION_SERVICE, "/health"),
    "monitoring-service": (ServiceNames.MONITORING_SERVICE, "/health"),
    "single-agent-service": (ServiceNames.SINGLE_AGENT_SERVICE, "/health"),
    "multi-agent-service": (ServiceNames.MULTI_AGENT_SERVICE, "/health"),
    "memory-service": (ServiceNames.MEMORY_SERVICE, "/health"),
    "llm-manager-service": (ServiceNames.LLM_MANAGER_SERVICE, "/health"),
}


def _csv_env(name: str, default: list[str]) -> list[str]:
    """Read a comma-separated environment variable."""
    value = os.getenv(name)
    if not value:
        return default
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or default


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment variable."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


async def _rag_request(request: Request, method: str, path: str, **kwargs):
    """Forward a frontend-compatible RAG request to the RAG service."""
    service_client = getattr(request.app.state, "service_client", None)
    if not service_client:
        raise HTTPException(status_code=503, detail="Service client not initialized")

    try:
        response = await service_client.request(ServiceNames.RAG_SERVICE, method, path, **kwargs)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"RAG gateway request failed for {method} {path}: {e}")
        raise HTTPException(status_code=503, detail="RAG service unavailable")


async def _service_request(request: Request, service_name: str, method: str, path: str, **kwargs):
    """Forward a JSON request to a backend service."""
    service_client = getattr(request.app.state, "service_client", None)
    if not service_client:
        raise HTTPException(status_code=503, detail="Service client not initialized")

    try:
        response = await service_client.request(service_name, method, path, **kwargs)
        response.raise_for_status()
        if response.content:
            return response.json()
        return {}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Gateway request failed for {service_name} {method} {path}: {e}")
        raise HTTPException(status_code=503, detail=f"{service_name} unavailable")


def _agent_api_name(agent_id: str) -> str:
    """Convert backend agent IDs to frontend-friendly names."""
    return agent_id.replace("-", "_")


def _default_llm_config(config):
    """Build the frontend-compatible LLM config from environment settings."""
    return {
        "provider": config.llm_provider,
        "model": config.llm_model,
        "base_url": config.llm_base_url,
        "temperature": config.llm_temperature,
        "max_tokens": config.llm_max_tokens,
        "supports_tools": config.llm_provider in {"ollama", "openai", "dashscope"},
    }


def _llm_providers(config):
    """Return the local provider catalog used by the frontend model panel."""
    ollama_models = list(dict.fromkeys([
        config.llm_model,
        "qwen2.5:7b",
        "qwen2:0.5b",
        "qwen:4b",
    ]))

    return [
        {
            "id": "ollama",
            "name": "Ollama",
            "models": ollama_models,
            "requires_api_key": False,
            "base_url": "http://localhost:11434",
        },
        {
            "id": "openai",
            "name": "OpenAI",
            "models": ["gpt-4o-mini", "gpt-4o"],
            "requires_api_key": True,
            "base_url": "https://api.openai.com/v1",
        },
        {
            "id": "dashscope",
            "name": "DashScope",
            "models": ["qwen-plus", "qwen-turbo", "qwen-max"],
            "requires_api_key": True,
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        },
    ]


async def on_startup(app: FastAPI):
    """Application startup handler."""
    config = app.state.config

    # Setup logging
    setup_logging(
        service_name="api-gateway",
        level=config.log_level,
        log_format=config.log_format,
        log_to_console=config.log_to_console,
        log_to_file=config.log_to_file,
        log_dir=config.log_dir,
    )

    logger.info("Starting API Gateway...")

    # Initialize ServiceRegistry for inter-service calls
    if hasattr(app.state, "nacos"):
        ServiceRegistry.initialize(app.state.nacos)

    # Initialize unified service client
    service_client_config = ServiceClientConfig(
        nacos_server_addresses=config.nacos_server_addresses,
        nacos_namespace=config.nacos_namespace,
        nacos_group=config.nacos_group,
        nacos_username=config.nacos_username or None,
        nacos_password=config.nacos_password or None,
    )

    # Initialize HTTP clients using new ServiceClient
    try:
        app.state.service_client = ServiceClient(service_client_config)
        await app.state.service_client.initialize()

        # Create typed service clients
        app.state.llm_client = LLMServiceClient(app.state.service_client)
        app.state.rag_client = RAGServiceClient(app.state.service_client)
        app.state.mcp_client = MCPServiceClient(app.state.service_client)
        app.state.single_agent_client = AgentServiceClient(app.state.service_client, multi_agent=False)
        app.state.multi_agent_client = AgentServiceClient(app.state.service_client, multi_agent=True)
        app.state.memory_client = MemoryServiceClient(app.state.service_client)
        app.state.monitoring_client = MonitoringServiceClient(app.state.service_client)

        logger.info("Service clients initialized")

    except Exception as e:
        logger.error(f"Failed to initialize service clients: {e}")

    logger.info("API Gateway started")


async def on_shutdown(app: FastAPI):
    """Application shutdown handler."""
    logger.info("Shutting down API Gateway...")

    # Close service client
    if hasattr(app.state, "service_client") and app.state.service_client:
        await app.state.service_client.close()

    logger.info("API Gateway stopped")


def create_app(config=None) -> FastAPI:
    """
    Create FastAPI application.

    Args:
        config: Service configuration

    Returns:
        FastAPI application
    """
    if config is None:
        config = get_service_config("api-gateway")

    # Create Nacos service config for API Gateway
    nacos_config = NacosServiceConfig.from_service_config(config)
    nacos_config.tags = ["gateway", "api", "entry"]
    nacos_config.metadata = {"version": "1.0.0"}

    app = FastAPI(
        title="Intelligent Customer Service API",
        description="Unified API Gateway for microservices",
        version="1.0.0",
        lifespan=create_nacos_lifespan(
            nacos_config,
            additional_startup=on_startup,
            additional_shutdown=on_shutdown,
        ),
    )

    # Store config in app state
    app.state.config = config
    app.state.llm_config = _default_llm_config(config)

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_csv_env("CORS_ORIGINS", ["http://localhost:3000", "http://127.0.0.1:3000"]),
        allow_credentials=_env_bool("CORS_ALLOW_CREDENTIALS", True),
        allow_methods=_csv_env("CORS_ALLOW_METHODS", ["*"]),
        allow_headers=_csv_env("CORS_ALLOW_HEADERS", ["*"]),
    )

    # Include routers
    app.include_router(chat_router)
    app.include_router(knowledge_router)
    app.include_router(tools_router)
    app.include_router(evaluation_router)

    # Health check endpoint
    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        return {
            "status": "healthy",
            "service": "api-gateway",
        }

    # Service status endpoint
    @app.get("/status")
    async def service_status(request: Request):
        """Get status of all services."""
        status = {
            "api_gateway": "healthy",
            "services": {},
        }

        # Check each service using the service client
        service_names = [
            (ServiceNames.MCP_SERVICE, "mcp"),
            (ServiceNames.RAG_SERVICE, "rag"),
            (ServiceNames.SINGLE_AGENT_SERVICE, "single_agent"),
            (ServiceNames.MULTI_AGENT_SERVICE, "multi_agent"),
            (ServiceNames.EVALUATION_SERVICE, "evaluation"),
            (ServiceNames.MONITORING_SERVICE, "monitoring"),
            (ServiceNames.LLM_MANAGER_SERVICE, "llm_manager"),
        ]

        service_client = getattr(request.app.state, "service_client", None)
        if service_client:
            for service_name, display_name in service_names:
                try:
                    response = await service_client.get(service_name, "/health")
                    if response.status_code == 200:
                        health = response.json()
                        status["services"][display_name] = health.get("status", "available")
                    else:
                        status["services"][display_name] = "unhealthy"
                except Exception:
                    status["services"][display_name] = "unavailable"
        else:
            for _, display_name in service_names:
                status["services"][display_name] = "client_not_initialized"

        return status

    # Service discovery endpoint
    @app.get("/api/services/{service_name}")
    async def discover_service(
        service_name: str,
        nacos: NacosServiceManager = Depends(get_nacos_manager),
    ):
        """Discover instances of a service."""
        try:
            instances = await nacos.discover(service_name)
            return {
                "service": service_name,
                "instances": [
                    {
                        "id": inst.service_id,
                        "address": inst.address,
                        "port": inst.port,
                        "healthy": inst.healthy,
                        "weight": inst.weight,
                    }
                    for inst in instances
                ],
                "count": len(instances),
            }
        except Exception as e:
            logger.error(f"Service discovery failed: {e}")
            return {"service": service_name, "instances": [], "count": 0, "error": str(e)}

    @app.get("/api/services/{service_name}/health")
    async def service_health(service_name: str, request: Request):
        """Check a service health through the gateway."""
        if service_name == "api-gateway":
            return {
                "status": "healthy",
                "service": "api-gateway",
                "message": "API Gateway is running",
            }

        target = SERVICE_HEALTH_PATHS.get(service_name)
        if not target:
            raise HTTPException(status_code=404, detail=f"Unknown service: {service_name}")

        service_id, path = target
        service_client = getattr(request.app.state, "service_client", None)
        if not service_client:
            raise HTTPException(status_code=503, detail="Service client not initialized")

        try:
            response = await service_client.get(service_id, path)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Health check failed for {service_name}: {e}")
            raise HTTPException(status_code=503, detail=f"Service unreachable: {service_name}")

    @app.get("/api/memory/conversations")
    async def list_memory_conversations(request: Request, page: int = 1, page_size: int = 20):
        """Compatibility endpoint for the frontend conversation list."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "GET",
            "/api/conversations",
            params={"page": page, "page_size": page_size},
        )

    @app.post("/api/memory/conversations")
    async def create_memory_conversation(request: Request):
        """Compatibility endpoint for creating a frontend conversation."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "POST",
            "/api/conversations",
            json=await request.json(),
        )

    @app.get("/api/memory/conversations/{conversation_id}")
    async def get_memory_conversation(request: Request, conversation_id: str):
        """Compatibility endpoint for conversation details."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "GET",
            f"/api/conversations/{conversation_id}",
        )

    @app.post("/api/memory/conversations/{conversation_id}/messages")
    async def add_memory_message(request: Request, conversation_id: str):
        """Compatibility endpoint for appending a message."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "POST",
            f"/api/conversations/{conversation_id}/messages",
            json=await request.json(),
        )

    @app.get("/api/memory/conversations/{conversation_id}/context")
    async def get_memory_context(request: Request, conversation_id: str, max_messages: int = 10):
        """Compatibility endpoint for LLM context."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "GET",
            f"/api/conversations/{conversation_id}/context",
            params={"max_messages": max_messages},
        )

    @app.post("/api/memory/conversations/{conversation_id}/summarize")
    async def summarize_memory_conversation(request: Request, conversation_id: str, force: bool = False):
        """Compatibility endpoint for summarizing a conversation."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "POST",
            f"/api/conversations/{conversation_id}/summarize",
            params={"force": force},
        )

    @app.delete("/api/memory/conversations/{conversation_id}")
    async def delete_memory_conversation(request: Request, conversation_id: str):
        """Compatibility endpoint for deleting a conversation."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "DELETE",
            f"/api/conversations/{conversation_id}",
        )

    @app.post("/api/memory/conversations/{conversation_id}/clear")
    async def clear_memory_conversation(request: Request, conversation_id: str):
        """Compatibility endpoint for clearing a conversation."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "POST",
            f"/api/conversations/{conversation_id}/clear",
        )

    @app.put("/api/memory/users/{user_id}/preferences/{key}")
    async def set_memory_preference(request: Request, user_id: str, key: str):
        """Compatibility endpoint for setting a user preference."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "PUT",
            f"/api/users/{user_id}/preferences/{key}",
            json=await request.json(),
        )

    @app.get("/api/memory/users/{user_id}/preferences/{key}")
    async def get_memory_preference(request: Request, user_id: str, key: str):
        """Compatibility endpoint for reading a user preference."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "GET",
            f"/api/users/{user_id}/preferences/{key}",
        )

    @app.get("/api/memory/users/{user_id}/preferences")
    async def get_memory_preferences(request: Request, user_id: str):
        """Compatibility endpoint for listing user preferences."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "GET",
            f"/api/users/{user_id}/preferences",
        )

    @app.get("/api/memory/users/{user_id}/context")
    async def get_memory_user_context(request: Request, user_id: str):
        """Compatibility endpoint for user context."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "GET",
            f"/api/users/{user_id}/context",
        )

    @app.post("/api/memory/entities")
    async def store_memory_entity(request: Request):
        """Compatibility endpoint for storing an entity."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "POST",
            "/api/entities",
            json=await request.json(),
        )

    @app.get("/api/memory/entities")
    async def search_memory_entities(
        request: Request,
        query: Optional[str] = None,
        entity_type: Optional[str] = None,
        limit: int = 10,
    ):
        """Compatibility endpoint for searching entities."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "GET",
            "/api/entities",
            params={"query": query, "entity_type": entity_type, "limit": limit},
        )

    @app.get("/api/memory/entities/{entity_type}/{entity_id}")
    async def get_memory_entity(request: Request, entity_type: str, entity_id: str):
        """Compatibility endpoint for reading an entity."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "GET",
            f"/api/entities/{entity_type}/{entity_id}",
        )

    @app.post("/api/memory/knowledge")
    async def store_memory_knowledge(request: Request):
        """Compatibility endpoint for storing long-term knowledge."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "POST",
            "/api/knowledge",
            json=await request.json(),
        )

    @app.get("/api/memory/knowledge")
    async def search_memory_knowledge(
        request: Request,
        query: str,
        tags: Optional[str] = None,
        limit: int = 10,
    ):
        """Compatibility endpoint for searching long-term knowledge."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "GET",
            "/api/knowledge",
            params={"query": query, "tags": tags, "limit": limit},
        )

    @app.put("/api/memory/sessions/{session_id}/data/{key}")
    async def set_memory_session_data(request: Request, session_id: str, key: str):
        """Compatibility endpoint for session data."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "PUT",
            f"/api/sessions/{session_id}/data/{key}",
            json=await request.json(),
        )

    @app.get("/api/memory/sessions/{session_id}/data/{key}")
    async def get_memory_session_data(request: Request, session_id: str, key: str):
        """Compatibility endpoint for session data lookup."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "GET",
            f"/api/sessions/{session_id}/data/{key}",
        )

    @app.get("/api/memory/stats")
    async def get_memory_stats(request: Request):
        """Compatibility endpoint for memory statistics."""
        return await _service_request(
            request,
            ServiceNames.MEMORY_SERVICE,
            "GET",
            "/api/stats",
        )

    @app.post("/api/rag/retrieve")
    async def rag_retrieve(request: Request):
        """Compatibility endpoint for frontend RAG retrieval."""
        return await _rag_request(request, "POST", "/api/retrieve", json=await request.json())

    @app.post("/api/rag/documents")
    async def rag_index_document(request: Request):
        """Compatibility endpoint for adding text to the knowledge base."""
        return await _rag_request(request, "POST", "/api/documents", json=await request.json())

    @app.post("/api/rag/documents/upload")
    async def rag_upload_document(
        request: Request,
        file: UploadFile = File(...),
        knowledge_base_id: Optional[str] = Form(None),
    ):
        """Compatibility endpoint for uploading knowledge base files."""
        try:
            content = (await file.read()).decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="File must be UTF-8 text")

        payload = {
            "content": content,
            "knowledge_base_id": knowledge_base_id,
            "metadata": {"filename": file.filename or ""},
            "source": file.filename,
        }
        return await _rag_request(request, "POST", "/api/documents", json=payload)

    @app.get("/api/rag/documents")
    async def rag_list_documents(
        request: Request,
        knowledge_base_id: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ):
        """Compatibility endpoint for listing RAG documents."""
        params = {
            "page": page,
            "page_size": page_size,
        }
        if knowledge_base_id:
            params["knowledge_base_id"] = knowledge_base_id
        return await _rag_request(request, "GET", "/api/documents", params=params)

    @app.delete("/api/rag/documents/{document_id}")
    async def rag_delete_document(
        request: Request,
        document_id: str,
        knowledge_base_id: Optional[str] = None,
    ):
        """Compatibility endpoint for deleting RAG documents."""
        params = {}
        if knowledge_base_id:
            params["knowledge_base_id"] = knowledge_base_id
        return await _rag_request(request, "DELETE", f"/api/documents/{document_id}", params=params)

    @app.get("/api/rag/stats")
    async def rag_stats(request: Request, knowledge_base_id: Optional[str] = None):
        """Compatibility endpoint for RAG statistics."""
        params = {}
        if knowledge_base_id:
            params["knowledge_base_id"] = knowledge_base_id
        return await _rag_request(request, "GET", "/api/stats", params=params)

    @app.get("/api/rag/health")
    async def rag_health(request: Request):
        """Compatibility health endpoint for the RAG panel."""
        return await _service_request(request, ServiceNames.RAG_SERVICE, "GET", "/health")

    @app.get("/api/llm/providers")
    async def list_llm_providers(request: Request):
        """Compatibility endpoint for frontend model provider options."""
        return _llm_providers(request.app.state.config)

    @app.get("/api/llm/config")
    async def get_llm_config(request: Request):
        """Get the current frontend LLM configuration."""
        return request.app.state.llm_config

    @app.post("/api/llm/config")
    async def update_llm_config(request: Request):
        """Update the in-process frontend LLM configuration."""
        body = await request.json()
        providers = {provider["id"]: provider for provider in _llm_providers(request.app.state.config)}
        provider_id = body.get("provider")
        model = body.get("model")

        if provider_id not in providers:
            raise HTTPException(status_code=400, detail="Unknown LLM provider")
        if not model:
            raise HTTPException(status_code=400, detail="Model is required")

        provider = providers[provider_id]
        request.app.state.llm_config = {
            "provider": provider_id,
            "model": model,
            "base_url": body.get("base_url") or provider["base_url"],
            "temperature": body.get("temperature", request.app.state.config.llm_temperature),
            "max_tokens": body.get("max_tokens", request.app.state.config.llm_max_tokens),
            "supports_tools": provider_id in {"ollama", "openai", "dashscope"},
        }
        return request.app.state.llm_config

    @app.post("/api/llm/config/test")
    async def test_llm_config(request: Request):
        """Validate frontend LLM configuration without sending secrets externally."""
        body = await request.json()
        providers = {provider["id"]: provider for provider in _llm_providers(request.app.state.config)}
        provider_id = body.get("provider")

        if provider_id not in providers:
            return {"success": False, "error": "Unknown LLM provider"}
        if not body.get("model"):
            return {"success": False, "error": "Model is required"}
        if providers[provider_id]["requires_api_key"] and not body.get("api_key"):
            return {"success": False, "error": "API Key is required for this provider"}

        return {"success": True}

    @app.get("/api/llm/health")
    async def llm_health(request: Request):
        """Compatibility health endpoint for the model configuration panel."""
        current = request.app.state.llm_config
        return {
            "status": "healthy",
            "service": "llm-config",
            "message": f"{current['provider']} / {current['model']} configured",
            "details": current,
        }

    @app.get("/api/system/info")
    async def system_info(request: Request):
        """Frontend-compatible system info endpoint."""
        current = request.app.state.llm_config
        return {
            "app_name": "Intelligent Customer Service",
            "version": request.app.version,
            "llm_info": {
                "provider": current["provider"],
                "model": current["model"],
                "temperature": current["temperature"],
            },
            "status": "healthy",
        }

    @app.get("/api/mcp/health")
    async def mcp_health(request: Request):
        """Compatibility health endpoint for the MCP panel."""
        return await _service_request(request, ServiceNames.MCP_SERVICE, "GET", "/health")

    @app.get("/api/mcp/tools")
    async def list_mcp_tools(
        request: Request,
        tags: Optional[str] = None,
        name_pattern: Optional[str] = None,
    ):
        """Compatibility endpoint for listing MCP tools."""
        params = {}
        if tags:
            params["tags"] = tags
        if name_pattern:
            params["name_pattern"] = name_pattern
        return await _service_request(
            request,
            ServiceNames.MCP_SERVICE,
            "GET",
            "/api/tools",
            params=params,
        )

    @app.get("/api/mcp/tools/{tool_name}")
    async def get_mcp_tool(request: Request, tool_name: str):
        """Compatibility endpoint for tool schema lookup."""
        return await _service_request(
            request,
            ServiceNames.MCP_SERVICE,
            "GET",
            f"/api/tools/{tool_name}/schema",
        )

    @app.post("/api/mcp/tools/{tool_name}/execute")
    async def execute_mcp_tool(request: Request, tool_name: str):
        """Compatibility endpoint for tool execution."""
        body = await request.json()
        return await _service_request(
            request,
            ServiceNames.MCP_SERVICE,
            "POST",
            "/api/tools/execute",
            json={
                "tool_name": tool_name,
                "arguments": body.get("arguments", {}),
                "timeout_seconds": body.get("timeout_seconds"),
            },
        )

    @app.get("/api/agent/health")
    async def agent_health(request: Request):
        """Compatibility health endpoint for the single-agent panel."""
        return await _service_request(request, ServiceNames.SINGLE_AGENT_SERVICE, "GET", "/health")

    @app.post("/api/agent/chat")
    async def agent_chat(request: Request):
        """Compatibility endpoint for single-agent chat."""
        return await _service_request(
            request,
            ServiceNames.SINGLE_AGENT_SERVICE,
            "POST",
            "/api/chat",
            json=await request.json(),
        )

    @app.post("/api/agent/chat/stream")
    async def agent_stream_chat(request: Request):
        """Compatibility SSE endpoint for single-agent streaming."""
        body = await request.json()
        client = getattr(request.app.state, "single_agent_client", None)
        if not client:
            raise HTTPException(status_code=503, detail="Agent service unavailable")

        async def generate():
            try:
                config = body.get("config") or {}
                async for response in client.stream_chat(
                    message=body.get("message", ""),
                    conversation_id=body.get("conversation_id"),
                    enable_tools=config.get("enable_tools", True),
                    enable_rag=config.get("enable_rag", True),
                    knowledge_base_id=config.get("knowledge_base_id"),
                ):
                    yield f"data: {json.dumps(response)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as e:
                logger.error(f"Agent stream failed: {e}")
                yield f"data: {json.dumps({'type': 'error', 'content': 'Agent stream failed'})}\n\n"

        from fastapi.responses import StreamingResponse

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    @app.get("/api/a2a/health")
    async def a2a_health(request: Request):
        """Compatibility health endpoint for the multi-agent panel."""
        health = await _service_request(request, ServiceNames.MULTI_AGENT_SERVICE, "GET", "/health")
        online = health.get("online_agents", 0)
        total = health.get("total_agents", 0)
        return {
            "status": health.get("status", "unknown"),
            "initialized": True,
            "connected_agents": [],
            "total_agents": total,
            "message": f"{online}/{total} agents online",
        }

    @app.get("/api/a2a/agents")
    async def a2a_agents(request: Request):
        """Compatibility endpoint for listing A2A agents."""
        result = await _service_request(request, ServiceNames.MULTI_AGENT_SERVICE, "GET", "/api/agents")
        agents = []
        for agent in result.get("agents", []):
            agent_id = agent.get("id", "")
            name = _agent_api_name(agent_id or agent.get("name", ""))
            capabilities = agent.get("capabilities", [])
            status = agent.get("status", "unknown")
            agents.append({
                "name": name,
                "description": agent.get("description", ""),
                "url": agent.get("endpoint"),
                "domain": "aftersales",
                "skills": capabilities,
                "connected": status == "online",
            })
        return {"agents": agents, "total": result.get("total", len(agents))}

    async def _a2a_chat_payload(request: Request, body: dict):
        result = await _service_request(
            request,
            ServiceNames.MULTI_AGENT_SERVICE,
            "POST",
            "/api/query",
            json={
                "message": body.get("message", ""),
                "conversation_id": body.get("conversation_id"),
                "session_id": body.get("conversation_id"),
            },
        )
        message = result.get("message", "")
        sources = result.get("sources", [])
        return {
            "status": "success",
            "mode": body.get("mode", "auto"),
            "response_text": message,
            "response": message,
            "agent": sources[0] if sources else None,
            "domain": None,
            "results": {
                agent: {"response_text": message}
                for agent in (body.get("agent_names") or body.get("agents") or sources or ["auto"])
            },
            "steps": [
                {"step": idx + 1, "agent": agent, "result": message}
                for idx, agent in enumerate(body.get("agent_chain") or body.get("agents") or [])
            ],
            "final_result": message,
        }

    @app.post("/api/a2a/chat")
    async def a2a_chat(request: Request):
        """Compatibility endpoint for automatic A2A chat."""
        return await _a2a_chat_payload(request, await request.json())

    @app.post("/api/a2a/chat/parallel")
    async def a2a_parallel_chat(request: Request):
        """Compatibility endpoint for parallel A2A chat."""
        body = await request.json()
        body["mode"] = "parallel"
        body["agents"] = body.get("agent_names", body.get("agents", []))
        return await _a2a_chat_payload(request, body)

    @app.post("/api/a2a/chat/sequential")
    async def a2a_sequential_chat(request: Request):
        """Compatibility endpoint for sequential A2A chat."""
        body = await request.json()
        body["mode"] = "sequential"
        body["agents"] = body.get("agent_chain", body.get("agents", []))
        return await _a2a_chat_payload(request, body)

    @app.post("/api/a2a/chat/stream")
    async def a2a_stream_chat(request: Request):
        """Compatibility SSE endpoint for A2A chat."""
        result = await _a2a_chat_payload(request, await request.json())

        async def generate():
            yield f"data: {json.dumps({'type': 'response', 'content': result.get('response_text', '')})}\n\n"
            yield "data: [DONE]\n\n"

        from fastapi.responses import StreamingResponse

        return StreamingResponse(generate(), media_type="text/event-stream")

    @app.get("/api/monitoring/health")
    async def monitoring_health(request: Request):
        """Compatibility health endpoint for monitoring."""
        return await _service_request(request, ServiceNames.MONITORING_SERVICE, "GET", "/health")

    @app.get("/api/monitoring/stats")
    async def monitoring_stats(request: Request):
        """Compatibility endpoint for monitoring overview cards."""
        try:
            metrics = await _service_request(request, ServiceNames.MONITORING_SERVICE, "GET", "/api/metrics")
        except HTTPException:
            metrics = {}
        counters = metrics.get("counters", {}) if isinstance(metrics, dict) else {}
        requests_total = sum(
            sum(bucket.values()) if isinstance(bucket, dict) else 0
            for name, bucket in counters.items()
            if "request" in name
        )
        return {
            "total_requests": int(requests_total),
            "avg_latency_ms": 0,
            "error_rate": 0,
            "active_conversations": 0,
            "requests_per_minute": 0,
        }

    @app.get("/api/monitoring/metrics")
    async def monitoring_metrics(
        request: Request,
        names: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ):
        """Compatibility endpoint for metric listing."""
        params = {}
        if names:
            params["metric_name"] = names.split(",")[0]
        if start_time:
            params["start_time"] = start_time
        if end_time:
            params["end_time"] = end_time

        result = await _service_request(
            request,
            ServiceNames.MONITORING_SERVICE,
            "GET",
            "/api/metrics",
            params=params,
        )
        if "metrics" in result:
            return result

        metrics = []
        for group_name in ("counters", "gauges"):
            for metric_name, buckets in result.get(group_name, {}).items():
                if isinstance(buckets, dict):
                    for _, value in buckets.items():
                        metrics.append({
                            "name": metric_name,
                            "value": value,
                            "timestamp": "",
                            "labels": {},
                        })
        return {"metrics": metrics}

    @app.post("/api/monitoring/metrics")
    async def record_monitoring_metric(request: Request):
        """Compatibility endpoint for recording one metric."""
        body = await request.json()
        return await _service_request(
            request,
            ServiceNames.MONITORING_SERVICE,
            "POST",
            "/api/metrics",
            json={"metrics": [body]},
        )

    @app.get("/api/monitoring/traces")
    async def monitoring_traces():
        """Compatibility endpoint for trace listing."""
        return {"traces": []}

    # Error handlers
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """Global exception handler."""
        logger.error(f"Unhandled exception: {exc}")
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "detail": str(exc)},
        )

    return app


# For running with uvicorn directly
app = create_app()
