# Data Map

## Infrastructure Persistence

Docker infrastructure data is stored in named volumes declared by `docker-compose.infra.yml`:

- `nacos-data`, `nacos-logs`
- `redis-data`
- `elasticsearch-data`, `elasticsearch-logs`
- `milvus-data`
- `postgres-data`
- `prometheus-data`
- `grafana-data`, `grafana-provisioning`

## Configuration

- Prometheus configuration: `infra/prometheus/prometheus.yml`
- Prometheus scrape target: `monitoring-service:8004/metrics`
- Git ignore policy: `.gitignore` excludes real `.env` files, logs, dependency folders, generated build output, SQLite databases, and local memory-store data while keeping `.env.example` templates.
- Frontend lint tooling: `frontend/eslint.config.js`, `frontend/package.json`, and `frontend/package-lock.json`.
- API Gateway test tooling: `services/api_gateway/requirements.txt` includes `pytest` for Gateway route tests.
- Local smoke-test scripts: `scripts/dev-smoke.ps1` and `scripts/test-api-gateway.ps1`.
- Resume metrics scripts: `scripts/evaluate-resume-metrics.ps1` and `scripts/benchmark-resume-metrics.ps1`.
- Resume synthetic knowledge base: `services/rag_service/data/knowledge_base/new_energy_customer_service_knowledge.md` now contains e-commerce after-sales knowledge rows across order fulfillment, refund, quality, payment, complaint, and operations categories.
- Resume evaluation set: `services/rag_service/data/evaluation/new_energy_eval_set.jsonl` contains 80 labeled e-commerce after-sales questions with expected document ids, categories, and keywords.
- Resume metric outputs: `services/rag_service/data/evaluation/resume_eval_metrics.json` and `services/rag_service/data/evaluation/resume_benchmark_metrics.json`.
- Latest offline resume evaluation metrics: Top-1 88.75%, Top-3 97.5%, Recall@5 100%, routing accuracy 93.75%, keyword coverage@5 99.58%.
- Latest offline local retrieval benchmark: 200 requests, 100% success rate, 7.66 qps, P95 138.1198 ms, P99 147.7924 ms.
- README service examples use the API Gateway compatibility routes and verified local Docker ports.
- Frontend lint rules use TypeScript ESLint recommended checks, React Hooks rules, and React Refresh component export guidance.
- Frontend service status list: `frontend/src/services/api.ts`
- Frontend service health normalization maps backend `degraded` status to the UI warning state.
- Frontend streaming chat parser: `frontend/src/hooks/useAgentChat.ts` accepts `content` deltas, `message` snapshots, and streaming `error` payloads from Gateway chat endpoints.
- API Gateway frontend compatibility routes: `services/api_gateway/app.py`
- API Gateway frontend compatibility tests: `services/api_gateway/tests/test_compat_routes.py`
- API Gateway frontend compatibility routes include Memory, MCP, single-agent, multi-agent/A2A, monitoring, LLM config, and RAG facade endpoints.
- API Gateway in-process LLM configuration state: `app.state.llm_config` in `services/api_gateway/app.py`
- Default local LLM model: `qwen2.5:7b` is set in `docker-compose.services.yml`, `docker-compose.agents.yml`, and `services/common/config.py`; runtime `LLM_MODEL` still takes precedence.
- API Gateway RAG compatibility routes forward `/api/rag/*` to the RAG service's native `/api/*` endpoints.
- API Gateway RAG health compatibility route: `/api/rag/health` forwards to the RAG service's native `/health` endpoint.
- Single Agent RAG integration: `services/single_agent_service/service.py` creates a `RAGServiceClient`, and `services/single_agent_service/agent/nodes.py` retrieves context whenever RAG is enabled and prompts the LLM to prioritize retrieved knowledge-base details.
- Single Agent Docker RAG URL: `docker-compose.services.yml` sets `SERVICE_URL_RAG_SERVICE=http://rag-service:8002` for the single-agent container.
- API Gateway Memory compatibility routes forward `/api/memory/*` to the Memory service's native `/api/*` endpoints.
- API Gateway MCP compatibility routes map frontend `/api/mcp/*` calls to the MCP service's native `/api/tools/*` endpoints.
- API Gateway A2A compatibility routes map frontend `/api/a2a/*` calls to the Multi-Agent service's native `/api/query` and `/api/agents` endpoints.
- API Gateway static service URL overrides: `docker-compose.services.yml` and `services/common/service_client.py`
- Memory service Docker image: `services/memory_service/Dockerfile`; dependencies: `services/memory_service/requirements.txt`.
- Memory service container persistence: `memory-data` volume mounted at `/app/data/memory_store` in `docker-compose.services.yml`.
- Memory-specific environment values are exposed through `ServiceConfig.extra` in `services/common/config.py`.
- RAG Milvus connection: `docker-compose.services.yml` sets `MILVUS_HOST=milvus` and `MILVUS_PORT=19530`; `services/rag_service/requirements.txt` installs `pymilvus`.
- RAG short-text fallback chunking: `services/rag_service/index/document_processor.py`
- RAG index writes use `services/rag_service/index/index_manager.py` to send document records to `services/rag_service/storage/milvus_client.py`.
- RAG trustworthy answer metadata: `services/rag_service/service.py` adds `confidence`, `evidence_summary`, `should_escalate`, and `answer_policy` to retrieval results.
- RAG evidence source resolution prefers document metadata keys `source`, `title`, `document_id`, `file_name`, and `knowledge_base_id`, falling back to retriever source or document id.
- Single-agent RAG evidence state: `services/single_agent_service/agent/state.py` stores structured source, score, excerpt, confidence, answer policy, and escalation state.
- Single-agent RAG fallback answer data: `services/single_agent_service/agent/nodes.py` uses retrieved evidence excerpts plus `ORDER-*` and `REFUND-*` identifiers from the user message when the configured LLM endpoint is unavailable.
- Single-agent RAG prompt-safety data: `services/single_agent_service/agent/nodes.py` keeps internal retrieval context out of user messages, detects prompt-fragment leakage, and falls back to a deterministic after-sales answer for low-confidence evidence.
- Frontend evidence display data: `frontend/src/components/ChatMessage.tsx` renders source cards with score and excerpt, plus confidence and escalation badges.
- Frontend stable demo prompt data: `frontend/src/App.tsx` defines single-agent and multi-agent after-sales prompts that reference `ORDER-DELAYED-001`, `REFUND-DISPUTE-001`, `SKU-QUALITY-001`, and `TICKET-AFTERSALE-001`.
- Frontend normal RAG chat uses non-streaming full responses from `frontend/src/App.tsx` so `evidence`, `rag_confidence`, `rag_answer_policy`, and `rag_should_escalate` can render in source cards.
- Frontend multi-agent routing display data: `frontend/src/hooks/useMultiAgentChat.ts` maps `routing_info.intent_labels`, `routing_info.task_plan`, `routing_info.evidence_hints`, `routing_info.confidence`, and `routing_info.requires_coordination` into message fields.
- Frontend multi-agent message cards: `frontend/src/components/ChatMessage.tsx` renders problem triage, collaboration task, and evidence hint cards from those routing fields.
- Frontend workbench chrome: `frontend/src/App.tsx`, `frontend/src/components/AgentPanel.tsx`, and `frontend/src/components/MultiAgentPanel.tsx` define the compact after-sales header, Agent controls, and multi-agent collaboration controls.
- Agent Docker Compose configuration: `docker-compose.agents.yml`
- Specialized agent Dockerfiles and shared code: `services/agents_service/*/Dockerfile`, `services/agents_service/common`
- A2A agent response event construction: `services/agents_service/common/base_executor.py`
- Specialized agent LLM fallback behavior: `services/agents_service/common/base_executor.py` returns formatted local tool context when the configured LLM endpoint is unavailable.
- Multi-agent default registry: `services/multi_agent_service/service.py`
- Multi-agent display-name mapping: `services/multi_agent_service/service.py` and `services/multi_agent_service/routing/routing_agent.py` translate internal agent IDs to customer-facing e-commerce roles for summaries, task plans, and API response metadata.
- Multi-agent agent health checks use the A2A `/.well-known/agent-card.json` endpoint.
- Multi-agent task submission URL and request-shape construction live in `services/multi_agent_service/a2a/client.py`; task JSON-RPC calls now use the root endpoint and `message/send` or `message/stream` methods exposed by the current `A2AStarletteApplication`.
- Monitoring service Prometheus export route: `services/monitoring_service/server.py`
- Service environment examples: `services/*/.env.example`
- Local service environment files: `services/*/.env` and `services/agents_service/.env.agents` are runtime-local files and should not be committed.

## E-Commerce After-Sales Domain Data

- Product narrative domain: e-commerce after-sales customer service, covering shopper support, customer-service workflows, merchant/warehouse collaboration, logistics exceptions, and management visibility.
- Existing specialized agent data generators: `services/agents_service/common/mock_data.py`.
- Core demo records are deterministic rather than random so logistics tracking, order status, refund disputes, product quality complaints, compensation cost, and ticket forecasting can be repeated during demos.
- Stable order records include `ORDER-DELAYED-001`, `ORDER-RETURN-002`, and `ORDER-COMPLETED-003`.
- Stable refund records include `REFUND-DISPUTE-001`, `REFUND-RETURN-002`, and `REFUND-NORMAL-003` for `default_user`.
- Stable quality and ticket records include `SKU-QUALITY-001` and `TICKET-AFTERSALE-001`.
- After-sales data currently represented in mocks: order status, payment status, logistics carrier, tracking number, latest logistics event, refund amount, review status, quality issue codes, and manual escalation hints.
- Existing agent tool surfaces now present as order status lookup, refund query, issue diagnosis, analytics, quality review, compensation optimization, and ticket forecast tools under `services/agents_service/*/tools`.
- Canonical demo scenarios for the current documentation pass: logistics delay with refund dispute, refund amount explanation, product quality complaint, coupon/payment issue, weekly after-sales operations and ticket scheduling recommendation.
- Multi-agent routing evidence hints now point compound scenarios to the same stable records, for example `ORDER-DELAYED-001`, `REFUND-DISPUTE-001`, `SKU-QUALITY-001`, and `TICKET-AFTERSALE-001`.
- Routing task plans are produced in `services/multi_agent_service/routing/routing_agent.py` and returned by `services/multi_agent_service/service.py` under `routing_info.task_plan`.
- Frontend demo prompts now reuse the same stable records so the empty state, routing output, mock data, and evidence display tell one repeatable after-sales story.
- Next data-depth target: expand the e-commerce evaluation set so demo questions reliably produce high-confidence RAG evidence cards.

## Optional Heavy Dependencies

- `services/rag_service/requirements.txt` omits `sentence-transformers` by default; reranking falls back to retrieval order without it.
- `services/evaluation_service/requirements.txt` omits RAGAS-related heavy dependencies by default; evaluation falls back to built-in lightweight metrics.
- `services/rag_service/requirements.txt` keeps the Elasticsearch 8.x client for the default Elasticsearch infrastructure.
- RAG reranking remains optional, while `pymilvus` is installed for Docker vector search against the local Milvus service.
- `services/agents_service/requirements.txt`, agent Dockerfiles, and agent `pyproject.toml` files pin `a2a-sdk` to `<1.0.0` because the current agent entrypoints use the 0.x server API.
