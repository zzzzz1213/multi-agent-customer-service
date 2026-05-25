# Project Brief

## Overview

Intelligent Customer Service is now positioned as an e-commerce after-sales intelligent customer-service platform. It uses a React frontend, FastAPI backend services, RAG retrieval, memory, MCP tools, and specialized A2A agents to handle order tracking, logistics delays, refund disputes, return/exchange rules, product quality complaints, compensation cost analysis, and ticket scheduling support.

## Product Focus

- Primary domain: e-commerce after-sales and customer support.
- Primary users: online shoppers, customer-service agents, merchants, warehouse/logistics operators, and operations managers.
- Core service loops: logistics delay handling, refund dispute explanation, return/exchange guidance, product quality complaint triage, payment/discount review, compensation cost analysis, ticket forecasting, and escalation recommendations.
- Demonstration principle: prefer reproducible after-sales scenarios over generic FAQ examples so RAG, memory, tools, agents, monitoring, and evaluation form one coherent business story.

## Local Run Notes

- Frontend runs on `http://localhost:3000`.
- If `3000` is already occupied locally, the frontend can be started on `http://localhost:3002` with Vite's `--port 3002 --strictPort` flags.
- `scripts/dev-smoke.ps1` starts local Docker infrastructure and services, checks Gateway compatibility endpoints, and starts or reuses the frontend dev server.
- `scripts/test-api-gateway.ps1` rebuilds or reuses the API Gateway container and runs its frontend compatibility route tests.
- Grafana is mapped to `http://localhost:3001` to avoid conflicting with the frontend.
- Infrastructure services use Docker named volumes for local persistence.
- Prometheus uses `infra/prometheus/prometheus.yml` as its local configuration file.
- RAG local reranking and full RAGAS evaluation are optional heavy features; base service images omit those dependencies for faster local startup.
- RAG vector search is enabled in Docker through `pymilvus` and the Milvus service at `milvus:19530`.
- Specialized A2A agents are built from `services/agents_service` and can be started with `docker-compose.agents.yml` after infrastructure is running.
- Agent container images pin `a2a-sdk` to the 0.x API range used by the existing agent entrypoints.
- Agent-side Nacos registration is disabled by default in Docker Compose because the local multi-agent service uses fixed Docker service URLs.
- Core service Nacos registration is disabled by default for local Docker runs; Prometheus scrapes the monitoring service's `/metrics` endpoint.
- API Gateway exposes frontend-compatible service health and conversation-list endpoints for the current Docker service set.
- API Gateway exposes frontend-compatible LLM provider/configuration endpoints for the model configuration panel.
- API Gateway exposes frontend-compatible RAG knowledge-base routes under `/api/rag/*`.
- API Gateway exposes `/api/rag/health` for the frontend RAG panel health check.
- API Gateway frontend compatibility routes have lightweight pytest coverage that runs without real backend services by using a fake service client.
- README local deployment notes now match the verified Docker ports and Gateway-compatible API paths.
- API Gateway exposes frontend-compatible Memory, MCP, single-agent, multi-agent, and monitoring routes used by the React panels.
- Frontend chat streaming accepts both `content` delta events and `message` snapshot events from Gateway SSE responses, preventing blank assistant messages during local demos.
- Single Agent Service initializes a RAG client and uses the RAG service when the frontend knowledge-base toggle is enabled, so chat responses can use retrieved knowledge-base context.
- Memory Service is part of the local services compose file and stores local memory data under a Docker named volume.
- The frontend treats backend `degraded` health as a warning state so partial dependency failures do not appear as full service outages.
- RAG indexing keeps very short non-empty texts as a single chunk so manual knowledge-base experiments can be searched.
- Resume-oriented RAG experiments include a synthetic new-energy customer-service knowledge base with 80 entries across 8 business categories and an 80-sample evaluation set.
- `scripts/evaluate-resume-metrics.ps1` generates offline retrieval and routing metrics for resume-safe reporting; the latest run produced Top-3 hit rate 97.5%, Recall@5 100%, and routing accuracy 93.75% on the local synthetic set.
- `scripts/benchmark-resume-metrics.ps1` generates an offline local retrieval benchmark; the latest 200-request run produced 100% success rate, 7.66 qps, P95 138.1198 ms, and P99 147.7924 ms.
- Local runtime files such as real `.env` files, logs, generated dependency folders, and SQLite data are ignored by default; `.env.example` files remain the shareable templates.
- Frontend linting is configured with ESLint flat config for TypeScript, React Hooks, and React Refresh, and the production build passes after lint cleanup.
- The first product-depth optimization pass refocused the project narrative from a generic intelligent customer-service platform to a new-energy charging operations assistant, with README, page map, data map, and changelog updates aligned to that story.
- The second product-depth optimization pass replaced key random agent demo data with stable charging-operation records in `services/agents_service/common/mock_data.py`, including fixed stations, sessions, bills, fault responses, device health, energy reports, optimization suggestions, and load forecasts.
- Canonical stable demo identifiers include `SESSION-INTERRUPTED-001`, `BILL-DISPUTE-001`, `CP-1024`, and `ST-SH-MH-005`.
- The third product-depth optimization pass upgraded multi-agent routing from simple keyword capability matching to charging-domain task decomposition with intent labels, task plans, evidence hints, and deterministic non-LLM aggregation summaries.
- Multi-agent tests now cover station search, charging interruption plus billing dispute, device maintenance, station operations routing, and structured aggregation output.
- The fourth product-depth optimization pass added trustworthy RAG answer metadata: retrieval confidence, evidence summaries, escalation signals, and answer policy fields now flow from the RAG service through the single-agent service to the frontend non-streaming evidence display.
- Frontend production build passes after adding RAG evidence, score, confidence, and escalation indicators to the chat message UI.
- The fifth product-depth optimization pass turns the frontend into a charging-operations demo workbench: the first screen now uses stable charging scenarios, regular RAG chat uses full responses for evidence cards, and multi-agent responses expose routing intent, task decomposition, confidence, coordination needs, and evidence hints.
- Recommended frontend demo prompts now directly reference stable records such as `SESSION-INTERRUPTED-001`, `BILL-DISPUTE-001`, `CP-1024`, `E005`, and `ST-SH-PUDONG-001` so the UI, routing logic, mock data, and RAG evidence story stay aligned.
- Multi-agent A2A task calls target the root JSON-RPC endpoint exposed by the current `A2AStarletteApplication` agents and use the current SDK `message/send` and `message/stream` methods, while health checks continue to use `/.well-known/agent-card.json`.
- Specialized charging agents now degrade gracefully when the configured LLM endpoint is unavailable by returning local tool-context results and an explicit manual-review recommendation instead of surfacing raw provider errors to users.
- Single-agent RAG chat now returns a conservative evidence-based fallback answer when retrieval succeeds but the configured LLM endpoint is unavailable, preventing empty assistant bubbles in the frontend.
- Local Docker defaults now use the installed Ollama model `qwen2.5:7b` for core services and specialized agents, while `LLM_MODEL` can still override this at runtime.
- The current domain migration pass changes the product shell from new-energy charging to e-commerce after-sales: frontend prompts, RAG knowledge, multi-agent routing, stable mock records, specialized-agent visible roles, fallback answers, and project maps now use order/refund/logistics/quality complaint scenarios.
- Canonical e-commerce demo identifiers include `ORDER-DELAYED-001`, `REFUND-DISPUTE-001`, `SKU-QUALITY-001`, and `TICKET-AFTERSALE-001`.
- Multi-agent summaries and Gateway-facing agent metadata now use customer-facing e-commerce role names such as 订单管家、退款顾问、投诉处理、质检专家、补偿顾问、排班顾问, while internal service IDs remain unchanged for compatibility.
- The frontend header and agent panels were tightened for the after-sales workbench: duplicate Agent mode badges were removed, long titles now stay on one line, and tool controls use compact operational styling.
- Single-agent RAG generation now blocks internal retrieval prompt fragments from reaching the frontend and uses a deterministic customer-service answer when evidence confidence is low.
