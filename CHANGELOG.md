# Changelog

## 2026-05-22

- Switched the default local Ollama model back to the newly installed `qwen2.5:7b` across Compose, shared config, Gateway model options, and README examples.
- Hardened single-agent RAG generation so internal retrieval prompt fragments such as `Knowledge base context`, `Retrieval confidence`, and `Answer policy` cannot be returned as customer-facing answers.
- Polished the frontend workbench chrome by removing duplicate `LangGraph`/`ReAct` badges, preventing the active conversation title from wrapping vertically, and aligning the Agent and multi-agent panels with compact e-commerce after-sales styling.
- Localized multi-agent response summaries, task plans, selected-agent metadata, and agent response metadata to customer-facing e-commerce roles such as 订单管家、退款顾问、投诉处理、质检专家、补偿顾问, and 排班顾问.
- Updated the Gateway A2A agent facade to report the current after-sales domain and removed unavailable `qwen2.5` Ollama candidates from the frontend model provider list.

## 2026-05-20

- Migrated the current product storyline from new-energy charging operations to e-commerce after-sales customer service.
- Updated frontend demo prompts, workbench titles, multi-agent panel labels, chat evidence warnings, and visible role names to order lookup, logistics tracking, refund review, quality evidence, complaint handling, compensation, and ticket scheduling.
- Replaced the local RAG seed knowledge base with e-commerce after-sales rules for logistics delays, refund timing, return/exchange, product quality, payment/discount issues, complaint escalation, and operations analytics.
- Reworked stable mock records around `ORDER-DELAYED-001`, `REFUND-DISPUTE-001`, `SKU-QUALITY-001`, and `TICKET-AFTERSALE-001`.
- Updated multi-agent routing rules and tests for logistics delay plus refund dispute, logistics tracking, product quality complaint, and after-sales operations scenarios.
- Updated single-agent and specialized-agent fallback wording so unavailable LLM endpoints return e-commerce after-sales guidance instead of charging-domain guidance.
- Changed the local Docker default Ollama model from `qwen2.5:7b` to the installed `qwen2:0.5b` model across core services, specialized agents, shared config, and README examples.
- Fixed multi-agent task submission to call the root A2A JSON-RPC endpoint exposed by specialized `A2AStarletteApplication` agents instead of the non-existent `/a2a` path.
- Updated multi-agent task submission from legacy `tasks/send` and `tasks/sendSubscribe` methods to the current A2A SDK `message/send` and `message/stream` request shape.
- Added a regression test for A2A client agent task URL construction.
- Added a local-demo fallback in specialized agents so unavailable LLM endpoints return formatted tool data and manual-review guidance instead of raw provider errors.
- Added a single-agent RAG fallback response so successful retrieval still produces a customer-facing answer when the configured LLM endpoint is unavailable.
- Turned the frontend first screen into a new-energy charging operations customer-service workbench with stable demo prompts for interrupted charging, billing disputes, fault codes, device health, station load, and nearby charging search.
- Switched normal non-agent chat sends to full responses so RAG evidence, confidence, answer policy, and escalation cards are visible during frontend demos.
- Added frontend A2A routing metadata types and mapped multi-agent `routing_info` into message fields for intent labels, task plans, evidence hints, routing confidence, and coordination requirements.
- Added multi-agent explanation cards in chat messages so coordinated answers show problem triage, collaboration tasks, and stable evidence clues instead of only plain answer text.
- Reworked the multi-agent panel language around charging-business roles such as vehicle-owner service, billing review, fault repair, device maintenance, energy optimization, and load scheduling.
- Updated the project brief, page map, and data map for the fifth product-depth optimization pass and its frontend demo loop.
- Refocused the project documentation on a new-energy charging operations customer-service system rather than a generic intelligent customer-service platform.
- Added README product positioning, user roles, business loops, and recommended demo scenarios for station search, charging interruption, billing dispute, fault diagnosis, device health, and station operations.
- Updated the project brief, page map, and data map to align RAG, memory, MCP tools, multi-agent routing, monitoring, and evaluation around the charging-operations story.
- Replaced random core agent demo data with stable charging-operation records for stations, sessions, bills, faults, device health, energy reports, optimization suggestions, and load forecasts.
- Added canonical demo identifiers including `SESSION-INTERRUPTED-001`, `BILL-DISPUTE-001`, `CP-1024`, and `ST-SH-MH-005` to the project maps.
- Upgraded multi-agent routing with charging-domain compound intent rules, intent labels, task plans, and evidence hints for stable demo records.
- Improved non-LLM multi-agent aggregation so coordinated responses produce a structured customer-service summary with problem judgment, agent tasks, evidence hints, action suggestions, and escalation conditions.
- Added multi-agent routing and aggregation tests covering station search, charging interruption with billing dispute, device health maintenance, station operations, and structured response output.
- Added RAG retrieval confidence, evidence summaries, answer policy, and escalation flags to RAG service results and HTTP responses.
- Propagated structured RAG evidence through the single-agent state, service response, and HTTP schema while keeping the existing `sources` field compatible.
- Added frontend RAG evidence display for non-streaming responses, including source cards, score, confidence badge, and low-confidence escalation warning.
- Added RAG service tests for high-confidence evidence policy and low-confidence escalation behavior.
- Connected the Single Agent Service to the RAG Service so frontend knowledge-base-enabled chats can retrieve context before LLM generation.
- Updated single-agent routing to treat the enabled knowledge-base toggle as default RAG usage instead of relying only on narrow keywords.
- Tightened single-agent RAG prompting so retrieved knowledge-base details are treated as the primary source for chat answers.
- Fixed non-streaming single-agent history restoration by using the shared `Message` dataclass directly.
- Added the RAG service URL to the single-agent Docker Compose environment.
- Fixed frontend streaming chat rendering when Gateway SSE payloads provide `message` snapshots instead of `content` deltas.
- Added frontend handling for streaming `error` payloads so failed chat responses surface in the UI instead of leaving an empty assistant bubble.
- Added an 80-row synthetic new-energy customer-service knowledge base for resume-safe RAG and routing experiments.
- Added an 80-sample JSONL evaluation set covering charging, operations, billing, scheduling, travel, emergency support, energy analysis, and data analysis scenarios.
- Added `scripts/evaluate-resume-metrics.ps1` to calculate offline Top-1, Top-3, Recall@5, routing accuracy, and keyword coverage metrics.
- Added `scripts/benchmark-resume-metrics.ps1` to produce a local offline retrieval latency benchmark for resume metric reporting.
- Generated resume evaluation metrics: Top-1 88.75%, Top-3 97.5%, Recall@5 100%, routing accuracy 93.75%, and keyword coverage@5 99.58%.
- Generated local offline benchmark metrics: 200 requests, 100% success rate, 7.66 qps, P95 138.1198 ms, and P99 147.7924 ms.
- Documented the new resume data, metric outputs, and commands in the project brief, page map, and data map.

## 2026-05-17

- Ran a local end-to-end smoke test with Docker infrastructure, core services, specialized agents, API Gateway, and the frontend Vite dev server.
- Verified key Gateway compatibility endpoints through both `localhost:8000` and the frontend dev proxy.
- Added the missing `/api/rag/health` Gateway compatibility endpoint used by the frontend RAG panel.
- Documented the local frontend fallback URL `http://localhost:3002` for environments where `3000` is already occupied.
- Added API Gateway frontend compatibility route tests covering health, RAG, MCP, Memory, A2A, Monitoring, LLM, and system info routes.
- Added `pytest` to the API Gateway requirements so the new Gateway route tests can run inside the service container.
- Added PowerShell smoke-test scripts for local Docker service startup, Gateway endpoint checks, frontend dev server startup, and API Gateway route test execution.
- Documented the new local smoke-test and Gateway test commands in the README and project maps.
- Corrected README service ports and API examples for Memory Service, Grafana, Agent Card discovery, RAG, Memory, A2A, system health, service health, and LLM configuration routes.

## 2026-05-16

- Added API Gateway compatibility routes for frontend Memory, MCP, single-agent, A2A/multi-agent, and monitoring API calls.
- Extended shared service clients with Memory, Monitoring, MCP schema/execution, single-agent streaming/history, and multi-agent query helpers.
- Added `memory-service` to `docker-compose.services.yml` with a Dockerfile, requirements file, health check, and `memory-data` named volume.
- Added Memory service URL wiring for the API Gateway and added the `memory-service` service name/port constants.
- Exposed Memory runtime configuration through `ServiceConfig.extra` so `MEMORY_*` environment variables can configure persistence behavior.
- Replaced the narrow `.gitignore` with rules for local `.env` files, logs, generated dependencies, build output, caches, SQLite databases, IDE files, and local tool state while preserving `.env.example` templates.
- Made API Gateway CORS origins, methods, headers, and credential handling configurable through environment variables.
- Added frontend ESLint flat config and pinned lint dependencies for the current local Node runtime.
- Fixed frontend lint findings in the agent panel, multi-agent streaming hook, and app model-config callback.
- Ran non-forcing npm audit remediation, leaving only low-severity ESLint development-chain advisories at the moderate audit threshold.

## 2026-05-15

- Fixed local Docker infrastructure persistence by replacing author-specific absolute bind mounts with Docker named volumes.
- Added a minimal Prometheus configuration at `infra/prometheus/prometheus.yml`.
- Moved Grafana host port from `3000` to `3001` to avoid conflicting with the frontend Vite dev server.
- Verified frontend dependency installation and production build.
- Made RAG reranking and full RAGAS evaluation dependencies optional so local service images can build without pulling large PyTorch/CUDA packages.
- Pinned the Elasticsearch Python client to 8.x for Elasticsearch 8.5 compatibility.
- Made `pymilvus` optional for the base RAG image; the service now skips Milvus collection creation when the client package is absent.
- Fixed specialized agent Docker build contexts and Dockerfile copy paths so `docker-compose.agents.yml` targets the real `services/agents_service` tree.
- Aligned the Multi-Agent Service default registry and health checks with the eight A2A agent service names, ports, and agent card endpoints.
- Updated the shared A2A agent executor to construct protobuf `Message` events directly for the installed `a2a-sdk` API.
- Pinned agent `a2a-sdk` dependencies to `<1.0.0` across container and local package manifests, and restored the shared executor to the 0.x `new_agent_text_message` helper used by the existing agent server code.
- Switched agent health checks to `/.well-known/agent-card.json`, disabled agent-side Nacos registration by default, and removed obsolete Docker Compose `version` fields.
- Disabled core service Nacos registration by default for local Docker runs and added a real monitoring-service `/metrics` Prometheus export target.
- Added API Gateway compatibility routes for frontend service health checks and empty conversation history, and removed inactive local services from the frontend status list.
- Updated the shared service client to skip Nacos discovery when disabled and use Docker service URL overrides from the API Gateway container.
- Mapped backend `degraded` service health to the frontend warning state so the local RAG service no longer appears as a full outage when optional Milvus support is unavailable.
- Enabled the RAG Docker image to install `pymilvus` and configured the RAG service container to connect to the local Milvus service at `milvus:19530`.
- Added API Gateway compatibility endpoints for frontend LLM providers, model configuration, model config validation, LLM health, and system info.
- Added API Gateway compatibility routes for frontend RAG document indexing, upload, retrieval, listing, deletion, and statistics.
- Fixed RAG indexing for short manual text entries by preserving non-empty text as one chunk and returning the actual chunk count.
- Aligned RAG index writes with the current Milvus client insert API so knowledge-base entries can be stored successfully.
- Allowed RAG response metadata to contain typed values and kept short retrieved documents during post-processing.
