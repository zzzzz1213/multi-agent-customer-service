# 电商售后多智能体智能客服系统

面向电商售后的多智能体智能客服平台，集成 RAG 检索、工具调用、记忆管理、可观测能力和多服务协作。

## 快速概览

- 覆盖单轮问答、RAG 检索、多智能体协作和记忆能力。
- 前后端与后端能力拆分为独立服务，便于演示、调试和部署。
- 提供本地联调脚本、Docker Compose 编排和评估工具。

## 架构预览

```mermaid
flowchart LR
  U[用户 / 客服]
  F[前端]
  G[API Gateway]
  S1[单智能体服务]
  S2[多智能体服务]
  R[RAG 服务]
  M[记忆服务]
  T[MCP 工具服务]
  L[LLM 管理服务]

  U --> F --> G
  G --> S1
  G --> S2
  S1 --> R
  S1 --> M
  S1 --> T
  S1 --> L
  S2 --> L
```

## 快速体验

最短体验路径：

1. 启动基础设施和核心服务：`powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\dev-smoke.ps1`
2. 启动前端后打开 `http://localhost:3000`，如果 3000 被占用则会自动切到 3002。
3. 如果想看接口校验结果，再运行：`powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\test-api-gateway.ps1`

## 目录

- [系统架构](#系统架构)
  - [项目定位](#项目定位)
  - [整体架构](#整体架构)
  - [微服务架构](#微服务架构)
  - [服务调用关系](#服务调用关系)
- [技术组件](#技术组件)
  - [核心技术栈](#核心技术栈)
  - [中间件服务](#中间件服务)
- [部署文档](#部署文档)
  - [环境要求](#环境要求)
  - [快速启动](#快速启动)
  - [中间件部署](#中间件部署)
  - [微服务部署](#微服务部署)
  - [智能体部署](#智能体部署)
- [业务流程](#业务流程)
  - [单智能体对话流程](#单智能体对话流程)
  - [多智能体协作流程](#多智能体协作流程)
  - [RAG 检索流程](#rag-检索流程)
- [服务详情](#服务详情)
- [API 接口](#api-接口)
- [开发指南](#开发指南)
- [常见问题](#常见问题)

---

## 系统架构

### 项目定位

本系统收束为 **电商售后多智能体智能客服系统**，核心目标是服务电商售后中的高频咨询和复杂协作问题。

| 角色          | 关注点                                   | 系统能力                                         |
| ------------- | ---------------------------------------- | ------------------------------------------------ |
| 消费者        | 查订单、查物流、退款退货、质量投诉       | 对话问答、知识库检索、订单与退款智能体协作       |
| 客服坐席      | 快速定位问题、生成可靠答复、判断是否升级 | RAG 证据、对话记忆、工具调用、多智能体处理建议   |
| 商家/仓配人员 | 物流核查、商品质检、补发换货、责任判定   | 订单核查、质量证据检查、投诉升级和工单建议       |
| 运营管理者    | 服务质量、系统稳定性、检索与路由效果     | 监控指标、RAG 评估、离线 benchmark、服务健康面板 |

核心业务闭环：

| 场景     | 处理链路                                                                     |
| -------- | ---------------------------------------------------------------------------- |
| 物流延迟 | 识别订单/运单 → 订单管家查询轨迹 → 判断催派、等待、补偿或退款路径            |
| 退款争议 | 查询退款单与支付流水 → 结合知识库政策 → 解释可退金额、优惠抵扣和复核流程     |
| 商品质量 | 识别 SKU 或投诉问题 → 质检专家/投诉处理协作 → 输出取证、换货、退款或升级建议 |
| 支付优惠 | 核对实付金额、优惠券、保价和发票规则 → 输出补偿或账务复核建议                |
| 售后运营 | 数据分析、补偿成本、工单排班协作 → 生成售后运营建议和调度方案                |

### 整体架构

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              Frontend (React + TypeScript)                       │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌────────────┐ │
│  │  对话界面   │ │ 知识库管理  │ │  记忆面板   │ │ 多智能体面板│ │ 服务监控   │ │
│  └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘ └────────────┘ │
└──────────────────────────────────────┬──────────────────────────────────────────┘
                                       │ HTTP/WebSocket
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                         API Gateway (Port 8000)                                   │
│  • 统一入口 • 路由转发 • 负载均衡 • 认证鉴权 • 限流熔断                          │
└──────────────────────────────────────┬───────────────────────────────────────────┘
                                       │ HTTP (Service Discovery via Nacos)
         ┌────────────┬────────────┬───┴───┬────────────┬────────────┐
         ▼            ▼            ▼       ▼            ▼            ▼
┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│ MCP Service │ │ RAG Service │ │Memory Svc   │ │Single Agent │ │Multi Agent  │
│  Port 8001  │ │  Port 8002  │ │  Port 8008  │ │  Port 8005  │ │  Port 8006  │
└──────┬──────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘
       │               │               │               │               │
       └───────────────┴───────────────┴───────┬───────┴───────────────┘
                                               │
         ┌────────────┬────────────┬───────────┼───────────┬────────────┐
         ▼            ▼            ▼           ▼           ▼            ▼
┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│ Evaluation  │ │ Monitoring  │ │ LLM Manager │ │    Nacos    │ │   Agents    │
│  Port 8003  │ │  Port 8004  │ │  Port 8007  │ │  Port 8848  │ │ 9001-9008   │
└─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘
                                               │
┌──────────────────────────────────────────────┴───────────────────────────────────┐
│                              Infrastructure Layer                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐            │
│  │  Redis   │  │  Milvus  │  │   ES     │  │ Postgres │  │Prometheus│            │
│  │  :6379   │  │  :19530  │  │  :9200   │  │  :5432   │  │  :9090   │            │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘  └──────────┘            │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### 微服务架构

系统采用微服务架构，共包含 **9 个核心服务** 和 **8 个专业智能体**：

| 服务层         | 服务名称             | 端口 | 职责描述                     |
| -------------- | -------------------- | ---- | ---------------------------- |
| **网关层**     | API Gateway          | 8000 | 统一入口、路由转发、认证鉴权 |
| **核心服务**   | MCP Service          | 8001 | MCP 工具管理与执行           |
|                | RAG Service          | 8002 | 知识检索与文档处理           |
|                | Evaluation Service   | 8003 | RAG 质量评估 (RAGAS)         |
|                | Monitoring Service   | 8004 | 链路追踪与性能监控           |
|                | Single Agent Service | 8005 | 单智能体对话服务             |
|                | Multi Agent Service  | 8006 | 多智能体协调服务             |
|                | LLM Manager Service  | 8007 | LLM 模型管理与配置           |
|                | Memory Service       | 8008 | 对话记忆与用户偏好           |
| **专业智能体** | Travel Assistant     | 9101 | 物流助手 - 物流轨迹          |
|                | Charging Manager     | 9002 | 订单管家 - 订单状态          |
|                | Billing Advisor      | 9003 | 退款顾问 - 退款复核          |
|                | Emergency Support    | 9004 | 投诉处理 - 售后升级          |
|                | Data Analyst         | 9005 | 数据分析师 - 售后报告        |
|                | Maintenance Expert   | 9006 | 质检专家 - 质量证据          |
|                | Energy Advisor       | 9007 | 补偿顾问 - 成本优化          |
|                | Scheduling Advisor   | 9008 | 排班顾问 - 工单预测          |

### 服务调用关系

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                                用户请求流向                                      │
└────────────────────────────────────────────────────────────────────────────────┘

                              ┌──────────────┐
                              │   Frontend   │
                              └──────┬───────┘
                                     │
                                     ▼
                              ┌──────────────┐
                              │ API Gateway  │◄─────── Nacos (服务发现)
                              └──────┬───────┘
                                     │
           ┌─────────────────────────┼─────────────────────────┐
           │                         │                         │
           ▼                         ▼                         ▼
    ┌─────────────┐          ┌─────────────┐          ┌─────────────┐
    │Single Agent │          │Memory Service│         │Multi Agent  │
    │   Service   │          │             │          │   Service   │
    └──────┬──────┘          └──────┬──────┘          └──────┬──────┘
           │                        │                        │
           │  ┌─────────────────────┤                        │
           │  │                     │                        │
           ▼  ▼                     ▼                        ▼
    ┌─────────────┐          ┌─────────────┐          ┌─────────────┐
    │ RAG Service │◄─────────│ LLM Manager │─────────►│  A2A Agents │
    └──────┬──────┘          └─────────────┘          │  (8 agents) │
           │                                          └──────┬──────┘
           │  ┌───────────────────────────────────────────────┘
           ▼  ▼
    ┌─────────────┐          ┌─────────────┐          ┌─────────────┐
    │ MCP Service │          │ Evaluation  │          │ Monitoring  │
    │   (Tools)   │          │   Service   │          │   Service   │
    └─────────────┘          └─────────────┘          └─────────────┘


┌────────────────────────────────────────────────────────────────────────────────┐
│                              服务依赖关系                                        │
└────────────────────────────────────────────────────────────────────────────────┘

  API Gateway
      │
      ├──► Single Agent Service ──┬──► MCP Service
      │                           ├──► RAG Service ──► Milvus + ES
      │                           ├──► Memory Service ──► Redis
      │                           └──► LLM Manager ──► Ollama/OpenAI/DeepSeek
      │
      ├──► Multi Agent Service ───┬──► A2A Agents (9101-9008)
      │                           └──► LLM Manager
      │
      ├──► RAG Service ───────────┬──► Milvus (向量检索)
      │                           ├──► Elasticsearch (BM25 检索)
      │                           └──► LLM Manager (Embedding)
      │
      ├──► Memory Service ────────┬──► Redis (短期记忆)
      │                           └──► PostgreSQL (长期记忆)
      │
      ├──► Evaluation Service ────┬──► RAG Service
      │                           └──► LLM Manager
      │
      └──► Monitoring Service ────┬──► Prometheus (指标)
                                  └──► Langfuse (链路追踪)
```

---

## 技术组件

### 核心技术栈

| 类别           | 技术                 | 版本   | 用途                      |
| -------------- | -------------------- | ------ | ------------------------- |
| **后端框架**   | FastAPI              | 0.100+ | 异步 API 服务             |
|                | Pydantic             | 2.0+   | 数据验证                  |
| **智能体**     | LangGraph            | 0.2+   | 多步推理与状态管理        |
|                | LangChain            | 0.3+   | LLM 抽象与工具链          |
| **RAG 引擎**   | LlamaIndex           | 0.11+  | 检索增强生成              |
| **向量数据库** | Milvus               | 2.3+   | 向量存储与检索            |
| **搜索引擎**   | Elasticsearch        | 8.5+   | BM25 检索与全文搜索       |
| **缓存**       | Redis                | 7+     | 会话缓存与 Embedding 缓存 |
| **数据库**     | PostgreSQL           | 15+    | 持久化存储                |
| **服务发现**   | Nacos                | 2.3+   | 服务注册与配置中心        |
| **监控**       | Prometheus + Grafana | -      | 指标采集与可视化          |
|                | Langfuse             | -      | LLM 链路追踪              |
| **前端**       | React + TypeScript   | 18+    | 用户界面                  |
|                | Vite                 | 5+     | 构建工具                  |
|                | TailwindCSS          | 3+     | 样式框架                  |

### 中间件服务

| 中间件            | 端口             | 用途               | 数据目录               |
| ----------------- | ---------------- | ------------------ | ---------------------- |
| **Nacos**         | 8848, 9848, 9849 | 服务发现与配置中心 | `/infra/nacos`         |
| **Redis**         | 6379             | 缓存、会话存储     | `/infra/redis`         |
| **Milvus**        | 19530, 9091      | 向量数据库         | `/infra/milvus`        |
| **Elasticsearch** | 9200, 9300       | 全文检索           | `/infra/elasticsearch` |
| **PostgreSQL**    | 5432             | 关系型数据库       | `/infra/postgres`      |
| **Prometheus**    | 9090             | 指标采集           | `/infra/prometheus`    |
| **Grafana**       | 3001             | 监控可视化         | `/infra/grafana`       |

---

## 部署文档

### 环境要求

| 软件           | 版本   | 必需 | 说明                           |
| -------------- | ------ | ---- | ------------------------------ |
| Python         | 3.12+  | 是   | 推荐 3.12，3.13 部分依赖不兼容 |
| Node.js        | 18+    | 是   | 前端开发                       |
| Docker         | 24+    | 是   | 容器化部署                     |
| Docker Compose | 2.0+   | 是   | 服务编排                       |
| uv             | 最新版 | 推荐 | Python 包管理器                |

### 快速启动

Windows / PowerShell 本地联调推荐使用脚本：

```powershell
# 启动基础设施、核心服务，检查 Gateway 兼容接口，并启动前端
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\dev-smoke.ps1

# 同时运行 API Gateway 兼容路由测试
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\dev-smoke.ps1 -RunGatewayTests

# 仅运行 API Gateway 兼容路由测试
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\test-api-gateway.ps1
```

如果本机 `3000` 端口已被占用，`dev-smoke.ps1` 会自动尝试使用 `3002` 启动前端。

```bash
# 1. 克隆项目
git clone <repository-url>
cd intelligent-customer-service

# 2. 启动中间件 (基础设施)
docker-compose -f docker-compose.infra.yml up -d

# 3. 等待中间件就绪 (约 60 秒)
sleep 60

# 4. 启动微服务
docker-compose -f docker-compose.services.yml up -d

# 5. 启动智能体 (可选)
docker-compose -f docker-compose.agents.yml up -d

# 6. 启动前端
cd frontend && npm install && npm run dev
```

### 中间件部署

#### Docker Compose 方式 (推荐)

```bash
# 启动所有中间件
docker-compose -f docker-compose.infra.yml up -d

# 查看状态
docker-compose -f docker-compose.infra.yml ps

# 查看日志
docker-compose -f docker-compose.infra.yml logs -f

# 停止服务
docker-compose -f docker-compose.infra.yml down
```

#### 手动启动方式

```bash
# Nacos (服务发现)
docker run -d --name nacos \
  -p 8848:8848 -p 9848:9848 -p 9849:9849 \
  -e MODE=standalone \
  nacos/nacos-server:v2.3.0

# Redis (缓存)
docker run -d --name redis \
  -p 6379:6379 \
  redis:7-alpine

# Milvus (向量数据库)
docker run -d --name milvus \
  -p 19530:19530 -p 9091:9091 \
  milvusdb/milvus:v2.3.3 milvus run standalone

# Elasticsearch (全文检索)
docker run -d --name elasticsearch \
  -p 9200:9200 \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  elasticsearch:8.5.0

# PostgreSQL (数据库)
docker run -d --name postgres \
  -p 5432:5432 \
  -e POSTGRES_USER=ics \
  -e POSTGRES_PASSWORD=ics_password \
  -e POSTGRES_DB=ics_db \
  postgres:15-alpine
```

#### 健康检查

```bash
# Nacos
curl http://localhost:8848/nacos/v1/console/health/readiness

# Redis
redis-cli ping

# Milvus
curl http://localhost:9091/healthz

# Elasticsearch
curl http://localhost:9200/_cluster/health

# PostgreSQL
pg_isready -h localhost -p 5432
```

### 微服务部署

#### Docker Compose 方式 (推荐)

```bash
# 确保中间件已启动
docker-compose -f docker-compose.infra.yml ps

# 启动所有微服务
docker-compose -f docker-compose.services.yml up -d

# 查看服务状态
docker-compose -f docker-compose.services.yml ps

# 查看日志
docker-compose -f docker-compose.services.yml logs -f api-gateway
docker-compose -f docker-compose.services.yml logs -f single-agent-service
```

#### 本地开发方式

```bash
# 配置环境变量
export NACOS_SERVER_ADDRESSES=localhost:8848
export LLM_PROVIDER=ollama
export LLM_BASE_URL=http://localhost:11434
export LLM_MODEL=qwen2:0.5b

# 启动各服务 (不同终端)
cd services/api_gateway && python run.py
cd services/mcp_service && python run.py
cd services/rag_service && python run.py
cd services/memory_service && python run.py
cd services/single_agent_service && python run.py
cd services/multi_agent_service && python run.py
cd services/llm_manager_service && python run.py
cd services/evaluation_service && python run.py
cd services/monitoring_service && python run.py

# 或使用启动脚本
./services/run_service.sh all
```

#### 服务配置

每个服务目录下有 `.env.example` 文件，复制并配置：

```bash
# 服务通用配置
SERVICE_NAME=api-gateway
SERVICE_HOST=0.0.0.0
HTTP_PORT=8000

# Nacos 配置
NACOS_SERVER_ADDRESSES=localhost:8848
NACOS_NAMESPACE=public
NACOS_GROUP=DEFAULT_GROUP
NACOS_ENABLED=true

# LLM 配置
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434
LLM_MODEL=qwen2:0.5b
LLM_API_KEY=

# 数据库配置
REDIS_URL=redis://localhost:6379
ELASTICSEARCH_URL=http://localhost:9200
MILVUS_HOST=localhost
MILVUS_PORT=19530
```

### 智能体部署

#### Docker Compose 方式

```bash
# 启动所有智能体
docker-compose -f docker-compose.agents.yml up -d

# 启动特定智能体
docker-compose -f docker-compose.agents.yml up -d travel-assistant billing-advisor

# 查看智能体状态
docker-compose -f docker-compose.agents.yml ps

# 验证智能体 Agent Card
curl http://localhost:9101/.well-known/agent-card.json
curl http://localhost:9002/.well-known/agent-card.json
```

#### 本地启动方式

```bash
cd services/agents_service

# 安装依赖
pip install -r requirements.txt

# 启动所有智能体
./start_all.sh

# 启动单个智能体
python run_agent.py travel_assistant
python run_agent.py billing_advisor --port 9003
```

---

## 业务流程

业务流程以电商售后客服为主线。单智能体适合知识问答、政策解释、简单状态查询；多智能体适合跨领域问题，例如“物流超时且退款有争议”需要同时处理订单状态、物流轨迹、退款规则和投诉升级建议。

### 单智能体对话流程

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                            单智能体对话流程                                      │
└────────────────────────────────────────────────────────────────────────────────┘

用户输入
    │
    ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│ API Gateway │────►│Single Agent │────►│Memory Service│
│             │     │   Service   │     │  (上下文)    │
└─────────────┘     └──────┬──────┘     └─────────────┘
                           │
         ┌─────────────────┼─────────────────┐
         ▼                 ▼                 ▼
    ┌─────────┐       ┌─────────┐       ┌─────────┐
    │  意图   │       │  快速   │       │  工具   │
    │  识别   │       │  响应   │       │  调用   │
    └────┬────┘       └────┬────┘       └────┬────┘
         │                 │                 │
         ▼                 ▼                 ▼
    ┌─────────┐       直接返回        ┌─────────────┐
    │ 需要RAG │       问候语          │ MCP Service │
    └────┬────┘                       │  执行工具   │
         │                            └──────┬──────┘
         ▼                                   │
    ┌─────────────┐                          │
    │ RAG Service │◄─────────────────────────┘
    │ 知识检索    │
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐     ┌─────────────┐
    │ LLM Manager │────►│  生成回复   │
    │ 调用模型    │     │  流式输出   │
    └─────────────┘     └─────────────┘
```

**ReAct 推理循环：**

```
┌─────────────────────────────────────────────────────────────────┐
│  Think (思考)  →  Act (行动)  →  Observe (观察)  →  Repeat     │
│                                                                 │
│  最多 5 次迭代，每次迭代包含：                                   │
│  1. 分析用户意图和当前状态                                       │
│  2. 决定是否调用工具                                            │
│  3. 执行工具并观察结果                                          │
│  4. 决定继续推理或生成最终回复                                   │
└─────────────────────────────────────────────────────────────────┘
```

### 多智能体协作流程

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                           多智能体协作流程                                       │
└────────────────────────────────────────────────────────────────────────────────┘

                              用户请求
                                 │
                                 ▼
                        ┌─────────────────┐
                        │  Multi Agent    │
                        │    Service      │
                        └────────┬────────┘
                                 │
                    ┌────────────┼────────────┐
                    ▼            ▼            ▼
               ┌────────┐  ┌────────┐  ┌────────┐
               │  AUTO  │  │PARALLEL│  │SEQUENTIAL│
               │ 自动   │  │ 并行   │  │ 串行    │
               └───┬────┘  └───┬────┘  └────┬────┘
                   │           │            │
                   ▼           │            │
          ┌─────────────┐      │            │
          │ 意图识别    │      │            │
          │ 关键词匹配  │      │            │
          └──────┬──────┘      │            │
                 │             │            │
                 ▼             ▼            ▼
          ┌─────────────────────────────────────────────────────┐
          │                 A2A 智能体池                         │
          │  ┌───────┐ ┌───────┐ ┌───────┐ ┌───────┐           │
          │  │物流   │ │订单   │ │退款   │ │投诉   │ ... (8个) │
          │  │助手   │ │管家   │ │顾问   │ │处理   │           │
          │  └───────┘ └───────┘ └───────┘ └───────┘           │
          └─────────────────────────────────────────────────────┘
                                 │
                                 ▼
                        ┌─────────────────┐
                        │  结果聚合/编排  │
                        └────────┬────────┘
                                 │
                                 ▼
                           最终响应
```

**路由模式：**

| 模式           | 说明                         | 使用场景                                     |
| -------------- | ---------------------------- | -------------------------------------------- |
| **AUTO**       | 根据问题意图自动选择智能体   | “订单物流到哪了”“这笔退款怎么计算”           |
| **PARALLEL**   | 同时调用多个智能体并聚合结果 | “物流超时且退款有争议，帮我看原因和处理办法” |
| **SEQUENTIAL** | 按顺序链式调用智能体         | “先查订单状态，再判断是否需要投诉升级”       |

**推荐演示场景：**

| 场景     | 用户问题示例                                 | 展示重点                               |
| -------- | -------------------------------------------- | -------------------------------------- |
| 物流延迟 | ORDER-DELAYED-001 物流超时还没收到货怎么办？ | 订单管家、物流轨迹、承诺送达和补偿判断 |
| 退款争议 | REFUND-DISPUTE-001 退款金额为什么不一致？    | 退款顾问、支付流水、优惠抵扣和人工复核 |
| 商品质量 | SKU-QUALITY-001 商品破损需要怎么处理？       | 质检专家、投诉处理、证据材料和升级建议 |
| 支付优惠 | 优惠券没抵扣，退款金额怎么算？               | 支付规则、优惠券政策、补偿建议         |
| 售后运营 | 生成本周售后率、退款率和排班建议             | 数据分析、补偿顾问、排班顾问协作       |

### RAG 检索流程

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                             RAG 检索流程                                        │
└────────────────────────────────────────────────────────────────────────────────┘

用户查询
    │
    ▼
┌─────────────────┐
│  Query Transform │  ← HyDE (假设文档嵌入) / Query Expansion (可选)
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Hybrid Retrieval                            │
│  ┌─────────────────────────┐  ┌─────────────────────────────┐   │
│  │   Milvus (向量检索)      │  │  Elasticsearch (BM25)       │   │
│  │   语义相似度匹配         │  │  关键词匹配                  │   │
│  │   Weight: 0.7            │  │  Weight: 0.3                │   │
│  └───────────┬─────────────┘  └───────────────┬─────────────┘   │
│              │                                │                  │
│              └──────────────┬─────────────────┘                  │
│                             │                                    │
│                             ▼                                    │
│                    ┌─────────────────┐                          │
│                    │  RRF 融合算法   │                          │
│                    │  score = Σ w/(60+rank)                     │
│                    └─────────────────┘                          │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │  Jina Reranker  │  ← 神经网络重排序
                    │  Top-N 筛选     │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  Post-process   │  ← 去重 (>95% 相似度) + MMR
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  LLM 生成回复   │  ← 基于检索结果
                    └─────────────────┘
```

**RAG 配置选项：**

| 功能             | 环境变量                     | 默认值 | 说明                |
| ---------------- | ---------------------------- | ------ | ------------------- |
| HyDE             | `RAG_ENABLE_HYDE`            | false  | 假设文档嵌入 (耗时) |
| Query Expansion  | `RAG_ENABLE_QUERY_EXPANSION` | false  | 查询扩展            |
| Hybrid Retrieval | `RAG_ENABLE_HYBRID`          | true   | 混合检索            |
| Reranker         | `RAG_ENABLE_RERANK`          | true   | 神经网络重排序      |
| Semantic Dedup   | `RAG_ENABLE_DEDUP`           | true   | 语义去重            |

---

## 服务详情

### API Gateway (端口 8000)

统一请求入口，负责：

- 请求路由与转发
- 服务发现 (通过 Nacos)
- 负载均衡
- 认证鉴权
- 限流熔断

```bash
# 健康检查
curl http://localhost:8000/health

# 系统信息
curl http://localhost:8000/api/system/info
```

### RAG Service (端口 8002)

知识检索与文档处理：

- 文档上传与分块 (PDF/Word/Excel/Markdown)
- 向量化存储 (Milvus)
- 混合检索 (Vector + BM25)
- 重排序与后处理

```bash
# 通过 API Gateway 检索知识
curl -X POST http://localhost:8000/api/rag/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "物流超时后如何申请退款或补偿", "top_k": 5}'

# 添加文本到知识库
curl -X POST http://localhost:8000/api/rag/documents \
  -H "Content-Type: application/json" \
  -d '{"content": "退款复核：物流超时且用户申请退款时，客服应核对订单号、运单号、承诺送达时间和最新物流轨迹。", "source": "ecommerce-refund-policy"}'
```

### Memory Service (端口 8008)

对话记忆管理：

- 短期记忆 (Redis) - 会话上下文
- 长期记忆 (PostgreSQL) - 用户偏好、历史摘要
- 记忆检索与更新

```bash
# 通过 API Gateway 创建会话
curl -X POST http://localhost:8000/api/memory/conversations \
  -H "Content-Type: application/json" \
  -d '{"title": "测试会话"}'

# 获取会话详情
curl http://localhost:8000/api/memory/conversations/{id}
```

### Single Agent Service (端口 8005)

单智能体对话服务：

- ReAct 推理引擎
- 工具调用 (MCP)
- 流式响应
- 上下文管理

```bash
# 对话请求
curl -X POST http://localhost:8005/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "你好", "conversation_id": "xxx"}'
```

### Multi Agent Service (端口 8006)

多智能体协调服务：

- A2A 协议通信
- 智能路由
- 并行/串行调度
- 结果聚合

```bash
# 通过 API Gateway 发起 A2A 对话
curl -X POST http://localhost:8000/api/a2a/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "ORDER-DELAYED-001 物流超时怎么处理", "mode": "auto"}'

# 并行调用
curl -X POST http://localhost:8000/api/a2a/chat/parallel \
  -H "Content-Type: application/json" \
  -d '{"message": "问题", "agents": ["agent1", "agent2"]}'
```

### LLM Manager Service (端口 8007)

LLM 模型管理：

- 多模型支持 (Ollama/OpenAI/Claude/DeepSeek/通义千问)
- 模型切换
- 配置管理
- Embedding 服务

```bash
# 获取可用模型
curl http://localhost:8007/models

# 切换模型
curl -X POST http://localhost:8007/config \
  -H "Content-Type: application/json" \
  -d '{"provider": "ollama", "model": "qwen2:0.5b"}'
```

---

## API 接口

### 对话接口

```http
# 单智能体对话
POST /api/chat/message
{
  "message": "物流超时后用户要求退款怎么办？",
  "conversation_id": "optional",
  "use_rag": true,
  "stream": true
}

# 多智能体对话
POST /api/a2a/chat
{
  "message": "ORDER-DELAYED-001 的物流轨迹到哪了？",
  "mode": "auto",
  "conversation_id": "optional"
}

# 并行调用
POST /api/a2a/chat/parallel
{
  "message": "物流超时且退款有争议，帮我同时分析订单、退款和投诉",
  "agents": ["charging-manager", "billing-advisor"]
}

# 串行调用
POST /api/a2a/chat/sequential
{
  "message": "先检查商品质量证据，再判断是否需要投诉升级",
  "agents": ["maintenance-expert", "emergency-support"]
}
```

### 知识库接口

```http
# 搜索
POST /api/rag/retrieve
{"query": "物流超时退款复核政策", "top_k": 5}

# 添加文本
POST /api/rag/documents
{"content": "知识内容", "source": "source-name"}

# 上传 UTF-8 文本文件
POST /api/rag/documents/upload
Content-Type: multipart/form-data
file: <文件>

# 统计
GET /api/rag/stats
```

### 记忆接口

```http
# 创建会话
POST /api/memory/conversations

# 获取会话列表
GET /api/memory/conversations

# 获取会话详情
GET /api/memory/conversations/{id}

# 添加消息
POST /api/memory/conversations/{id}/messages
{"role": "user", "content": "消息内容"}

# 获取用户偏好
GET /api/memory/users/{user_id}/preferences

# 更新用户偏好
PUT /api/memory/users/{user_id}/preferences/{key}
{"key": "language", "value": "zh-CN", "category": "general"}
```

### 系统接口

```http
# 健康检查
GET /health

# 系统信息
GET /api/system/info

# 服务健康
GET /api/services/{service-name}/health

# 模型配置
GET /api/llm/providers
POST /api/llm/config
{"provider": "ollama", "model": "qwen2:0.5b"}
```

---

## 开发指南

### 项目结构

```
intelligent-customer-service/
├── frontend/                     # 前端 (React + TypeScript)
│   ├── src/
│   │   ├── components/           # UI 组件
│   │   │   ├── ChatMessage.tsx
│   │   │   ├── KnowledgePanel.tsx
│   │   │   ├── MemoryPanel.tsx
│   │   │   ├── MultiAgentPanel.tsx
│   │   │   ├── ServiceStatusDashboard.tsx
│   │   │   └── MonitoringDashboard.tsx
│   │   ├── hooks/                # 自定义 Hooks
│   │   │   ├── useAgentChat.ts
│   │   │   └── useMultiAgentChat.ts
│   │   ├── services/             # API 服务
│   │   │   └── api.ts
│   │   └── App.tsx
│   └── package.json
│
├── services/                     # 微服务
│   ├── api_gateway/              # API 网关 (Port 8000)
│   │   ├── app.py
│   │   ├── routes/
│   │   └── run.py
│   │
│   ├── mcp_service/              # MCP 工具服务 (Port 8001)
│   │   ├── server.py
│   │   └── tools/
│   │
│   ├── rag_service/              # RAG 服务 (Port 8002)
│   │   ├── server.py
│   │   ├── pipeline/
│   │   │   ├── hybrid_retriever.py
│   │   │   ├── reranker.py
│   │   │   └── query_engine.py
│   │   └── service.py
│   │
│   ├── evaluation_service/       # 评估服务 (Port 8003)
│   ├── monitoring_service/       # 监控服务 (Port 8004)
│   ├── single_agent_service/     # 单智能体服务 (Port 8005)
│   ├── multi_agent_service/      # 多智能体服务 (Port 8006)
│   ├── llm_manager_service/      # LLM 管理服务 (Port 8007)
│   ├── memory_service/           # 记忆服务 (Port 8008)
│   │   ├── memory.py
│   │   ├── server.py
│   │   └── service.py
│   │
│   ├── agents_service/           # A2A 智能体
│   │   ├── common/               # 共享代码
│   │   ├── travel_assistant/     # 出行助手 (Port 9101)
│   │   ├── charging_manager/     # 充电管家 (Port 9002)
│   │   ├── billing_advisor/      # 费用顾问 (Port 9003)
│   │   ├── emergency_support/    # 故障急救 (Port 9004)
│   │   ├── data_analyst/         # 数据分析师 (Port 9005)
│   │   ├── maintenance_expert/   # 运维专家 (Port 9006)
│   │   ├── energy_advisor/       # 能源顾问 (Port 9007)
│   │   └── scheduling_advisor/   # 调度顾问 (Port 9008)
│   │
│   └── common/                   # 公共模块
│       ├── config.py             # 配置管理
│       ├── nacos_client.py       # Nacos 客户端
│       ├── http_client.py        # HTTP 客户端
│       └── logging.py            # 日志配置
│
├── docker-compose.infra.yml      # 中间件部署
├── docker-compose.services.yml   # 微服务部署
├── docker-compose.agents.yml     # 智能体部署
└── README.md
```

### 添加新服务

1. 创建服务目录：

```bash
mkdir -p services/new_service
cd services/new_service
```

2. 创建服务代码：

```python
# services/new_service/server.py
from fastapi import FastAPI
from services.common.fastapi_nacos import NacosMiddleware

app = FastAPI(title="New Service")

# 添加 Nacos 中间件
app.add_middleware(NacosMiddleware, service_name="new-service")

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.post("/api/endpoint")
async def endpoint():
    return {"result": "..."}
```

3. 配置环境变量：

```bash
# .env
SERVICE_NAME=new-service
HTTP_PORT=8xxx
NACOS_SERVER_ADDRESSES=localhost:8848
```

4. 添加到 docker-compose：

```yaml
new-service:
  build:
    context: .
    dockerfile: services/new_service/Dockerfile
  ports:
    - "8xxx:8xxx"
  environment:
    SERVICE_NAME: new-service
```

### 添加新智能体

1. 创建智能体目录：

```bash
mkdir -p services/agents_service/new_agent
```

2. 实现执行器：

```python
# services/agents_service/new_agent/executor.py
from services.agents_service.common.base_executor import BaseExecutor

class NewAgentExecutor(BaseExecutor):
    def __init__(self):
        super().__init__(
            name="new_agent",
            description="新智能体描述"
        )

    async def execute(self, message: str, context: dict) -> str:
        # 实现业务逻辑
        return "响应结果"
```

3. 注册到 A2A 系统。

---

## 常见问题

### 服务无法启动

```bash
# 检查 Nacos 连接
curl http://localhost:8848/nacos/v1/console/health/readiness

# 检查端口占用
lsof -i :8000

# 查看服务日志
docker-compose -f docker-compose.services.yml logs -f api-gateway
```

### 中间件连接失败

```bash
# 检查中间件状态
docker-compose -f docker-compose.infra.yml ps

# 重启中间件
docker-compose -f docker-compose.infra.yml restart

# 检查网络连接
docker network ls | grep ics
```

### RAG 检索不准确

```bash
# 调整检索权重
RAG_VECTOR_WEIGHT=0.7
RAG_BM25_WEIGHT=0.3

# 启用重排序
RAG_ENABLE_RERANK=true

# 调整返回数量
RAG_RETRIEVAL_TOP_K=10
RAG_FINAL_TOP_K=5
```

### 智能体通信失败

```bash
# 检查智能体状态
curl http://localhost:9101/.well-known/agent-card.json

# 检查 A2A 健康状态
curl http://localhost:8000/api/a2a/health

# 查看智能体日志
docker-compose -f docker-compose.agents.yml logs -f travel-assistant
```

### 性能优化

```bash
# 启用 Redis 缓存
REDIS_CACHE_ENABLED=true

# 增加并发数
EMBEDDING_MAX_CONCURRENT=20

# 减少检索数量
RAG_RETRIEVAL_TOP_K=5

# 禁用耗时功能
RAG_ENABLE_HYDE=false
RAG_ENABLE_QUERY_EXPANSION=false
```

---

## License

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！
