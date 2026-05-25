"""Multi-Agent Service - Main service implementation."""

import time
import uuid
from typing import Dict, Any, Optional, List, AsyncIterator
from dataclasses import dataclass

from services.common.logging import get_logger
from services.common.config import get_service_config

from .routing import RoutingAgent, AgentRegistry
from .routing.agent_registry import AgentInfo, AgentStatus
from .a2a import A2AClient
from .a2a.client import A2AResponse, TaskState

logger = get_logger(__name__)


AGENT_DISPLAY_NAMES = {
    "travel-assistant": "物流助手",
    "Travel Assistant": "物流助手",
    "charging-manager": "订单管家",
    "Charging Manager": "订单管家",
    "billing-advisor": "退款顾问",
    "Billing Advisor": "退款顾问",
    "emergency-support": "投诉处理",
    "Emergency Support": "投诉处理",
    "data-analyst": "数据分析师",
    "Data Analyst": "数据分析师",
    "maintenance-expert": "质检专家",
    "Maintenance Expert": "质检专家",
    "energy-advisor": "补偿顾问",
    "Energy Advisor": "补偿顾问",
    "scheduling-advisor": "排班顾问",
    "Scheduling Advisor": "排班顾问",
}


@dataclass
class MultiAgentResponse:
    """Response from multi-agent coordination."""
    message: str
    agent_responses: List[Dict[str, Any]]
    routing_info: Dict[str, Any]
    total_latency_ms: int = 0


class MultiAgentService:
    """
    Multi-Agent Service for A2A coordination.

    Features:
    - Intelligent routing to specialized agents
    - A2A protocol communication
    - Response aggregation
    - Fallback handling
    """

    def __init__(
        self,
        registry: Optional[AgentRegistry] = None,
        routing_agent: Optional[RoutingAgent] = None,
        a2a_client: Optional[A2AClient] = None,
        llm_client=None,
        monitoring_client=None,
    ):
        """
        Initialize multi-agent service.

        Args:
            registry: Agent registry
            routing_agent: Routing agent
            a2a_client: A2A client
            llm_client: LLM client for aggregation
            monitoring_client: Monitoring client
        """
        self.registry = registry or AgentRegistry()
        self.routing_agent = routing_agent or RoutingAgent(self.registry)
        self.a2a_client = a2a_client or A2AClient()
        self.llm_client = llm_client
        self.monitoring_client = monitoring_client

        self._initialized = False

    @classmethod
    def from_config(cls, config=None) -> "MultiAgentService":
        """
        Create service from configuration.

        Args:
            config: Service configuration

        Returns:
            MultiAgentService instance
        """
        if config is None:
            config = get_service_config("multi-agent-service")

        return cls()

    async def initialize(self):
        """Initialize service and start registry."""
        if self._initialized:
            return

        await self.registry.start()

        # Register some default agents (for demo)
        await self._register_default_agents()

        self._initialized = True
        logger.info("Multi-Agent Service initialized")

    async def shutdown(self):
        """Shutdown service."""
        await self.registry.stop()
        self._initialized = False
        logger.info("Multi-Agent Service shutdown")

    async def _register_default_agents(self):
        """Register default specialized agents."""
        # These would normally be discovered via Nacos
        default_agents = [
            AgentInfo(
                id="travel-assistant",
                name="Travel Assistant",
                description="Handles logistics tracking and delivery queries",
                capabilities=["order", "tracking", "status", "navigation", "assistant"],
                url="http://travel-assistant:9101",
                status=AgentStatus.OFFLINE,
            ),
            AgentInfo(
                id="charging-manager",
                name="Charging Manager",
                description="Handles order status and logistics exception queries",
                capabilities=["order", "tracking", "status", "session"],
                url="http://charging-manager:9002",
                status=AgentStatus.OFFLINE,
            ),
            AgentInfo(
                id="billing-advisor",
                name="Billing Advisor",
                description="Handles billing, payment, and pricing queries",
                capabilities=["billing", "payment", "pricing"],
                url="http://billing-advisor:9003",
                status=AgentStatus.OFFLINE,
            ),
            AgentInfo(
                id="emergency-support",
                name="Emergency Support",
                description="Handles complaint escalation and after-sales issue diagnosis queries",
                capabilities=["support", "troubleshooting", "fault_diagnosis", "emergency"],
                url="http://emergency-support:9004",
                status=AgentStatus.OFFLINE,
            ),
            AgentInfo(
                id="data-analyst",
                name="Data Analyst",
                description="Handles after-sales analytics and reporting queries",
                capabilities=["analytics", "reporting", "energy", "data"],
                url="http://data-analyst:9005",
                status=AgentStatus.OFFLINE,
            ),
            AgentInfo(
                id="maintenance-expert",
                name="Maintenance Expert",
                description="Handles product quality evidence and after-sales material review queries",
                capabilities=["maintenance", "device_health", "support"],
                url="http://maintenance-expert:9006",
                status=AgentStatus.OFFLINE,
            ),
            AgentInfo(
                id="energy-advisor",
                name="Energy Advisor",
                description="Handles compensation cost optimization queries",
                capabilities=["energy", "cost_optimization", "pricing"],
                url="http://energy-advisor:9007",
                status=AgentStatus.OFFLINE,
            ),
            AgentInfo(
                id="scheduling-advisor",
                name="Scheduling Advisor",
                description="Handles ticket volume forecast and service scheduling queries",
                capabilities=["scheduling", "forecast", "load"],
                url="http://scheduling-advisor:9008",
                status=AgentStatus.OFFLINE,
            ),
        ]

        for agent in default_agents:
            self.registry.register_agent(agent)

    async def process_query(
        self,
        query: str,
        session_id: Optional[str] = None,
        context: Optional[List[Dict]] = None,
    ) -> MultiAgentResponse:
        """
        Process a query using multi-agent coordination.

        Args:
            query: User query
            session_id: Session ID
            context: Conversation context

        Returns:
            MultiAgentResponse with aggregated result
        """
        await self.initialize()

        start_time = time.time()

        # Step 1: Route to appropriate agents
        routing_decision = await self.routing_agent.route(query)

        logger.info(
            f"Routing decision: {len(routing_decision.selected_agents)} agents, "
            f"confidence={routing_decision.confidence:.2f}"
        )

        # Step 2: Handle no agents available
        if not routing_decision.selected_agents:
            fallback = await self.routing_agent.get_fallback_agent()
            if fallback:
                routing_decision.selected_agents = [fallback]
                routing_decision.reasoning = "Using fallback agent"
                routing_decision.task_plan = [{
                    "step": 1,
                    "agent_id": fallback.id,
                    "agent_name": fallback.name,
                    "task": "使用兜底智能体处理用户问题",
                }]
            else:
                return MultiAgentResponse(
                    message="I'm sorry, no agents are currently available to handle your request.",
                    agent_responses=[],
                    routing_info={
                        "selected_agents": [],
                        "reasoning": "No agents available",
                        "confidence": 0.0,
                        "intent_labels": [],
                        "task_plan": [],
                        "evidence_hints": {},
                    },
                    total_latency_ms=int((time.time() - start_time) * 1000),
                )

        # Step 3: Send to agents
        agent_responses = await self.a2a_client.send_to_multiple(
            agents=routing_decision.selected_agents,
            message=query,
            parallel=routing_decision.requires_coordination,
        )

        # Step 4: Update metrics
        for agent, response in zip(routing_decision.selected_agents, agent_responses):
            self.registry.update_agent_metrics(
                agent_id=agent.id,
                success=response.state == TaskState.COMPLETED,
                latency_ms=response.latency_ms,
            )

        # Step 5: Aggregate responses
        final_message = await self._aggregate_responses(
            query=query,
            responses=agent_responses,
            requires_coordination=routing_decision.requires_coordination,
            task_plan=routing_decision.task_plan,
            evidence_hints=routing_decision.evidence_hints,
        )

        total_latency_ms = int((time.time() - start_time) * 1000)

        return MultiAgentResponse(
            message=final_message,
            agent_responses=[
                {
                    "agent_id": r.agent_id,
                    "agent_name": self._display_agent_name(r.agent_id, r.agent_name),
                    "result": r.result,
                    "state": r.state.value,
                    "latency_ms": r.latency_ms,
                }
                for r in agent_responses
            ],
            routing_info={
                "selected_agents": [
                    self._display_agent_name(a.id, a.name)
                    for a in routing_decision.selected_agents
                ],
                "reasoning": routing_decision.reasoning,
                "confidence": routing_decision.confidence,
                "requires_coordination": routing_decision.requires_coordination,
                "intent_labels": routing_decision.intent_labels,
                "task_plan": routing_decision.task_plan,
                "evidence_hints": routing_decision.evidence_hints,
            },
            total_latency_ms=total_latency_ms,
        )

    async def stream_query(
        self,
        query: str,
        session_id: Optional[str] = None,
    ) -> AsyncIterator[MultiAgentResponse]:
        """
        Stream query processing.

        Args:
            query: User query
            session_id: Session ID

        Yields:
            Partial responses
        """
        await self.initialize()

        start_time = time.time()

        # Route
        routing_decision = await self.routing_agent.route(query)

        if not routing_decision.selected_agents:
            fallback = await self.routing_agent.get_fallback_agent()
            if fallback:
                routing_decision.selected_agents = [fallback]

        if not routing_decision.selected_agents:
            yield MultiAgentResponse(
                message="No agents available",
                agent_responses=[],
                routing_info={"error": "No agents available"},
            )
            return

        # Stream from first agent
        primary_agent = routing_decision.selected_agents[0]

        async for response in self.a2a_client.send_task_streaming(
            agent=primary_agent,
            message=query,
            session_id=session_id,
        ):
            yield MultiAgentResponse(
                message=response.result,
                agent_responses=[{
                    "agent_id": response.agent_id,
                    "agent_name": self._display_agent_name(response.agent_id, response.agent_name),
                    "result": response.result,
                    "state": response.state.value,
                    "latency_ms": response.latency_ms,
                }],
                routing_info={
                    "selected_agents": [self._display_agent_name(primary_agent.id, primary_agent.name)],
                    "streaming": True,
                },
                total_latency_ms=int((time.time() - start_time) * 1000),
            )

    async def _aggregate_responses(
        self,
        query: str,
        responses: List[A2AResponse],
        requires_coordination: bool,
        task_plan: Optional[List[Dict[str, Any]]] = None,
        evidence_hints: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Aggregate responses from multiple agents.

        Args:
            query: Original query
            responses: Agent responses
            requires_coordination: Whether responses need coordination

        Returns:
            Aggregated response text
        """
        # Filter successful responses
        successful = [r for r in responses if r.state == TaskState.COMPLETED]

        if not successful:
            # All failed
            errors = [r.result for r in responses if r.state == TaskState.FAILED]
            return f"I apologize, but I couldn't process your request. Errors: {'; '.join(errors)}"

        if len(successful) == 1:
            # Single response
            return successful[0].result

        if not requires_coordination or not self.llm_client:
            return self._build_structured_summary(
                query=query,
                successful=successful,
                failed=[r for r in responses if r.state == TaskState.FAILED],
                task_plan=task_plan or [],
                evidence_hints=evidence_hints or {},
            )

        # Use LLM to aggregate
        responses_text = "\n\n".join([
            f"Response from {r.agent_name}:\n{r.result}"
            for r in successful
        ])

        prompt = f"""You are coordinating responses from multiple specialized agents.
Combine their responses into a coherent, helpful answer.

User query: {query}

Agent responses:
{responses_text}

Combined response:"""

        try:
            combined = await self.llm_client.generate(prompt, max_tokens=500)
            return combined.strip()
        except Exception as e:
            logger.warning(f"LLM aggregation failed: {e}")
            return self._build_structured_summary(
                query=query,
                successful=successful,
                failed=[r for r in responses if r.state == TaskState.FAILED],
                task_plan=task_plan or [],
                evidence_hints=evidence_hints or {},
            )

    def _build_structured_summary(
        self,
        query: str,
        successful: List[A2AResponse],
        failed: List[A2AResponse],
        task_plan: List[Dict[str, Any]],
        evidence_hints: Dict[str, Any],
    ) -> str:
        """Build a deterministic customer-service summary without an LLM."""
        lines = [
            "## 多智能体协作处理结果",
            "",
            f"**用户问题**: {query}",
            "",
            "**问题判断**:",
        ]

        if evidence_hints:
            hint_text = ", ".join(
                f"{key}: {value}" for key, value in evidence_hints.items()
            )
            lines.append(f"- 已关联演示业务线索：{hint_text}")
        else:
            lines.append("- 已根据问题意图调用相关专业智能体。")

        if task_plan:
            lines.extend(["", "**协作任务**:"])
            for task in task_plan:
                agent_name = self._display_agent_name(
                    task.get("agent_id", ""),
                    task.get("agent_name", ""),
                )
                lines.append(
                    f"- {task['step']}. {agent_name}: {task['task']}"
                )

        lines.extend(["", "**智能体结果**:"])
        for response in successful:
            agent_name = self._display_agent_name(response.agent_id, response.agent_name)
            lines.append(f"- {agent_name}: {response.result}")

        if failed:
            lines.extend(["", "**未完成项**:"])
            for response in failed:
                agent_name = self._display_agent_name(response.agent_id, response.agent_name)
                lines.append(f"- {agent_name}: {response.result}")

        lines.extend(["", "**处理建议**:"])
        lines.extend(self._build_action_recommendations(evidence_hints, successful))

        lines.extend(["", "**升级条件**:"])
        lines.append("- 如果订单仍处于退款争议、质量投诉、物流长时间无轨迹或用户情绪升级，建议转人工客服并同步商家/仓配侧。")

        return "\n".join(lines)

    @staticmethod
    def _display_agent_name(agent_id: str, fallback_name: str = "") -> str:
        """Return the customer-facing Chinese name for an agent."""
        return AGENT_DISPLAY_NAMES.get(
            agent_id,
            AGENT_DISPLAY_NAMES.get(fallback_name, fallback_name or agent_id),
        )

    def _build_action_recommendations(
        self,
        evidence_hints: Dict[str, Any],
        successful: List[A2AResponse],
    ) -> List[str]:
        """Create deterministic action recommendations from routing hints."""
        recommendations = []

        if "order_id" in evidence_hints and "refund_id" in evidence_hints:
            recommendations.extend([
                f"- 先核对订单 `{evidence_hints['order_id']}` 的承诺送达时间、物流轨迹和签收状态。",
                f"- 再核对退款单 `{evidence_hints['refund_id']}` 的申请原因、支付流水和复核状态。",
                "- 若物流超时属实，建议提供继续等待、催派、补偿券或退款申请路径，并保留运单截图。",
            ])

        if "sku_id" in evidence_hints:
            recommendations.append(
                f"- 检查商品 `{evidence_hints['sku_id']}` 的质量证据、售后政策和是否需要商家复核。"
            )

        if "ticket_id" in evidence_hints:
            recommendations.append(
                f"- 跟进售后工单 `{evidence_hints['ticket_id']}` 的处理时限、责任方和升级记录。"
            )

        if "issue_code" in evidence_hints:
            recommendations.append(
                f"- 按问题码 `{evidence_hints['issue_code']}` 的处理指引收集照片、物流或支付凭证。"
            )

        if not recommendations:
            recommendations.append("- 按智能体返回结果处理，并在缺少订单号、运单号、退款单号或凭证时向用户追问。")

        if len(successful) > 1:
            recommendations.append("- 将多个智能体结果合并给用户时，优先输出可执行步骤，再解释原因。")

        return recommendations

    async def list_agents(self) -> List[Dict[str, Any]]:
        """
        List available agents.

        Returns:
            List of agent info
        """
        agents = self.registry.list_agents()
        return [
            {
                "id": a.id,
                "name": a.name,
                "description": a.description,
                "capabilities": a.capabilities,
                "status": a.status.value,
                "metrics": {
                    "total_requests": a.total_requests,
                    "success_rate": a.successful_requests / max(a.total_requests, 1),
                    "avg_latency_ms": a.average_latency_ms,
                },
            }
            for a in agents
        ]

    async def health_check(self) -> Dict[str, Any]:
        """
        Check service health.

        Returns:
            Health status
        """
        agents = self.registry.list_agents()
        online = len([a for a in agents if a.status == AgentStatus.ONLINE])

        return {
            "status": "healthy",
            "total_agents": len(agents),
            "online_agents": online,
        }
