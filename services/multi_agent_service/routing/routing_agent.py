"""Routing agent for multi-agent coordination."""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from services.common.logging import get_logger
from .agent_registry import AgentRegistry, AgentInfo

logger = get_logger(__name__)


AGENT_DISPLAY_NAMES = {
    "travel-assistant": "物流助手",
    "charging-manager": "订单管家",
    "billing-advisor": "退款顾问",
    "emergency-support": "投诉处理",
    "data-analyst": "数据分析师",
    "maintenance-expert": "质检专家",
    "energy-advisor": "补偿顾问",
    "scheduling-advisor": "排班顾问",
}


@dataclass
class RoutingDecision:
    """Routing decision result."""
    query: str
    selected_agents: List[AgentInfo]
    reasoning: str
    confidence: float
    requires_coordination: bool = False
    intent_labels: List[str] = field(default_factory=list)
    task_plan: List[Dict[str, Any]] = field(default_factory=list)
    evidence_hints: Dict[str, Any] = field(default_factory=dict)


class RoutingAgent:
    """
    Routing agent for task distribution.

    Analyzes user queries and routes to appropriate specialized agents.
    Supports:
    - Intent classification
    - Capability matching
    - Multi-agent coordination
    - Fallback handling
    """

    def __init__(
        self,
        registry: AgentRegistry,
        llm_client=None,
        use_llm_routing: bool = False,
    ):
        """
        Initialize routing agent.

        Args:
            registry: Agent registry
            llm_client: LLM client for intelligent routing
            use_llm_routing: Use LLM for routing decisions
        """
        self.registry = registry
        self.llm_client = llm_client
        self.use_llm_routing = use_llm_routing and llm_client is not None

        # Intent to capability mapping
        self.intent_mapping = {
            # Customer service intents
            "物流": ["order", "tracking"],
            "快递": ["order", "tracking"],
            "收费": ["billing", "payment"],
            "价格": ["billing", "pricing"],
            "退款": ["billing", "payment"],
            "退货": ["billing", "support"],
            "换货": ["support", "maintenance"],
            "投诉": ["support", "maintenance"],
            "质量": ["maintenance", "support"],
            "预约": ["booking", "scheduling"],
            "订单": ["order", "tracking"],
            "账户": ["account", "user_service"],
            "会员": ["membership", "account"],

            # English intents
            "charging": ["charging", "ev_service"],
            "payment": ["billing", "payment"],
            "booking": ["booking", "scheduling"],
            "support": ["support", "maintenance"],
        }

        self.agent_task_templates = {
            "travel-assistant": "检索物流轨迹、配送节点和预计送达时间",
            "charging-manager": "查询订单状态、商品信息、支付状态和物流异常",
            "billing-advisor": "核对退款金额、支付流水、优惠抵扣和复核流程",
            "emergency-support": "识别商品质量、投诉风险或履约异常，给出升级建议",
            "maintenance-expert": "检查商品质量证据、售后材料和处理优先级",
            "data-analyst": "汇总售后问题、退款率、投诉率和趋势变化",
            "energy-advisor": "分析补偿成本、优惠券策略和商家责任分摊",
            "scheduling-advisor": "预测售后高峰并给出客服排班或工单调度建议",
        }

    async def route(self, query: str) -> RoutingDecision:
        """
        Route a query to appropriate agents.

        Args:
            query: User query

        Returns:
            RoutingDecision with selected agents
        """
        if self.use_llm_routing:
            return await self._route_with_llm(query)
        else:
            return await self._route_with_rules(query)

    async def _route_with_rules(self, query: str) -> RoutingDecision:
        """Route using rule-based matching."""
        query_lower = query.lower()

        domain_decision = self._route_ecommerce_domain(query, query_lower)
        if domain_decision:
            return domain_decision

        # Find matching capabilities from intent mapping
        matched_capabilities = set()
        for keyword, capabilities in self.intent_mapping.items():
            if keyword in query_lower:
                matched_capabilities.update(capabilities)

        # Find agents with matching capabilities
        selected_agents = []
        if matched_capabilities:
            for capability in matched_capabilities:
                agents = self.registry.get_agents_by_capability(capability)
                for agent in agents:
                    if agent not in selected_agents:
                        selected_agents.append(agent)

        # If no specific match, try to find a general agent
        if not selected_agents:
            general_agent = self.registry.find_best_agent(["general", "qa"])
            if general_agent:
                selected_agents.append(general_agent)

        requires_coordination = len(selected_agents) > 1
        task_plan = self._build_task_plan(selected_agents)

        return RoutingDecision(
            query=query,
            selected_agents=selected_agents,
            reasoning=f"Matched capabilities: {list(matched_capabilities)}" if matched_capabilities else "No specific match, using general agent",
            confidence=0.8 if matched_capabilities else 0.5,
            requires_coordination=requires_coordination,
            intent_labels=list(matched_capabilities),
            task_plan=task_plan,
        )

    def _route_ecommerce_domain(
        self,
        query: str,
        query_lower: str,
    ) -> Optional[RoutingDecision]:
        """Route common e-commerce after-sales scenarios."""
        if self._has_any(query, ["延迟", "超时", "没到", "未收到", "物流", "快递"]) and self._has_any(
            query,
            ["退款", "退货", "补偿", "订单", "支付", "售后"],
        ):
            return self._build_domain_decision(
                query=query,
                agent_ids=["charging-manager", "billing-advisor", "emergency-support"],
                intent_labels=["logistics_delay", "refund_dispute", "complaint_triage"],
                reasoning=(
                    "识别到物流异常与退款/补偿诉求的复合售后问题，需要同时核对订单、退款记录和投诉升级建议。"
                ),
                confidence=0.95,
                evidence_hints={
                    "order_id": "ORDER-DELAYED-001",
                    "refund_id": "REFUND-DISPUTE-001",
                    "ticket_id": "TICKET-AFTERSALE-001",
                },
            )

        if self._has_any(query, ["售后率", "退款率", "投诉率", "报告", "运营", "成本", "补偿", "排班", "工单", "预测"]):
            return self._build_domain_decision(
                query=query,
                agent_ids=["data-analyst", "energy-advisor", "scheduling-advisor"],
                intent_labels=["aftersales_operations", "compensation_cost", "ticket_forecast"],
                reasoning="识别到售后运营分析问题，需要汇总退款、投诉、补偿成本和工单调度建议。",
                confidence=0.92,
                evidence_hints={"sku_id": "SKU-QUALITY-001", "ticket_id": "TICKET-AFTERSALE-001"},
            )

        if self._has_any(query, ["物流", "快递", "运单", "轨迹", "配送", "签收", "催派"]):
            return self._build_domain_decision(
                query=query,
                agent_ids=["charging-manager"],
                intent_labels=["logistics_tracking"],
                reasoning="识别到物流查询或配送异常问题，优先由订单管家核对订单与物流轨迹。",
                confidence=0.9,
                evidence_hints={"order_id": "ORDER-DELAYED-001", "tracking_no": "SF202605180091"},
            )

        if self._has_any(query, ["退款", "退货", "仅退款", "支付", "优惠券", "发票", "复核"]):
            return self._build_domain_decision(
                query=query,
                agent_ids=["billing-advisor"],
                intent_labels=["refund"],
                reasoning="识别到退款、支付或优惠争议问题，交由退款顾问核对金额明细和复核状态。",
                confidence=0.88,
                evidence_hints={"refund_id": "REFUND-DISPUTE-001"},
            )

        if self._has_any(query_lower, ["sku-"]) or self._has_any(query, ["质量", "破损", "少件", "漏发", "错发", "投诉"]):
            selected_agents = ["maintenance-expert"]
            if self._has_any(query, ["投诉", "升级", "差评", "赔偿", "维权"]):
                selected_agents.append("emergency-support")

            return self._build_domain_decision(
                query=query,
                agent_ids=selected_agents,
                intent_labels=["product_quality", "complaint"],
                reasoning="识别到商品质量或投诉问题，需要检查售后证据并判断是否升级人工处理。",
                confidence=0.9,
                evidence_hints={"sku_id": "SKU-QUALITY-001", "ticket_id": "TICKET-AFTERSALE-001"},
            )

        if self._has_any(query, ["问题码", "质量", "破损", "坏了", "错发", "少件", "投诉"]):
            return self._build_domain_decision(
                query=query,
                agent_ids=["emergency-support"],
                intent_labels=["issue_diagnosis"],
                reasoning="识别到售后异常或投诉问题，交由投诉处理智能体给出处理步骤。",
                confidence=0.88,
                evidence_hints={"issue_code": self._extract_issue_code(query) or "Q001"},
            )

        return None

    def _build_domain_decision(
        self,
        query: str,
        agent_ids: List[str],
        intent_labels: List[str],
        reasoning: str,
        confidence: float,
        evidence_hints: Optional[Dict[str, Any]] = None,
    ) -> RoutingDecision:
        """Build a domain-aware routing decision from preferred agent ids."""
        selected_agents = self._get_online_agents_by_id(agent_ids)
        if not selected_agents:
            selected_agents = self._fallback_agents_for_intents(intent_labels)

        return RoutingDecision(
            query=query,
            selected_agents=selected_agents,
            reasoning=reasoning,
            confidence=confidence if selected_agents else 0.4,
            requires_coordination=len(selected_agents) > 1,
            intent_labels=intent_labels,
            task_plan=self._build_task_plan(selected_agents),
            evidence_hints=evidence_hints or {},
        )

    def _get_online_agents_by_id(self, agent_ids: List[str]) -> List[AgentInfo]:
        """Return online agents matching ids in the requested order."""
        selected_agents = []
        for agent_id in agent_ids:
            agent = self.registry.get_agent(agent_id)
            if agent and agent.status.value == "online":
                selected_agents.append(agent)
        return selected_agents

    def _fallback_agents_for_intents(self, intent_labels: List[str]) -> List[AgentInfo]:
        """Fallback to capability matching when preferred ids are unavailable."""
        capability_by_intent = {
            "logistics_tracking": ["order", "tracking", "status"],
            "logistics_delay": ["order", "tracking", "status"],
            "refund_dispute": ["billing", "payment", "pricing"],
            "complaint_triage": ["fault_diagnosis", "emergency", "support"],
            "refund": ["billing", "payment", "pricing"],
            "product_quality": ["device_health", "maintenance"],
            "complaint": ["maintenance", "support"],
            "issue_diagnosis": ["fault_diagnosis", "troubleshooting", "support"],
            "aftersales_operations": ["analytics", "reporting", "energy"],
            "compensation_cost": ["cost_optimization", "energy"],
            "ticket_forecast": ["forecast", "scheduling", "load"],
        }
        selected_agents: List[AgentInfo] = []
        for intent in intent_labels:
            for capability in capability_by_intent.get(intent, []):
                for agent in self.registry.get_agents_by_capability(capability):
                    if agent not in selected_agents:
                        selected_agents.append(agent)
        return selected_agents

    def _build_task_plan(self, agents: List[AgentInfo]) -> List[Dict[str, Any]]:
        """Create a human-readable task plan for selected agents."""
        task_plan = []
        for index, agent in enumerate(agents, start=1):
            task_plan.append({
                "step": index,
                "agent_id": agent.id,
                "agent_name": self._display_agent_name(agent.id, agent.name),
                "task": self.agent_task_templates.get(
                    agent.id,
                    f"调用 {self._display_agent_name(agent.id, agent.name)} 处理其擅长的业务能力",
                ),
            })
        return task_plan

    @staticmethod
    def _display_agent_name(agent_id: str, fallback_name: str = "") -> str:
        """Return the customer-facing Chinese display name for an agent."""
        return AGENT_DISPLAY_NAMES.get(agent_id, fallback_name or agent_id)

    @staticmethod
    def _has_any(text: str, keywords: List[str]) -> bool:
        """Check whether text contains any keyword."""
        return any(keyword in text for keyword in keywords)

    @staticmethod
    def _extract_issue_code(text: str) -> Optional[str]:
        """Extract a Q-series after-sales issue code when present."""
        import re

        match = re.search(r"\bQ\d{3}\b", text.upper())
        return match.group(0) if match else None

    async def _route_with_llm(self, query: str) -> RoutingDecision:
        """Route using LLM for intent understanding."""
        # Get available agents
        available_agents = self.registry.list_agents()
        if not available_agents:
            return RoutingDecision(
                query=query,
                selected_agents=[],
                reasoning="No agents available",
                confidence=0.0,
                intent_labels=[],
                task_plan=[],
                evidence_hints={},
            )

        # Build prompt for LLM
        agent_descriptions = "\n".join([
            f"- {agent.name}: {agent.description} (capabilities: {', '.join(agent.capabilities)})"
            for agent in available_agents
        ])

        prompt = f"""You are a routing agent that selects the best specialized agent(s) to handle a user query.

Available agents:
{agent_descriptions}

User query: {query}

Analyze the query and select the most appropriate agent(s).
If the query requires multiple agents, list them in order of importance.
If no agent is suitable, respond with "NONE".

Respond in JSON format:
{{
    "agents": ["agent_name1", "agent_name2"],
    "reasoning": "Brief explanation",
    "confidence": 0.0-1.0,
    "requires_coordination": true/false
}}"""

        try:
            response = await self.llm_client.generate(prompt, max_tokens=300)

            # Parse response
            import json
            result = json.loads(response)

            # Map agent names to AgentInfo
            selected_agents = []
            for agent_name in result.get("agents", []):
                for agent in available_agents:
                    if agent.name.lower() == agent_name.lower():
                        selected_agents.append(agent)
                        break

            return RoutingDecision(
                query=query,
                selected_agents=selected_agents,
                reasoning=result.get("reasoning", "LLM routing"),
                confidence=result.get("confidence", 0.7),
                requires_coordination=result.get("requires_coordination", False),
                intent_labels=result.get("intent_labels", []),
                task_plan=self._build_task_plan(selected_agents),
                evidence_hints=result.get("evidence_hints", {}),
            )

        except Exception as e:
            logger.warning(f"LLM routing failed, falling back to rules: {e}")
            return await self._route_with_rules(query)

    async def get_fallback_agent(self) -> Optional[AgentInfo]:
        """
        Get a fallback agent when no specific agent is available.

        Returns:
            Fallback AgentInfo or None
        """
        # Try to find a general-purpose agent
        fallback_capabilities = ["general", "qa", "support", "assistant"]

        for capability in fallback_capabilities:
            agents = self.registry.get_agents_by_capability(capability)
            if agents:
                return agents[0]

        # Return any available online agent
        all_agents = self.registry.list_agents()
        online_agents = [a for a in all_agents if a.status.value == "online"]
        return online_agents[0] if online_agents else None


class CoordinationStrategy:
    """Strategy for coordinating multiple agents."""

    @staticmethod
    def parallel(agents: List[AgentInfo]) -> List[List[AgentInfo]]:
        """Execute all agents in parallel."""
        return [agents]

    @staticmethod
    def sequential(agents: List[AgentInfo]) -> List[List[AgentInfo]]:
        """Execute agents sequentially."""
        return [[agent] for agent in agents]

    @staticmethod
    def hierarchical(agents: List[AgentInfo], primary_index: int = 0) -> List[List[AgentInfo]]:
        """Execute primary agent first, then others in parallel."""
        if not agents:
            return []

        primary = agents[primary_index]
        others = [a for i, a in enumerate(agents) if i != primary_index]

        result = [[primary]]
        if others:
            result.append(others)

        return result
