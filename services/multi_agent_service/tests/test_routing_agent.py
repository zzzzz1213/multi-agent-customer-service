"""Tests for e-commerce after-sales multi-agent routing."""

import pytest

from services.multi_agent_service.routing.agent_registry import AgentInfo, AgentRegistry, AgentStatus
from services.multi_agent_service.routing.routing_agent import RoutingAgent


def _register_online_agents(registry: AgentRegistry):
    agents = [
        AgentInfo(
            id="travel-assistant",
            name="Travel Assistant",
            description="Logistics tracking",
            capabilities=["order", "tracking", "status", "navigation", "assistant"],
            url="http://travel-assistant:9101",
            status=AgentStatus.ONLINE,
        ),
        AgentInfo(
            id="charging-manager",
            name="Charging Manager",
            description="Order status",
            capabilities=["order", "tracking", "status", "session"],
            url="http://charging-manager:9002",
            status=AgentStatus.ONLINE,
        ),
        AgentInfo(
            id="billing-advisor",
            name="Billing Advisor",
            description="Billing support",
            capabilities=["billing", "payment", "pricing"],
            url="http://billing-advisor:9003",
            status=AgentStatus.ONLINE,
        ),
        AgentInfo(
            id="emergency-support",
            name="Emergency Support",
            description="Complaint support",
            capabilities=["support", "troubleshooting", "fault_diagnosis", "emergency"],
            url="http://emergency-support:9004",
            status=AgentStatus.ONLINE,
        ),
        AgentInfo(
            id="maintenance-expert",
            name="Maintenance Expert",
            description="Product quality",
            capabilities=["maintenance", "device_health", "support"],
            url="http://maintenance-expert:9006",
            status=AgentStatus.ONLINE,
        ),
        AgentInfo(
            id="data-analyst",
            name="Data Analyst",
            description="After-sales analytics",
            capabilities=["analytics", "reporting", "energy", "data"],
            url="http://data-analyst:9005",
            status=AgentStatus.ONLINE,
        ),
        AgentInfo(
            id="energy-advisor",
            name="Energy Advisor",
            description="Cost optimization",
            capabilities=["energy", "cost_optimization", "pricing"],
            url="http://energy-advisor:9007",
            status=AgentStatus.ONLINE,
        ),
        AgentInfo(
            id="scheduling-advisor",
            name="Scheduling Advisor",
            description="Load forecast",
            capabilities=["scheduling", "forecast", "load"],
            url="http://scheduling-advisor:9008",
            status=AgentStatus.ONLINE,
        ),
    ]

    for agent in agents:
        registry.register_agent(agent)


@pytest.fixture
def routing_agent():
    registry = AgentRegistry()
    _register_online_agents(registry)
    return RoutingAgent(registry)


@pytest.mark.asyncio
async def test_logistics_delay_refund_dispute_routes_to_three_agents(routing_agent):
    decision = await routing_agent.route("ORDER-DELAYED-001 物流超时还没收到货，用户要退款和补偿，帮我协同处理")

    assert [agent.id for agent in decision.selected_agents] == [
        "charging-manager",
        "billing-advisor",
        "emergency-support",
    ]
    assert decision.requires_coordination is True
    assert decision.intent_labels == [
        "logistics_delay",
        "refund_dispute",
        "complaint_triage",
    ]
    assert decision.evidence_hints["order_id"] == "ORDER-DELAYED-001"
    assert decision.evidence_hints["refund_id"] == "REFUND-DISPUTE-001"
    assert len(decision.task_plan) == 3


@pytest.mark.asyncio
async def test_logistics_tracking_routes_to_order_manager(routing_agent):
    decision = await routing_agent.route("帮我查 ORDER-DELAYED-001 的物流轨迹和预计送达")

    assert [agent.id for agent in decision.selected_agents] == ["charging-manager"]
    assert decision.requires_coordination is False
    assert decision.intent_labels == ["logistics_tracking"]
    assert decision.evidence_hints["order_id"] == "ORDER-DELAYED-001"


@pytest.mark.asyncio
async def test_product_quality_routes_to_maintenance_expert(routing_agent):
    decision = await routing_agent.route("SKU-QUALITY-001 商品质量问题，用户投诉要求升级处理")

    assert [agent.id for agent in decision.selected_agents] == [
        "maintenance-expert",
        "emergency-support",
    ]
    assert decision.evidence_hints["sku_id"] == "SKU-QUALITY-001"
    assert "product_quality" in decision.intent_labels


@pytest.mark.asyncio
async def test_aftersales_operations_routes_to_operations_agents(routing_agent):
    decision = await routing_agent.route("生成本周售后率、退款率和客服工单排班建议")

    assert [agent.id for agent in decision.selected_agents] == [
        "data-analyst",
        "energy-advisor",
        "scheduling-advisor",
    ]
    assert decision.evidence_hints["ticket_id"] == "TICKET-AFTERSALE-001"
    assert "ticket_forecast" in decision.intent_labels
