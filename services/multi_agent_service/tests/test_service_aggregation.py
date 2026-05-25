"""Tests for deterministic multi-agent response aggregation."""

import pytest

from services.multi_agent_service.a2a.client import A2AResponse, TaskState
from services.multi_agent_service.service import MultiAgentService


@pytest.mark.asyncio
async def test_structured_summary_includes_task_plan_and_evidence_hints():
    service = MultiAgentService(registry=None, routing_agent=None, a2a_client=None)

    message = await service._aggregate_responses(
        query="物流超时且退款有争议，帮我同时分析订单、退款和投诉升级",
        responses=[
            A2AResponse(
                task_id="task-1",
                agent_id="charging-manager",
                agent_name="Charging Manager",
                result="订单 ORDER-DELAYED-001 当前为物流延迟。",
                state=TaskState.COMPLETED,
                latency_ms=12,
            ),
            A2AResponse(
                task_id="task-2",
                agent_id="billing-advisor",
                agent_name="Billing Advisor",
                result="退款单 REFUND-DISPUTE-001 处于待复核状态。",
                state=TaskState.COMPLETED,
                latency_ms=10,
            ),
            A2AResponse(
                task_id="task-3",
                agent_id="emergency-support",
                agent_name="Emergency Support",
                result="Q005 表示退款争议，建议保留订单号、运单截图和支付流水。",
                state=TaskState.COMPLETED,
                latency_ms=9,
            ),
        ],
        requires_coordination=True,
        task_plan=[
            {
                "step": 1,
                "agent_id": "charging-manager",
                "agent_name": "Charging Manager",
                "task": "查询订单和物流状态",
            },
            {
                "step": 2,
                "agent_id": "billing-advisor",
                "agent_name": "Billing Advisor",
                "task": "核对退款和支付复核流程",
            },
        ],
        evidence_hints={
            "order_id": "ORDER-DELAYED-001",
            "refund_id": "REFUND-DISPUTE-001",
            "issue_code": "Q005",
        },
    )

    assert "多智能体协作处理结果" in message
    assert "ORDER-DELAYED-001" in message
    assert "REFUND-DISPUTE-001" in message
    assert "订单管家" in message
    assert "退款顾问" in message
    assert "Charging Manager" not in message
    assert "Billing Advisor" not in message
    assert "退款" in message
    assert "升级条件" in message


@pytest.mark.asyncio
async def test_single_successful_response_remains_unchanged():
    service = MultiAgentService(registry=None, routing_agent=None, a2a_client=None)

    message = await service._aggregate_responses(
        query="帮我查这个订单的物流轨迹",
        responses=[
            A2AResponse(
                task_id="task-1",
                agent_id="travel-assistant",
                agent_name="Travel Assistant",
                result="订单 ORDER-DELAYED-001 到达上海转运中心，预计延迟 24 小时。",
                state=TaskState.COMPLETED,
            )
        ],
        requires_coordination=False,
    )

    assert message == "订单 ORDER-DELAYED-001 到达上海转运中心，预计延迟 24 小时。"
