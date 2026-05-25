"""Tests for single-agent RAG prompt-safety behavior."""

import pytest

from services.single_agent_service.agent.nodes import ChatNode
from services.single_agent_service.agent.state import AgentState, RetrievedContext, RAGEvidence


class FakeLLMClient:
    def __init__(self, content: str):
        self.content = content
        self.called = False

    async def chat(self, **kwargs):
        self.called = True
        return {"content": self.content, "tool_calls": []}


def _state_with_rag(confidence: float = 0.25, policy: str = "ask_clarification_or_escalate") -> AgentState:
    state = AgentState(
        user_message="ORDER-DELAYED-001 物流超时还没收到货，用户要求退款，帮我查处理口径",
        enable_rag=True,
    )
    state.rag_confidence = confidence
    state.rag_answer_policy = policy
    state.rag_should_escalate = policy == "ask_clarification_or_escalate"
    state.retrieved_contexts = [
        RetrievedContext(
            id="KB-ORDER-001",
            content="订单超过承诺送达时间且物流轨迹长时间未更新时，客服应先核对订单号、承诺送达时间、运单号和最新轨迹，再提供催派、继续等待、补偿券或退款申请入口。",
            score=0.005,
            source="KB-ORDER-001",
        )
    ]
    state.rag_evidence_summary = [
        RAGEvidence(
            id="KB-ORDER-001",
            source="KB-ORDER-001",
            score=0.005,
            excerpt="物流超时应核对订单号、承诺送达时间、运单号和最新轨迹。",
        )
    ]
    state.add_user_message(state.user_message)
    return state


@pytest.mark.asyncio
async def test_low_confidence_rag_uses_deterministic_customer_answer():
    llm_client = FakeLLMClient("should not be used")
    node = ChatNode(llm_client=llm_client)

    state = await node(_state_with_rag())

    assert not llm_client.called
    assert "我先基于知识库检索结果给出保守处理建议" in state.llm_response
    assert "ORDER-DELAYED-001" in state.llm_response
    assert "Knowledge base context" not in state.llm_response
    assert "Retrieval confidence" not in state.llm_response
    assert "Answer policy" not in state.llm_response
    assert "score" not in state.llm_response.lower()


@pytest.mark.asyncio
async def test_prompt_leak_from_llm_is_replaced_with_safe_answer():
    llm_client = FakeLLMClient(
        "Knowledge base context: [1] Source: KB-ORDER-001\nRetrieval confidence: 0.25."
    )
    node = ChatNode(llm_client=llm_client)

    state = await node(_state_with_rag(confidence=0.9, policy="answer_with_evidence"))

    assert llm_client.called
    assert "我先基于知识库检索结果给出保守处理建议" in state.llm_response
    assert "Knowledge base context" not in state.llm_response
    assert "Retrieval confidence" not in state.llm_response
