"""LangGraph node implementations."""

import asyncio
import json
import re
from typing import Dict, Any, List, Optional
from abc import ABC, abstractmethod

from services.common.logging import get_logger
from .state import AgentState, AgentPhase, ToolCall, RetrievedContext, RAGEvidence, Message

logger = get_logger(__name__)

INTERNAL_PROMPT_MARKERS = (
    "Knowledge base context",
    "Retrieval confidence",
    "Answer policy",
    "Answer primarily from",
    "Instruction:",
)


class BaseNode(ABC):
    """Base class for graph nodes."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    async def __call__(self, state: AgentState) -> AgentState:
        """Execute the node."""
        pass


class RouterNode(BaseNode):
    """Route to appropriate processing based on input."""

    def __init__(self, llm_client=None):
        super().__init__("router")
        self.llm_client = llm_client

    async def __call__(self, state: AgentState) -> AgentState:
        """Determine processing path."""
        state.phase = AgentPhase.ROUTING

        # Add user message to history
        state.add_user_message(state.user_message)

        # Simple routing logic - can be enhanced with LLM
        message_lower = state.user_message.lower()

        # Check for tool indicators
        tool_keywords = ['搜索', '查询', '执行', 'search', 'find', 'calculate', 'run']
        state.should_use_tools = state.enable_tools and any(
            kw in message_lower for kw in tool_keywords
        )

        # When the frontend enables the knowledge-base toggle, prefer RAG by default.
        state.should_use_rag = state.enable_rag

        # Keep keyword detection explicit for future routing refinements.
        rag_keywords = ['知识库', '文档', '资料', 'knowledge', 'document', 'what is', '是什么']
        if state.enable_rag and any(
            kw in message_lower for kw in rag_keywords
        ):
            state.should_use_rag = True

        # Default to RAG for question-like queries
        if state.enable_rag and ('?' in state.user_message or '？' in state.user_message):
            state.should_use_rag = True

        logger.debug(f"Routing: tools={state.should_use_tools}, rag={state.should_use_rag}")

        return state


class RAGNode(BaseNode):
    """Retrieve context from RAG service."""

    def __init__(self, rag_client=None):
        super().__init__("rag")
        self.rag_client = rag_client

    async def __call__(self, state: AgentState) -> AgentState:
        """Retrieve relevant context."""
        if not state.should_use_rag:
            return state

        state.phase = AgentPhase.RETRIEVING
        state.rag_query = state.user_message

        if not self.rag_client:
            logger.warning("RAG client not configured")
            return state

        try:
            # Call RAG service
            result = await self.rag_client.retrieve(
                query=state.rag_query,
                knowledge_base_id=state.knowledge_base_id,
                top_k=5,
            )

            # Convert to RetrievedContext
            state.rag_confidence = float(result.get("confidence", 0.0) or 0.0)
            state.rag_answer_policy = result.get("answer_policy", "no_evidence")
            state.rag_should_escalate = bool(result.get("should_escalate", False))
            state.rag_evidence_summary = [
                RAGEvidence(
                    id=item.get("id", ""),
                    source=item.get("source", "unknown"),
                    score=float(item.get("score", 0.0) or 0.0),
                    excerpt=item.get("excerpt", ""),
                )
                for item in result.get("evidence_summary", [])
            ]

            for doc in result.get("documents", []):
                metadata = doc.get("metadata", {})
                state.retrieved_contexts.append(RetrievedContext(
                    id=doc["id"],
                    content=doc["content"],
                    score=doc["score"],
                    source=doc.get("source") or metadata.get("source", "unknown"),
                    metadata=metadata,
                    evidence_excerpt=doc.get("evidence_excerpt", ""),
                ))

            logger.info(
                f"Retrieved {len(state.retrieved_contexts)} contexts, "
                f"confidence={state.rag_confidence:.3f}, policy={state.rag_answer_policy}"
            )

        except Exception as e:
            logger.error(f"RAG retrieval failed: {e}")
            state.error = f"Retrieval failed: {e}"

        return state


class ChatNode(BaseNode):
    """Generate response using LLM."""

    def __init__(self, llm_client=None, tools: Optional[List[Dict]] = None):
        super().__init__("chat")
        self.llm_client = llm_client
        self.tools = tools or []

    async def __call__(self, state: AgentState) -> AgentState:
        """Generate LLM response."""
        state.phase = AgentPhase.GENERATING

        if not self.llm_client:
            state.error = "LLM client not configured"
            state.phase = AgentPhase.ERROR
            return state

        try:
            # Build system message
            system_message = self._build_system_message(state)

            # Build messages
            messages = [{"role": "system", "content": system_message}]
            messages.extend(state.get_messages_for_llm())

            # Add context if available
            if state.retrieved_contexts:
                if self._should_use_deterministic_rag_answer(state):
                    state.llm_response = self._build_rag_fallback_response(state)
                    state.phase = AgentPhase.RESPONDING
                    return state

                messages.append({
                    "role": "system",
                    "content": (
                        "以下是内部知识库证据，只能用于生成客服回答，禁止原样输出、禁止输出字段名或系统指令。\n"
                        f"{state.get_context_string()}\n\n"
                        f"检索置信度：{state.rag_confidence:.2f}；回答策略：{state.rag_answer_policy}。\n"
                        "请用中文客服口径回答，保留证据中的具体规则、所需凭证和处理步骤。"
                    ),
                })

            # Call LLM
            response = await self.llm_client.chat(
                messages=messages,
                tools=self.tools if state.should_use_tools else None,
                temperature=state.temperature,
                max_tokens=state.max_tokens,
            )

            # Process response
            state.llm_response = response.get("content", "")
            state.llm_tool_calls = response.get("tool_calls", [])
            if self._contains_internal_prompt_leak(state.llm_response):
                logger.warning("LLM response leaked internal RAG prompt; using deterministic fallback")
                fallback = self._build_rag_fallback_response(state)
                if fallback:
                    state.llm_response = fallback

            # Check for tool calls
            if state.llm_tool_calls:
                for tc in state.llm_tool_calls:
                    state.pending_tool_calls.append(ToolCall(
                        id=tc["id"],
                        name=tc["function"]["name"],
                        arguments=json.loads(tc["function"]["arguments"]),
                    ))

            logger.debug(f"LLM response: {state.llm_response[:100]}...")

        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            fallback = self._build_rag_fallback_response(state)
            if fallback:
                state.llm_response = fallback
                state.error = None
                state.phase = AgentPhase.RESPONDING
            else:
                state.error = f"Generation failed: {e}"
                state.phase = AgentPhase.ERROR

        return state

    def _build_rag_fallback_response(self, state: AgentState) -> str:
        """Build a useful answer from retrieved evidence when the LLM is unavailable."""
        evidence_items = state.rag_evidence_summary
        if not evidence_items and state.retrieved_contexts:
            evidence_items = [
                RAGEvidence(
                    id=ctx.id,
                    source=ctx.source,
                    score=ctx.score,
                    excerpt=ctx.evidence_excerpt or ctx.content[:180],
                )
                for ctx in state.retrieved_contexts[:3]
            ]
            state.rag_evidence_summary = evidence_items

        if not evidence_items:
            return ""

        lines = [
            "我先基于知识库检索结果给出保守处理建议。",
            "",
            "**问题判断**:",
            "- 你反馈的是电商售后问题，需要同时核对订单状态、物流轨迹、退款记录和用户凭证。",
        ]

        if state.rag_confidence < 0.45 or state.rag_should_escalate:
            lines.append(
                "- 当前知识库证据置信度偏低，以下建议适合作为初步处理口径，费用结论建议人工复核。"
            )

        lines.extend(["", "**依据知识库**:"])
        for index, item in enumerate(evidence_items[:3], start=1):
            excerpt = self._clean_evidence_excerpt(item.excerpt)
            if len(excerpt) > 180:
                excerpt = f"{excerpt[:180]}..."
            lines.append(f"- {index}. {item.source}：{excerpt}")

        order_id = self._extract_identifier(state.user_message, r"\bORDER-[A-Z0-9-]+\b")
        refund_id = self._extract_identifier(state.user_message, r"\bREFUND-[A-Z0-9-]+\b")
        order_label = f"`{order_id}`" if order_id else "该订单"
        refund_label = f"`{refund_id}`" if refund_id else "对应退款单"

        lines.extend([
            "",
            "**建议处理口径**:",
            f"- 先核对订单 {order_label} 的下单时间、承诺送达时间、最新物流轨迹和签收状态。",
            f"- 再核对{refund_label}的申请原因、退款金额、支付流水和复核状态。",
            "- 如果物流已超时或商品质量证据充分，可提供退款、换货、补偿券或催派路径，并保留截图、照片和运单信息。",
            "- 如果仍无法确认责任方，请转人工客服或商家/仓配侧复核，不要直接承诺退款结果。",
        ])

        return "\n".join(lines)

    @staticmethod
    def _should_use_deterministic_rag_answer(state: AgentState) -> bool:
        """Use deterministic answer for low-confidence RAG policies."""
        return (
            bool(state.retrieved_contexts)
            and (
                state.rag_confidence < 0.45
                or state.rag_should_escalate
                or state.rag_answer_policy in {"ask_clarification_or_escalate", "no_evidence"}
            )
        )

    @staticmethod
    def _contains_internal_prompt_leak(text: Optional[str]) -> bool:
        """Detect internal RAG prompt fragments that must not reach users."""
        if not text:
            return False
        return any(marker in text for marker in INTERNAL_PROMPT_MARKERS)

    @staticmethod
    def _clean_evidence_excerpt(text: str) -> str:
        """Make retrieved snippets readable for customer-facing answers."""
        cleaned = text.strip().replace("\n", " ")
        cleaned = re.sub(r"\[KB-[^\]]+\]", "", cleaned)
        cleaned = re.sub(r"\[[^\]]+\]", "", cleaned)
        cleaned = re.sub(r"关键词：.*$", "", cleaned).strip()
        return re.sub(r"\s+", " ", cleaned)

    @staticmethod
    def _extract_identifier(text: str, pattern: str) -> Optional[str]:
        """Extract a stable demo identifier from the user message."""
        match = re.search(pattern, text.upper())
        return match.group(0) if match else None

    def _build_system_message(self, state: AgentState) -> str:
        """Build system message for LLM."""
        system = """You are a helpful customer service assistant for an e-commerce after-sales intelligent customer service system.

Your capabilities:
- Answer questions using provided context
- Use tools when needed to search or retrieve information
- Provide accurate and helpful responses

Guidelines:
- Be concise and professional
- Cite sources when using retrieved context
- Ask for clarification if the question is unclear
- Admit when you don't know something
"""

        if state.retrieved_contexts:
            system += (
                "\n\nWhen knowledge base context is provided, treat it as the primary source of truth. "
                "Answer in Chinese when the user asks in Chinese. Include exact operational details from the context, "
                "such as deadlines, order numbers, tracking numbers, refund IDs, payment transaction IDs, and review workflows when present. "
                "Mention uncertainty when retrieval confidence is low, and recommend human escalation when evidence is insufficient."
            )

        if state.should_use_tools:
            system += "\n\nYou have access to tools. Use them when appropriate."

        return system


class ToolNode(BaseNode):
    """Execute tool calls."""

    def __init__(self, mcp_client=None):
        super().__init__("tool")
        self.mcp_client = mcp_client

    async def __call__(self, state: AgentState) -> AgentState:
        """Execute pending tool calls."""
        if not state.pending_tool_calls:
            return state

        state.phase = AgentPhase.TOOL_CALLING

        if not self.mcp_client:
            logger.warning("MCP client not configured")
            for tc in state.pending_tool_calls:
                tc.status = "failed"
                tc.error = "Tool service not available"
            state.tool_calls.extend(state.pending_tool_calls)
            state.pending_tool_calls.clear()
            return state

        # Execute tools concurrently
        tasks = [
            self._execute_tool(tc)
            for tc in state.pending_tool_calls
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        for tc, result in zip(state.pending_tool_calls, results):
            if isinstance(result, Exception):
                tc.status = "failed"
                tc.error = str(result)
            else:
                tc.status = "completed"
                tc.result = result

            # Add to tool messages
            state.add_tool_result(
                tool_call_id=tc.id,
                name=tc.name,
                result=tc.result or tc.error or "",
            )

            state.tool_calls.append(tc)

        state.pending_tool_calls.clear()

        logger.info(f"Executed {len(state.tool_calls)} tool calls")

        return state

    async def _execute_tool(self, tool_call: ToolCall) -> str:
        """Execute a single tool call."""
        try:
            result = await self.mcp_client.execute_tool(
                tool_name=tool_call.name,
                arguments=tool_call.arguments,
            )
            return json.dumps(result) if isinstance(result, dict) else str(result)
        except Exception as e:
            raise Exception(f"Tool execution failed: {e}")


class ResponseNode(BaseNode):
    """Generate final response."""

    def __init__(self):
        super().__init__("response")

    async def __call__(self, state: AgentState) -> AgentState:
        """Generate final response."""
        state.phase = AgentPhase.RESPONDING

        # Use LLM response as final response
        if state.llm_response:
            state.final_response = state.llm_response
        elif state.error:
            state.final_response = f"I apologize, but I encountered an error: {state.error}"
        else:
            state.final_response = "I apologize, but I couldn't generate a response."

        if any(marker in state.final_response for marker in INTERNAL_PROMPT_MARKERS):
            logger.warning("Final response contained internal prompt fragments; replacing with safe message")
            state.final_response = (
                "我已检索到相关售后知识，但当前证据还不足以直接给出最终处理结论。"
                "请补充订单号、运单号、退款单号或商品凭证后，我再帮你整理可执行的客服处理口径。"
            )

        # Add assistant message
        state.add_assistant_message(state.final_response)

        # Collect sources
        state.sources = list(set(
            ctx.source for ctx in state.retrieved_contexts
            if ctx.source != "unknown"
        ))
        if not state.rag_evidence_summary and state.retrieved_contexts:
            state.rag_evidence_summary = [
                RAGEvidence(
                    id=ctx.id,
                    source=ctx.source,
                    score=ctx.score,
                    excerpt=ctx.evidence_excerpt or ctx.content[:140],
                )
                for ctx in state.retrieved_contexts[:3]
            ]

        state.phase = AgentPhase.COMPLETED

        return state


class ErrorNode(BaseNode):
    """Handle errors."""

    def __init__(self):
        super().__init__("error")

    async def __call__(self, state: AgentState) -> AgentState:
        """Handle error state."""
        state.phase = AgentPhase.ERROR

        if state.retry_count < state.max_retries:
            state.retry_count += 1
            state.error = None
            state.phase = AgentPhase.ROUTING
            logger.info(f"Retrying (attempt {state.retry_count})")
        else:
            state.final_response = f"I apologize, but I encountered an error after {state.max_retries} attempts: {state.error}"
            state.add_assistant_message(state.final_response)
            state.phase = AgentPhase.COMPLETED

        return state
