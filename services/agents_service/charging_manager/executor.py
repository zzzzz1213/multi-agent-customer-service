"""
Charging Manager Agent Executor.
Handles A2A requests for charging status monitoring.
"""

import logging
import sys
from pathlib import Path

from a2a.server.agent_execution import RequestContext

sys.path.insert(0, str(Path(__file__).parent.parent))

from common.base_executor import BaseAgentExecutor
from .tools.charging_status import ChargingStatusTool

logger = logging.getLogger(__name__)


class ChargingManagerExecutor(BaseAgentExecutor):
    """
    Charging Manager Agent Executor.

    Specializes in:
    - Real-time charging status monitoring
    - Charging time estimation
    - Power and cost tracking
    """

    def __init__(self):
        """Initialize charging manager executor."""
        super().__init__(
            agent_name="订单管家",
            agent_description="查询电商订单、物流轨迹和售后状态",
        )
        self.status_tool = ChargingStatusTool()

    def get_system_prompt(self) -> str:
        """Get system prompt for charging manager."""
        return """你是一个专业的电商订单管家，负责核对订单、物流和售后状态。

你的职责：
1. 查询订单状态、商品信息和支付状态
2. 核对物流轨迹、承诺送达时间和异常原因
3. 判断订单是否满足退款、补偿或催派条件
4. 在物流延迟、签收争议或售后异常时给出处理建议

回答要求：
- 使用清晰、简洁的语言
- 重要数据用醒目的方式呈现
- 对不确定结论保留人工复核口径
- 不要在缺少证据时直接承诺退款

你可以使用以下工具：
- get_status: 获取当前订单和物流状态
"""

    async def process_request(
        self,
        user_message: str,
        context: RequestContext,
    ) -> str:
        """
        Process user request for charging status.

        Args:
            user_message: User's message
            context: Request context

        Returns:
            Response with charging status
        """
        logger.info(f"Processing request: {user_message[:100]}...")

        # Get current order status
        status = await self.status_tool.get_status()

        # Format status as context
        status_info = self.status_tool.format_status(status)

        # Generate response using LLM
        context_info = f"当前订单状态：\n{status_info}"
        response = await self.call_llm(
            user_message=user_message,
            context_info=context_info,
            temperature=0.7,
        )

        return response
