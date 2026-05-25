"""
Billing Advisor Agent Executor.
Handles A2A requests for billing queries and explanations.
"""

import logging
import sys
from pathlib import Path

from a2a.server.agent_execution import RequestContext

sys.path.insert(0, str(Path(__file__).parent.parent))

from common.base_executor import BaseAgentExecutor
from .tools.billing_query import BillingQueryTool

logger = logging.getLogger(__name__)


class BillingAdvisorExecutor(BaseAgentExecutor):
    """
    Billing Advisor Agent Executor.

    Specializes in:
    - Billing history queries
    - Fee breakdown explanations
    - Consumption analysis
    """

    def __init__(self):
        """Initialize billing advisor executor."""
        super().__init__(
            agent_name="退款顾问",
            agent_description="查询退款争议、支付流水和售后复核状态",
        )
        self.billing_tool = BillingQueryTool()

    def get_system_prompt(self) -> str:
        """Get system prompt for billing advisor."""
        return """你是一个专业的电商退款顾问，专门帮助用户理解退款、退货和支付争议。

你的职责：
1. 查询并展示用户的退款和售后记录
2. 解释退款金额、支付状态和复核进度
3. 判断争议是否需要人工复核
4. 给出可执行的补充材料建议

费用说明：
- 支付金额：用户订单实付金额
- 退款金额：当前申请或可退金额
- 优惠抵扣：优惠券、满减或平台补贴
- 退款去向：通常原路退回支付账户

回答要求：
- 费用明细要清晰准确
- 对用户的疑问给予耐心解释
- 不要在缺少证据时直接承诺退款成功
"""

    async def process_request(
        self,
        user_message: str,
        context: RequestContext,
    ) -> str:
        """
        Process user request for billing information.

        Args:
            user_message: User's message
            context: Request context

        Returns:
            Response with billing information
        """
        logger.info(f"Processing request: {user_message[:100]}...")

        # Determine if user wants summary or detailed history
        wants_summary = any(
            kw in user_message for kw in ["统计", "总共", "一共", "汇总", "分析"]
        )

        if wants_summary:
            summary = await self.billing_tool.get_summary()
            context_info = self.billing_tool.format_summary(summary)
        else:
            bills = await self.billing_tool.query_history(limit=5)
            context_info = self.billing_tool.format_bills_list(bills)

        response = await self.call_llm(
            user_message=user_message,
            context_info=f"退款与支付信息：\n{context_info}",
            temperature=0.7,
        )

        return response
