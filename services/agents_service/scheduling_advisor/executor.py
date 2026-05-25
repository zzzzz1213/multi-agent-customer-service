"""
Scheduling Advisor Agent Executor.
Handles A2A requests for load forecasting and scheduling.
"""

import logging
import sys
from pathlib import Path

from a2a.server.agent_execution import RequestContext

sys.path.insert(0, str(Path(__file__).parent.parent))

from common.base_executor import BaseAgentExecutor
from .tools.load_forecast import LoadForecastTool

logger = logging.getLogger(__name__)


class SchedulingAdvisorExecutor(BaseAgentExecutor):
    """
    Scheduling Advisor Agent Executor.

    Specializes in:
    - Load forecasting
    - Scheduling optimization
    - Peak-valley balancing
    """

    def __init__(self):
        """Initialize scheduling advisor executor."""
        super().__init__(
            agent_name="排班顾问",
            agent_description="预测售后工单量，优化客服排班计划",
        )
        self.forecast_tool = LoadForecastTool()

    def get_system_prompt(self) -> str:
        """Get system prompt for scheduling advisor."""
        return """你是一个专业的排班顾问，专门负责电商售后工单预测和客服排班优化。

你的职责：
1. 预测未来售后工单量
2. 识别客服高峰和低谷时段
3. 提供排班和质检资源调度建议
4. 帮助平衡服务效率和用户体验

关注指标：
- 工单量预测曲线
- 高峰时段分布
- 客服排班策略
- 人工复核分流策略

回答要求：
- 预测要有置信度说明
- 建议要可执行
- 考虑客服人力约束
- 兼顾用户体验
"""

    async def process_request(
        self,
        user_message: str,
        context: RequestContext,
    ) -> str:
        """
        Process user request for load forecasting.

        Args:
            user_message: User's message
            context: Request context

        Returns:
            Response with forecast and scheduling advice
        """
        logger.info(f"Processing request: {user_message[:100]}...")

        # Determine forecast horizon
        hours = 24
        if any(kw in user_message for kw in ["今天", "12小时"]):
            hours = 12
        elif any(kw in user_message for kw in ["48小时", "两天"]):
            hours = 48

        # Generate forecast
        forecast = await self.forecast_tool.forecast(hours=hours)
        forecast_text = self.forecast_tool.format_forecast(forecast)

        # Get scheduling advice
        advice = self.forecast_tool.get_scheduling_advice(forecast)
        advice_text = "\n调度建议:\n" + "\n".join(f"- {a}" for a in advice)

        context_info = f"{forecast_text}\n{advice_text}"

        response = await self.call_llm(
            user_message=user_message,
            context_info=context_info,
            temperature=0.5,
        )

        return response
