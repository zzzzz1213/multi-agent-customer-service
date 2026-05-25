"""
Maintenance Expert Agent Executor.
Handles A2A requests for product quality evidence review.
"""

import logging
import sys
from pathlib import Path

from a2a.server.agent_execution import RequestContext

sys.path.insert(0, str(Path(__file__).parent.parent))

from common.base_executor import BaseAgentExecutor
from .tools.device_health import DeviceHealthTool

logger = logging.getLogger(__name__)


class MaintenanceExpertExecutor(BaseAgentExecutor):
    """
    Maintenance Expert Agent Executor.

    Specializes in:
    - Product quality evidence review
    - Complaint risk assessment
    - After-sales material guidance
    """

    def __init__(self):
        """Initialize maintenance expert executor."""
        super().__init__(
            agent_name="质检专家",
            agent_description="检查商品质量证据，判断售后处理优先级",
        )
        self.health_tool = DeviceHealthTool()

    def get_system_prompt(self) -> str:
        """Get system prompt for maintenance expert."""
        return """你是一个专业的质检专家，专门负责电商商品质量证据和售后材料审核。

你的职责：
1. 检查商品质量问题证据是否完整
2. 分析破损、少件、错发或无法使用的责任线索
3. 判断投诉风险和售后优先级
4. 提供补充照片、视频、面单和开箱证据建议

关注指标：
- 证据完整度
- 商品问题严重程度
- 用户投诉风险
- 商家/仓配责任线索

回答要求：
- 质量评估要有依据
- 风险提示要明确
- 售后建议要可操作
- 对紧急情况要重点标注
"""

    async def process_request(
        self,
        user_message: str,
        context: RequestContext,
    ) -> str:
        """
        Process user request for device health check.

        Args:
            user_message: User's message
            context: Request context

        Returns:
            Response with health assessment
        """
        logger.info(f"Processing request: {user_message[:100]}...")

        # Get device health
        health = await self.health_tool.check_health()
        health_report = self.health_tool.format_health_report(health)

        # Get recommendations
        recommendations = self.health_tool.get_maintenance_recommendations(health)
        recommendations_text = "\n".join(f"- {r}" for r in recommendations)

        context_info = (
            f"质量证据报告：\n{health_report}\n\n"
            f"售后建议：\n{recommendations_text}"
        )

        response = await self.call_llm(
            user_message=user_message,
            context_info=context_info,
            temperature=0.5,
        )

        return response
