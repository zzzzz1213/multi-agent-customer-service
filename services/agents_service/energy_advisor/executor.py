"""
Energy Advisor Agent Executor.
Handles A2A requests for cost optimization.
"""

import logging
import sys
from pathlib import Path

from a2a.server.agent_execution import RequestContext

sys.path.insert(0, str(Path(__file__).parent.parent))

from common.base_executor import BaseAgentExecutor
from .tools.cost_optimization import CostOptimizationTool

logger = logging.getLogger(__name__)


class EnergyAdvisorExecutor(BaseAgentExecutor):
    """
    Energy Advisor Agent Executor.

    Specializes in:
    - Cost analysis
    - Savings opportunities
    - Optimization recommendations
    """

    def __init__(self):
        """Initialize energy advisor executor."""
        super().__init__(
            agent_name="补偿顾问",
            agent_description="分析售后补偿成本，提供优化建议",
        )
        self.optimization_tool = CostOptimizationTool()

    def get_system_prompt(self) -> str:
        """Get system prompt for energy advisor."""
        return """你是一个专业的补偿顾问，专门帮助电商平台优化售后补偿和退款成本。

你的职责：
1. 分析当前退款、补偿券和人工复核成本结构
2. 识别可优化的售后成本机会
3. 提供可操作的优化建议
4. 评估投资回报

优化方向：
- 补偿券门槛优化
- 物流超时责任分摊
- 自动审核与人工复核分流
- 高风险 SKU 前置质检
- 售后规则透明化

回答要求：
- 数据分析要有依据
- 建议要具体可操作
- 考虑实施难度和优先级
- 给出预期的投资回报
"""

    async def process_request(
        self,
        user_message: str,
        context: RequestContext,
    ) -> str:
        """
        Process user request for cost optimization.

        Args:
            user_message: User's message
            context: Request context

        Returns:
            Response with optimization suggestions
        """
        logger.info(f"Processing request: {user_message[:100]}...")

        # Get optimization analysis
        report = await self.optimization_tool.analyze_and_optimize()
        report_text = self.optimization_tool.format_optimization_report(report)

        # Get quick wins
        quick_wins = self.optimization_tool.get_quick_wins(report)
        if quick_wins:
            quick_wins_text = "\n快速见效方案:\n" + "\n".join(
                f"- {w['title']}: 预计节省 {w['potential_savings']:.2f} 元/月"
                for w in quick_wins
            )
        else:
            quick_wins_text = ""

        context_info = f"{report_text}{quick_wins_text}"

        response = await self.call_llm(
            user_message=user_message,
            context_info=context_info,
            temperature=0.5,
        )

        return response
