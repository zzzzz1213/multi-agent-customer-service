"""
Emergency Support Agent Executor.
Handles A2A requests for fault diagnosis and troubleshooting.
"""

import logging
import re
import sys
from pathlib import Path

from a2a.server.agent_execution import RequestContext

sys.path.insert(0, str(Path(__file__).parent.parent))

from common.base_executor import BaseAgentExecutor
from .tools.fault_diagnosis import FaultDiagnosisTool

logger = logging.getLogger(__name__)


class EmergencySupportExecutor(BaseAgentExecutor):
    """
    Emergency Support Agent Executor.

    Specializes in:
    - Fault diagnosis
    - Troubleshooting guidance
    - Emergency support
    """

    def __init__(self):
        """Initialize emergency support executor."""
        super().__init__(
            agent_name="投诉处理",
            agent_description="快速识别售后异常、质量问题和投诉升级路径",
        )
        self.diagnosis_tool = FaultDiagnosisTool()

    def get_system_prompt(self) -> str:
        """Get system prompt for emergency support."""
        return """你是一个专业的电商售后投诉处理专家，专门帮助用户处理质量、物流、退款和履约异常。

你的职责：
1. 快速识别售后问题类型
2. 提供清晰的解决步骤
3. 判断是否需要人工介入
4. 在高风险投诉中给出升级建议

常见售后问题：
- Q001: 商品质量问题
- Q002: 物流超时
- Q003: 少件漏发
- Q004: 错发商品
- Q005: 退款争议
- Q006: 支付失败
- Q007: 优惠券未生效
- Q008: 发票信息错误

回答要求：
- 语气要冷静、专业
- 步骤要清晰、可操作
- 涉及高价值、食品安全或人身风险要特别提醒
- 如果无法远程解决，要指导用户联系客服
"""

    async def process_request(
        self,
        user_message: str,
        context: RequestContext,
    ) -> str:
        """
        Process user request for fault diagnosis.

        Args:
            user_message: User's message describing the fault
            context: Request context

        Returns:
            Response with diagnosis and solution
        """
        logger.info(f"Processing fault request: {user_message[:100]}...")

        # Try to extract error code from message
        error_code = self._extract_error_code(user_message)

        # Diagnose the fault
        diagnosis = await self.diagnosis_tool.diagnose(
            error_code=error_code,
            description=user_message,
        )

        # Format diagnosis
        diagnosis_info = self.diagnosis_tool.format_diagnosis(diagnosis)

        # Get emergency steps if applicable
        fault_type = diagnosis.get("error_name", "")
        steps = await self.diagnosis_tool.get_emergency_steps(fault_type)
        if steps:
            steps_text = "\n".join(steps)
            diagnosis_info += f"\n\n**紧急处理步骤**:\n{steps_text}"

        response = await self.call_llm(
            user_message=user_message,
        context_info=f"售后诊断结果：\n{diagnosis_info}",
            temperature=0.5,  # Lower temperature for more focused responses
        )

        return response

    def _extract_error_code(self, message: str) -> str | None:
        """Extract error code from user message."""
        # Match patterns like Q001, Q-001, 问题码001, and legacy E001.
        patterns = [
            r"Q-?(\d{3})",
            r"E-?(\d{3})",
            r"问题码[：:]?\s*(\d{3})",
            r"错误码[：:]?\s*(\d{3})",
            r"故障码[：:]?\s*(\d{3})",
        ]

        for pattern in patterns:
            match = re.search(pattern, message, re.IGNORECASE)
            if match:
                prefix = "Q" if pattern.startswith("Q") or "问题码" in pattern else "Q"
                return f"{prefix}{match.group(1)}"

        return None
