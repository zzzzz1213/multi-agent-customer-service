"""
After-sales Issue Diagnosis Tool.
Provides e-commerce complaint and exception handling solutions.
"""

import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.mock_data import ChargingMockData

logger = logging.getLogger(__name__)


class FaultDiagnosisTool:
    """
    Tool for diagnosing after-sales issues.

    Provides issue identification, root cause analysis, and handling paths.
    """

    def __init__(self):
        """Initialize fault diagnosis tool."""
        self.mock_data = ChargingMockData()

        # Common issue keywords mapping to after-sales codes
        self.fault_keywords = {
            "质量": "Q001",
            "坏": "Q001",
            "破损": "Q001",
            "延迟": "Q002",
            "超时": "Q002",
            "物流": "Q002",
            "少件": "Q003",
            "漏发": "Q003",
            "错发": "Q004",
            "发错": "Q004",
            "退款": "Q005",
            "仅退款": "Q005",
            "支付": "Q006",
            "付款": "Q006",
            "优惠券": "Q007",
            "发票": "Q008",
        }

    async def diagnose(
        self,
        error_code: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Diagnose an after-sales issue.

        Args:
            error_code: Optional issue code (e.g., "Q001")
            description: Optional issue description

        Returns:
            Issue diagnosis and solution
        """
        # If no error code, try to infer from description
        if not error_code and description:
            error_code = self._infer_error_code(description)

        if not error_code:
            error_code = "Q000"  # Unknown issue

        logger.info(f"Diagnosing fault: {error_code}")
        return self.mock_data.get_fault_solution(error_code)

    def _infer_error_code(self, description: str) -> Optional[str]:
        """Infer error code from description keywords."""
        for keyword, code in self.fault_keywords.items():
            if keyword in description:
                return code
        return None

    def get_all_error_codes(self) -> List[Dict[str, str]]:
        """Get list of all known error codes and names."""
        return [
            {"code": code, "name": info["name"]}
            for code, info in self.mock_data.ERROR_CODES.items()
        ]

    def format_diagnosis(self, diagnosis: Dict[str, Any]) -> str:
        """Format diagnosis result for display."""
        lines = [
            f"**售后问题诊断结果**",
            f"",
            f"**问题代码**: {diagnosis['error_code']}",
            f"**问题类型**: {diagnosis['error_name']}",
            f"**严重程度**: {diagnosis.get('severity', '未知')}",
            f"",
            f"**解决方案**:",
            f"{diagnosis['solution']}",
            f"",
            f"**预计处理时间**: {diagnosis.get('estimated_fix_time', '未知')}",
        ]

        if diagnosis.get("need_support"):
            lines.extend([
                f"",
                f"**需要人工支持**",
                f"客服电话: {diagnosis.get('support_phone', '400-xxx-xxxx')}",
            ])

        return "\n".join(lines)

    async def get_emergency_steps(self, fault_type: str) -> List[str]:
        """Get emergency handling steps for common faults."""
        emergency_steps = {
            "商品质量问题": [
                "1. 引导用户上传商品照片、外包装照片和问题视频",
                "2. 核对商品是否仍在售后保障期内",
                "3. 判断优先走换货、维修还是退款",
                "4. 涉及安全或高价值商品时转人工复核",
            ],
            "物流超时": [
                "1. 核对承诺送达时间和最新物流轨迹",
                "2. 判断是否已超过平台超时补偿规则",
                "3. 可提供继续等待、催派或申请退款选项",
                "4. 高价值或长时间无轨迹订单转人工跟进",
            ],
            "支付失败": [
                "1. 检查账户余额是否充足",
                "2. 确认支付方式是否有效",
                "3. 尝试更换支付方式",
                "4. 检查网络连接",
                "5. 如果问题持续，联系客服处理",
            ],
            "退款争议": [
                "1. 核对退款原因、订单状态和物流责任",
                "2. 查看是否已拒收、退回或签收",
                "3. 核对支付流水和退款去向",
                "4. 证据不足时进入人工复核",
            ],
        }

        return emergency_steps.get(fault_type, [
            "1. 记录订单号、问题现象和用户诉求",
            "2. 收集照片、视频、物流轨迹或支付流水",
            "3. 根据售后规则判断是否需要人工复核",
        ])
