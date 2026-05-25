"""
Refund Query Tool.
Provides e-commerce refund and payment dispute records.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.mock_data import ChargingMockData

logger = logging.getLogger(__name__)


class BillingQueryTool:
    """
    Tool for querying after-sales refund information.

    Provides refund records, payment status, and review progress.
    """

    def __init__(self):
        """Initialize billing query tool."""
        self.mock_data = ChargingMockData()

    async def query_history(
        self,
        user_id: str = "default_user",
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Query billing history.

        Args:
            user_id: User identifier
            limit: Maximum number of records

        Returns:
            List of billing records
        """
        logger.info(f"Querying billing history for user: {user_id}, limit: {limit}")
        return self.mock_data.generate_billing_history(user_id, limit)

    async def get_summary(
        self,
        user_id: str = "default_user",
        limit: int = 30,
    ) -> Dict[str, Any]:
        """
        Get billing summary statistics.

        Args:
            user_id: User identifier
            limit: Number of records to analyze

        Returns:
            Summary statistics
        """
        bills = await self.query_history(user_id, limit)

        total_amount = sum(b["total_amount"] for b in bills)
        total_refund = sum(b.get("refund_amount", 0) for b in bills)
        total_sessions = len(bills)

        return {
            "total_amount": round(total_amount, 2),
            "total_refund_amount": round(total_refund, 2),
            "total_sessions": total_sessions,
            "avg_amount_per_session": round(total_amount / total_sessions, 2) if total_sessions else 0,
            "avg_refund_amount": round(total_refund / total_sessions, 2) if total_sessions else 0,
            "refund_ratio": round(total_refund / total_amount, 2) if total_amount else 0,
        }

    def format_bill(self, bill: Dict[str, Any]) -> str:
        """Format a single bill record."""
        return (
            f"- **{bill['date']}** {bill['station_name']}\n"
            f"  订单号: {bill['order_id']} | "
            f"支付金额: {bill['total_amount']}元 | "
            f"申请退款: {bill.get('refund_amount', 0)}元 | "
            f"状态: {bill['review_status']}"
        )

    def format_bills_list(self, bills: List[Dict[str, Any]]) -> str:
        """Format list of bills."""
        if not bills:
            return "暂无售后退款记录。"

        lines = [f"最近 {len(bills)} 条售后退款记录：\n"]
        for bill in bills:
            lines.append(self.format_bill(bill))

        return "\n".join(lines)

    def format_summary(self, summary: Dict[str, Any]) -> str:
        """Format billing summary."""
        return (
            f"**售后退款统计**\n\n"
            f"- 订单总金额: {summary['total_amount']} 元\n"
            f"- 申请退款总额: {summary['total_refund_amount']} 元\n"
            f"- 售后单数量: {summary['total_sessions']} 单\n"
            f"- 平均订单金额: {summary['avg_amount_per_session']} 元\n"
            f"- 平均退款金额: {summary['avg_refund_amount']} 元\n"
            f"- 退款金额占比: {summary['refund_ratio'] * 100:.0f}%"
        )
