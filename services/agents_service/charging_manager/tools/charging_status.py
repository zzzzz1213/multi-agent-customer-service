"""
Order Status Tool.
Provides deterministic e-commerce order and logistics status.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.mock_data import ChargingMockData

logger = logging.getLogger(__name__)


class ChargingStatusTool:
    """
    Tool for monitoring after-sales order status.

    Provides order, payment, logistics, and after-sales status.
    """

    def __init__(self):
        """Initialize charging status tool."""
        self.mock_data = ChargingMockData()

    async def get_status(
        self,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get current order status.

        Args:
            session_id: Optional order ID (generates mock if not provided)

        Returns:
            Order status information
        """
        logger.info(f"Getting order status for order: {session_id or 'current'}")
        return self.mock_data.generate_charging_status(session_id)

    def format_status(self, status: Dict[str, Any]) -> str:
        """
        Format order status for display.

        Args:
            status: Status dictionary

        Returns:
            Formatted status string
        """
        lines = [
            f"**订单状态**: {status['status_cn']}",
            f"",
            f"**订单信息**:",
            f"  订单号: {status['order_id']}",
            f"  商品: {status['item_name']}",
            f"  SKU: {status['sku_id']}",
            f"  数量: {status['quantity']}",
            f"",
            f"**支付与售后**:",
            f"  支付金额: {status['payment_amount']} 元",
            f"  支付状态: {status['payment_status']}",
            f"  售后状态: {status['aftersale_status']}",
            f"",
            f"**物流信息**:",
            f"  承运商: {status['carrier']}",
            f"  运单号: {status['tracking_no']}",
            f"  承诺送达: {status['promised_delivery_time']}",
            f"  最新轨迹: {status['latest_logistics']}",
        ]
        if status.get("exception_summary"):
            lines.extend(["", f"**异常摘要**: {status['exception_summary']}"])
        return "\n".join(lines)
