"""
Quality Evidence Tool.
Provides product quality evidence review for after-sales demos.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.mock_data import EnergyMockData

logger = logging.getLogger(__name__)


class DeviceHealthTool:
    """
    Tool for product quality evidence review.

    Provides health status, predictive maintenance, and alerts.
    """

    def __init__(self):
        """Initialize device health tool."""
        self.mock_data = EnergyMockData()

    async def check_health(
        self,
        device_id: str = "default_device",
    ) -> Dict[str, Any]:
        """
        Check device health status.

        Args:
            device_id: Device identifier

        Returns:
            Device health status
        """
        logger.info(f"Checking health for device: {device_id}")
        return self.mock_data.generate_device_health(device_id)

    async def check_multiple_devices(
        self,
        device_ids: List[str],
    ) -> List[Dict[str, Any]]:
        """Check health of multiple devices."""
        return [
            await self.check_health(device_id)
            for device_id in device_ids
        ]

    def format_health_report(self, health: Dict[str, Any]) -> str:
        """Format product quality evidence report."""
        lines = [
            f"**商品质量证据报告**",
            f"",
            f"**商品信息**:",
            f"  SKU: SKU-QUALITY-001",
            f"  商品类型: 智能数码配件",
            f"",
            f"**证据状态**:",
            f"  证据完整度: {health['health_score']}/100",
            f"  状态: {health['status']}",
            f"  材料可信度: {health['uptime_percent']}%",
            f"  投诉升级风险: {health['predicted_failure_risk']*100:.1f}%",
            f"",
            f"**售后统计**:",
            f"  历史售后单量: {health['total_charging_sessions']:,}",
            f"  同类问题累计金额: {health['total_energy_delivered_kwh']:,} 元",
            f"",
            f"**处理时限**:",
            f"  上次复核: {health['last_maintenance_date']}",
            f"  下次跟进: {health['next_maintenance_date']}",
            f"",
            f"**证据材料**:",
        ]

        for component in health.get("components", []):
            lines.append(
                f"  - {component['name']}: {component['health']}/100 "
                f"(最后检查: {component['last_check']})"
            )

        if health.get("alerts"):
            lines.append(f"\n**告警信息**:")
            for alert in health["alerts"]:
                lines.append(f"  [{alert['type']}] {alert['message']}")

        return "\n".join(lines)

    def get_maintenance_recommendations(
        self,
        health: Dict[str, Any]
    ) -> List[str]:
        """Get maintenance recommendations based on health status."""
        recommendations = []

        if health["health_score"] < 70:
            recommendations.append("建议补充商品照片、外包装照片和开箱视频")

        if health["predicted_failure_risk"] > 0.2:
            recommendations.append("投诉升级风险较高，建议人工质检复核")

        for component in health.get("components", []):
            if component["health"] < 75:
                recommendations.append(
                    f"{component['name']}材料不足，建议补充"
                )

        if not recommendations:
            recommendations.append("证据材料较完整，可按售后规则继续处理")

        return recommendations
