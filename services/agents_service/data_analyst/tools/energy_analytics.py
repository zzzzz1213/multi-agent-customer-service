"""
After-sales Analytics Tool.
Provides after-sales operations analysis and reporting.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.mock_data import EnergyMockData

logger = logging.getLogger(__name__)


class EnergyAnalyticsTool:
    """
    Tool for after-sales operations analysis.

    Generates energy efficiency reports and usage statistics.
    """

    def __init__(self):
        """Initialize energy analytics tool."""
        self.mock_data = EnergyMockData()

    async def generate_report(
        self,
        station_id: str = "default_station",
        period: str = "month",
    ) -> Dict[str, Any]:
        """
        Generate energy efficiency report.

        Args:
            station_id: Station identifier
            period: Report period (day, week, month)

        Returns:
            Energy efficiency report
        """
        logger.info(f"Generating {period} report for station: {station_id}")
        return self.mock_data.generate_energy_report(station_id, period)

    def format_report(self, report: Dict[str, Any]) -> str:
        """Format after-sales operations report for display."""
        comparison = report.get("comparison_with_previous", {})

        lines = [
            f"**售后运营报告** - {report['report_period']}",
            f"生成日期: {report['report_date']}",
            f"",
            f"**售后概况**:",
            f"  售后单量指数: {report['total_energy_kwh']:,.2f}",
            f"  处理效率: {report['efficiency_percent']}%",
            f"  客服利用率: {report['utilization_percent']}%",
            f"",
            f"**工单压力分析**:",
            f"  峰值工单量: {report['peak_load_kw']} 单",
            f"  平均工单量: {report['average_load_kw']} 单",
            f"  最低工单量: {report['min_load_kw']} 单",
            f"",
            f"**运营数据**:",
            f"  售后单数: {report['total_sessions']} 单",
            f"  平均处理时长: {report['avg_session_duration_min']} 分钟",
            f"  涉及订单金额: {report['revenue']:,.2f} 元",
            f"  补偿/退款成本: {report['cost']:,.2f} 元",
            f"",
            f"**同比变化**:",
            f"  售后单量: {comparison.get('energy_change_percent', 0):+.1f}%",
            f"  处理效率: {comparison.get('efficiency_change_percent', 0):+.1f}%",
            f"  客服利用率: {comparison.get('utilization_change_percent', 0):+.1f}%",
        ]
        return "\n".join(lines)

    async def get_efficiency_trend(
        self,
        station_id: str,
        periods: int = 7,
    ) -> List[Dict[str, Any]]:
        """Get efficiency trend data."""
        trends = []
        for i in range(periods):
            report = self.mock_data.generate_energy_report(station_id, "day")
            report["day"] = i + 1
            trends.append(report)
        return trends
