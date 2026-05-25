"""
Load Forecast Tool.
Provides load prediction and scheduling optimization.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.mock_data import EnergyMockData

logger = logging.getLogger(__name__)


class LoadForecastTool:
    """
    Tool for load forecasting and scheduling.

    Provides load predictions and scheduling recommendations.
    """

    def __init__(self):
        """Initialize load forecast tool."""
        self.mock_data = EnergyMockData()

    async def forecast(
        self,
        station_id: str = "default_station",
        hours: int = 24,
    ) -> Dict[str, Any]:
        """
        Generate load forecast.

        Args:
            station_id: Station identifier
            hours: Forecast horizon in hours

        Returns:
            Load forecast data
        """
        logger.info(f"Generating {hours}h forecast for station: {station_id}")
        return self.mock_data.generate_load_forecast(station_id, hours)

    def format_forecast(self, forecast: Dict[str, Any]) -> str:
        """Format load forecast for display."""
        summary = forecast.get("summary", {})

        lines = [
            f"**售后工单预测报告**",
            f"生成时间: {forecast['forecast_generated_at']}",
            f"预测时长: {forecast['forecast_hours']} 小时",
            f"",
            f"**工单概况**:",
            f"  最高预测工单量: {summary.get('max_predicted_load_kw', 0):.2f} 单",
            f"  平均预测工单量: {summary.get('avg_predicted_load_kw', 0):.2f} 单",
            f"  最低预测工单量: {summary.get('min_predicted_load_kw', 0):.2f} 单",
            f"  预计总工单量: {summary.get('total_predicted_energy_kwh', 0):.2f} 单",
            f"",
            f"**峰值时段**: {summary.get('peak_hours', [])}",
            f"",
            f"**建议**:",
        ]

        for rec in forecast.get("recommendations", []):
            lines.append(f"  - {rec}")

        lines.append(f"\n**逐时预测 (前12小时)**:")
        for pred in forecast.get("predictions", [])[:12]:
            peak_mark = " [峰]" if pred.get("is_peak") else ""
            lines.append(
                f"  第{pred['hour']+1}小时: {pred['predicted_load_kw']:.1f} 单 "
                f"(置信度: {pred['confidence']*100:.0f}%){peak_mark}"
            )

        return "\n".join(lines)

    def get_scheduling_advice(self, forecast: Dict[str, Any]) -> List[str]:
        """Get scheduling advice based on forecast."""
        advice = []
        summary = forecast.get("summary", {})
        peak_hours = summary.get("peak_hours", [])

        if peak_hours:
            advice.append(f"峰值时段为第 {peak_hours} 小时，建议增加客服与质检人手")

        max_load = summary.get("max_predicted_load_kw", 0)
        if max_load > 300:
            advice.append("预测高工单量，建议提前开启人工复核分流")

        advice.append("建议在低谷时段安排质检复盘和知识库更新")
        advice.append("可考虑用自动回复先收集订单号、运单号和照片凭证")

        return advice
