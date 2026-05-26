"""
Stable demo data for the multi-agent e-commerce after-sales system.

The core demo paths are deterministic so presentations and tests can reuse the
same orders, refund records, quality issues, tickets, and operations records.
"""

from copy import deepcopy
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional


REFERENCE_TIME = datetime(2026, 5, 20, 9, 30)


class ChargingMockData:
    """Deterministic e-commerce after-sales demo data.

    The class name is kept for compatibility with existing agent tools.
    """

    STATION_TYPES = ["转运中心", "前置仓", "配送站"]

    STATIONS: List[Dict[str, Any]] = [
        {
            "station_id": "ST-SH-PUDONG-001",
            "name": "上海浦东核心转运中心",
            "type": "转运中心",
            "distance_km": 0.8,
            "latitude": 31.2367,
            "longitude": 121.5019,
            "available_ports": 6,
            "total_ports": 12,
            "price_per_kwh": 1.28,
            "service_fee": 0.32,
            "fast_charging": True,
            "max_power_kw": 250,
            "operating_hours": "24小时",
            "rating": 4.8,
            "status": "运营中",
            "address": "上海市浦东新区陆家嘴环路88号",
        },
        {
            "station_id": "ST-SH-HQ-002",
            "name": "虹桥枢纽配送站",
            "type": "配送站",
            "distance_km": 2.4,
            "latitude": 31.1963,
            "longitude": 121.3206,
            "available_ports": 3,
            "total_ports": 10,
            "price_per_kwh": 1.18,
            "service_fee": 0.28,
            "fast_charging": True,
            "max_power_kw": 180,
            "operating_hours": "06:00-24:00",
            "rating": 4.6,
            "status": "运营中",
            "address": "上海市闵行区申虹路900号",
        },
        {
            "station_id": "ST-SH-XH-003",
            "name": "徐汇滨江前置仓",
            "type": "前置仓",
            "distance_km": 3.1,
            "latitude": 31.1781,
            "longitude": 121.4595,
            "available_ports": 0,
            "total_ports": 8,
            "price_per_kwh": 1.36,
            "service_fee": 0.35,
            "fast_charging": True,
            "max_power_kw": 120,
            "operating_hours": "24小时",
            "rating": 4.5,
            "status": "满载",
            "address": "上海市徐汇区龙腾大道2555号",
        },
        {
            "station_id": "ST-SH-JA-004",
            "name": "静安大融城配送站",
            "type": "配送站",
            "distance_km": 4.2,
            "latitude": 31.2882,
            "longitude": 121.4473,
            "available_ports": 5,
            "total_ports": 16,
            "price_per_kwh": 0.92,
            "service_fee": 0.18,
            "fast_charging": False,
            "max_power_kw": 22,
            "operating_hours": "10:00-22:00",
            "rating": 4.3,
            "status": "运营中",
            "address": "上海市静安区沪太路1111号",
        },
        {
            "station_id": "ST-SH-MH-005",
            "name": "闵行莘庄售后质检仓",
            "type": "转运中心",
            "distance_km": 5.8,
            "latitude": 31.1123,
            "longitude": 121.3859,
            "available_ports": 2,
            "total_ports": 14,
            "price_per_kwh": 1.12,
            "service_fee": 0.25,
            "fast_charging": True,
            "max_power_kw": 240,
            "operating_hours": "24小时",
            "rating": 4.7,
            "status": "部分维护",
            "address": "上海市闵行区七莘路1888号",
        },
    ]

    STATION_NAMES = [station["name"] for station in STATIONS]

    CHARGING_SESSIONS: Dict[str, Dict[str, Any]] = {
        "ORDER-DELAYED-001": {
            "order_id": "ORDER-DELAYED-001",
            "status": "delayed",
            "status_cn": "物流延迟",
            "item_name": "星云 Pro 无线降噪耳机",
            "sku_id": "SKU-QUALITY-001",
            "quantity": 1,
            "payment_amount": 399.0,
            "payment_status": "已支付",
            "order_time": "2026-05-18T21:16:00",
            "promised_delivery_time": "2026-05-20 18:00 前",
            "carrier": "顺丰速运",
            "tracking_no": "SF202605180091",
            "latest_logistics": "2026-05-20 09:42 到达上海转运中心，受暴雨影响预计延迟 24 小时",
            "aftersale_status": "可申请延迟补偿或继续等待",
            "ticket_id": "TICKET-AFTERSALE-001",
            "exception_summary": "物流超出承诺时效，用户同时关注退款和补偿口径。",
        },
        "ORDER-RETURN-002": {
            "order_id": "ORDER-RETURN-002",
            "status": "returning",
            "status_cn": "退货审核中",
            "item_name": "极简人体工学办公椅",
            "sku_id": "SKU-CHAIR-002",
            "quantity": 1,
            "payment_amount": 899.0,
            "payment_status": "已支付",
            "order_time": "2026-05-16T10:08:00",
            "promised_delivery_time": "2026-05-18 20:00 前",
            "carrier": "京东物流",
            "tracking_no": "JD202605160223",
            "latest_logistics": "用户已提交退货申请，待仓库确认回寄单号",
            "aftersale_status": "待上传商品照片和包装完整性说明",
            "ticket_id": "TICKET-RETURN-002",
        },
        "ORDER-COMPLETED-003": {
            "order_id": "ORDER-COMPLETED-003",
            "status": "completed",
            "status_cn": "交易完成",
            "item_name": "智能恒温电水壶",
            "sku_id": "SKU-KETTLE-003",
            "quantity": 1,
            "payment_amount": 199.0,
            "payment_status": "已支付",
            "order_time": "2026-05-15T19:12:00",
            "promised_delivery_time": "2026-05-17 20:00 前",
            "carrier": "中通快递",
            "tracking_no": "ZT202605150578",
            "latest_logistics": "2026-05-17 16:20 已签收",
            "aftersale_status": "7 天无理由退货期内",
            "ticket_id": "TICKET-NORMAL-003",
        },
    }

    BILLING_HISTORY: Dict[str, List[Dict[str, Any]]] = {
        "default_user": [
            {
                "bill_id": "REFUND-DISPUTE-001",
                "order_id": "ORDER-DELAYED-001",
                "user_id": "default_user",
                "station_name": "官方旗舰店",
                "date": "2026-05-20",
                "start_time": "21:16",
                "duration_minutes": 0,
                "energy_kwh": 1.0,
                "price_per_kwh": 399.0,
                "electricity_cost": 399.0,
                "service_fee": 0.0,
                "parking_fee": 0.0,
                "discount": 30.0,
                "total_amount": 369.0,
                "refund_amount": 369.0,
                "refund_reason": "物流超时且用户申请仅退款",
                "payment_method": "微信",
                "payment_status": "已支付",
                "review_status": "退款争议复核中",
            },
            {
                "bill_id": "REFUND-RETURN-002",
                "order_id": "ORDER-RETURN-002",
                "user_id": "default_user",
                "station_name": "家居生活专营店",
                "date": "2026-05-19",
                "start_time": "19:12",
                "duration_minutes": 0,
                "energy_kwh": 1.0,
                "price_per_kwh": 899.0,
                "electricity_cost": 899.0,
                "service_fee": 0.0,
                "parking_fee": 0.0,
                "discount": 80.0,
                "total_amount": 819.0,
                "refund_amount": 819.0,
                "refund_reason": "七天无理由退货",
                "payment_method": "支付宝",
                "payment_status": "已支付",
                "review_status": "待仓库验收",
            },
            {
                "bill_id": "REFUND-NORMAL-003",
                "order_id": "ORDER-COMPLETED-003",
                "user_id": "default_user",
                "station_name": "数码优选店",
                "date": "2026-05-18",
                "start_time": "18:36",
                "duration_minutes": 0,
                "energy_kwh": 1.0,
                "price_per_kwh": 199.0,
                "electricity_cost": 199.0,
                "service_fee": 0.0,
                "parking_fee": 0.0,
                "discount": 20.0,
                "total_amount": 179.0,
                "refund_amount": 0.0,
                "refund_reason": "无退款",
                "payment_method": "银行卡",
                "payment_status": "已支付",
                "review_status": "交易完成",
            },
        ],
    }

    ERROR_CODES: Dict[str, Dict[str, Any]] = {
        "Q001": {
            "name": "商品质量问题",
            "solution": "请收集商品照片、外包装照片和故障描述，优先判断是否符合质量退换货；如影响使用，建议升级售后专员复核。",
            "severity": "中",
            "estimated_fix_time": "1个工作日",
            "need_support": True,
        },
        "Q002": {
            "name": "物流超时",
            "solution": "先核对承诺送达时间和最新物流轨迹；已超时的订单可提供继续等待、催派或申请退款/补偿选项。",
            "severity": "中",
            "estimated_fix_time": "2小时",
            "need_support": False,
        },
        "Q003": {
            "name": "少件漏发",
            "solution": "核对订单明细、仓库出库重量和签收照片；确认少件后可补发或部分退款。",
            "severity": "高",
            "estimated_fix_time": "1个工作日",
            "need_support": True,
        },
        "Q004": {
            "name": "错发商品",
            "solution": "请用户提供实物照片、面单和订单截图；确认错发后安排换货或仅退款。",
            "severity": "高",
            "estimated_fix_time": "1个工作日",
            "need_support": True,
        },
        "Q005": {
            "name": "退款争议",
            "solution": "核对退款原因、订单状态、物流责任和支付流水；证据不足时先进入人工复核，不直接承诺退款结果。",
            "severity": "中",
            "estimated_fix_time": "1到3个工作日",
            "need_support": True,
        },
        "Q006": {
            "name": "支付失败",
            "solution": "请检查账户余额、支付渠道限额和网络状态；若重复扣款，保留支付流水并发起账务复核。",
            "severity": "低",
            "estimated_fix_time": "5分钟",
            "need_support": False,
        },
        "Q007": {
            "name": "优惠券未生效",
            "solution": "核对券适用店铺、有效期、门槛和下单前是否勾选；规则满足但未抵扣时可补偿等额券。",
            "severity": "高",
            "estimated_fix_time": "30分钟",
            "need_support": True,
        },
        "Q008": {
            "name": "发票信息错误",
            "solution": "若发票未开具可修改抬头；已开具需按平台规则红冲后重开。",
            "severity": "低",
            "estimated_fix_time": "1个工作日",
            "need_support": False,
        },
    }

    @classmethod
    def generate_nearby_stations(
        cls,
        latitude: float = 31.2304,
        longitude: float = 121.4737,
        radius_km: float = 5.0,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Return deterministic nearby logistics nodes."""
        stations = [
            deepcopy(station)
            for station in cls.STATIONS
            if station["distance_km"] <= radius_km
        ]
        stations.sort(key=lambda station: station["distance_km"])
        return stations[:limit]

    @classmethod
    def generate_charging_status(cls, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Return a stable logistics session status."""
        session_key = session_id or "ORDER-DELAYED-001"
        if session_key in cls.CHARGING_SESSIONS:
            return deepcopy(cls.CHARGING_SESSIONS[session_key])

        fallback = deepcopy(cls.CHARGING_SESSIONS["ORDER-DELAYED-001"])
        fallback["order_id"] = session_key
        return fallback

    @classmethod
    def generate_billing_history(
        cls,
        user_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Return stable billing records for a user."""
        bills = cls.BILLING_HISTORY.get(user_id, cls.BILLING_HISTORY["default_user"])
        return deepcopy(bills[:limit])

    @classmethod
    def get_fault_solution(cls, error_code: str) -> Dict[str, Any]:
        """Get deterministic fault diagnosis and solution."""
        normalized_code = error_code.upper()
        error_info = cls.ERROR_CODES.get(normalized_code)
        if error_info:
            return {
                "error_code": normalized_code,
                "error_name": error_info["name"],
                "solution": error_info["solution"],
                "severity": error_info["severity"],
                "estimated_fix_time": error_info["estimated_fix_time"],
                "need_support": error_info["need_support"],
                "support_phone": "400-800-2026",
            }

        return {
            "error_code": error_code,
            "error_name": "未知售后问题",
            "solution": "请记录订单号、问题现象、照片或物流/支付凭证，并联系人工客服协助排查。",
            "severity": "未知",
            "estimated_fix_time": "待确认",
            "need_support": True,
            "support_phone": "400-800-2026",
        }


class EnergyMockData:
    """Deterministic station operations and energy-management demo data."""

    ENERGY_REPORTS: Dict[str, Dict[str, Any]] = {
        "ST-SH-MH-005": {
            "station_id": "ST-SH-MH-005",
            "report_period": "week",
            "report_date": "2026-05-20",
            "total_energy_kwh": 18640.5,
            "efficiency_percent": 94.2,
            "peak_load_kw": 426.0,
            "average_load_kw": 110.96,
            "min_load_kw": 42.5,
            "utilization_percent": 78.6,
            "total_sessions": 536,
            "avg_session_duration_min": 46,
            "revenue": 28562.4,
            "cost": 15118.8,
            "carbon_saved_kg": 9320.25,
            "comparison_with_previous": {
                "energy_change_percent": 8.4,
                "efficiency_change_percent": 2.1,
                "utilization_change_percent": 6.8,
            },
        },
        "default_station": {
            "station_id": "default_station",
            "report_period": "month",
            "report_date": "2026-05-20",
            "total_energy_kwh": 52420.0,
            "efficiency_percent": 92.8,
            "peak_load_kw": 398.0,
            "average_load_kw": 72.81,
            "min_load_kw": 31.6,
            "utilization_percent": 69.5,
            "total_sessions": 1428,
            "avg_session_duration_min": 52,
            "revenue": 80524.6,
            "cost": 43512.2,
            "carbon_saved_kg": 26210.0,
            "comparison_with_previous": {
                "energy_change_percent": 5.6,
                "efficiency_change_percent": 1.4,
                "utilization_change_percent": 3.2,
            },
        },
    }

    DEVICE_HEALTH: Dict[str, Dict[str, Any]] = {
        "CP-1024": {
            "device_id": "CP-1024",
            "device_type": "直流快充",
            "health_score": 68,
            "status": "需维护",
            "status_color": "red",
            "uptime_percent": 96.4,
            "total_charging_sessions": 18236,
            "total_energy_delivered_kwh": 324580,
            "last_maintenance_date": "2026-03-18",
            "next_maintenance_date": "2026-05-22",
            "components": [
                    {"name": "核心模块", "health": 72, "last_check": "2026-05-19"},
                {"name": "通信模块", "health": 88, "last_check": "2026-05-19"},
                {"name": "计量模块", "health": 81, "last_check": "2026-05-18"},
                {"name": "安全模块", "health": 93, "last_check": "2026-05-19"},
                {"name": "散热系统", "health": 62, "last_check": "2026-05-20"},
            ],
            "alerts": [
                {
                    "type": "warning",
                    "message": "散热系统健康度偏低，近期 E003 过温保护触发 2 次。",
                    "time": "2026-05-20T09:20:00",
                }
            ],
            "predicted_failure_risk": 0.26,
        },
        "default_device": {
            "device_id": "default_device",
            "device_type": "交流慢充",
            "health_score": 91,
            "status": "健康",
            "status_color": "green",
            "uptime_percent": 99.1,
            "total_charging_sessions": 6420,
            "total_energy_delivered_kwh": 86500,
            "last_maintenance_date": "2026-04-26",
            "next_maintenance_date": "2026-06-25",
            "components": [
                {"name": "核心模块", "health": 92, "last_check": "2026-05-19"},
                {"name": "通信模块", "health": 95, "last_check": "2026-05-19"},
                {"name": "计量模块", "health": 90, "last_check": "2026-05-18"},
                {"name": "安全模块", "health": 96, "last_check": "2026-05-19"},
            ],
            "alerts": [],
            "predicted_failure_risk": 0.04,
        },
    }

    OPTIMIZATION_SUGGESTIONS: Dict[str, Dict[str, Any]] = {
        "ST-SH-MH-005": {
            "station_id": "ST-SH-MH-005",
            "analysis_date": "2026-05-20",
            "current_monthly_cost": 168500.0,
            "potential_monthly_savings": 28640.0,
            "savings_percentage": 17.0,
            "suggestions": [
                {
                    "id": 1,
                    "title": "峰谷电价优化",
                    "description": "将非紧急补能引导到 23:00-07:00，可降低电力成本。",
                    "potential_savings": 11600.0,
                    "implementation_difficulty": "低",
                    "priority": "高",
                },
                {
                    "id": 2,
                    "title": "功率调度优化",
                    "description": "18:00-21:00 限制单枪峰值功率，降低需量电费。",
                    "potential_savings": 9200.0,
                    "implementation_difficulty": "中",
                    "priority": "高",
                },
                {
                    "id": 3,
                    "title": "散热系统预防性维护",
                    "description": "优先维护 CP-1024，减少过温降载导致的高峰排队。",
                    "potential_savings": 5200.0,
                    "implementation_difficulty": "中",
                    "priority": "中",
                },
            ],
            "peak_hours": ["08:00-10:00", "18:00-21:00"],
            "valley_hours": ["23:00-07:00"],
            "recommended_pricing_strategy": {
                "peak_price": 1.58,
                "normal_price": 1.24,
                "valley_price": 0.86,
            },
        }
    }

    @classmethod
    def generate_energy_report(
        cls,
        station_id: str,
        period: str = "month",
    ) -> Dict[str, Any]:
        """Return a stable station energy report."""
        report = deepcopy(cls.ENERGY_REPORTS.get(station_id, cls.ENERGY_REPORTS["default_station"]))
        report["station_id"] = station_id
        report["report_period"] = period
        return report

    @classmethod
    def generate_device_health(cls, device_id: str) -> Dict[str, Any]:
        """Return stable device health status."""
        health = deepcopy(cls.DEVICE_HEALTH.get(device_id, cls.DEVICE_HEALTH["default_device"]))
        health["device_id"] = device_id
        return health

    @classmethod
    def generate_optimization_suggestions(cls, station_id: str) -> Dict[str, Any]:
        """Return stable cost optimization suggestions."""
        suggestion = deepcopy(
            cls.OPTIMIZATION_SUGGESTIONS.get(
                station_id,
                cls.OPTIMIZATION_SUGGESTIONS["ST-SH-MH-005"],
            )
        )
        suggestion["station_id"] = station_id
        return suggestion

    @classmethod
    def generate_load_forecast(
        cls,
        station_id: str,
        hours: int = 24,
    ) -> Dict[str, Any]:
        """Generate deterministic load forecast data."""
        hourly_pattern = [
            68, 54, 48, 45, 50, 63, 92, 136, 158, 142, 118, 104,
            96, 108, 126, 148, 176, 228, 246, 238, 196, 142, 98, 76,
        ]
        selected = hourly_pattern[: max(0, min(hours, len(hourly_pattern)))]
        predictions = []
        for hour, load in enumerate(selected):
            timestamp = REFERENCE_TIME + timedelta(hours=hour)
            predictions.append({
                "hour": hour,
                "timestamp": timestamp.isoformat(),
                "predicted_load_kw": float(load),
                "confidence": 0.92 if load >= 176 else 0.88,
                "is_peak": load >= 176,
            })

        if not predictions:
            predictions = [{
                "hour": 0,
                "timestamp": REFERENCE_TIME.isoformat(),
                "predicted_load_kw": 0.0,
                "confidence": 0.0,
                "is_peak": False,
            }]

        loads = [item["predicted_load_kw"] for item in predictions]
        peak_hours = [item["hour"] for item in predictions if item["is_peak"]]

        return {
            "station_id": station_id,
            "forecast_generated_at": REFERENCE_TIME.isoformat(),
            "forecast_hours": hours,
            "predictions": predictions,
            "summary": {
                "max_predicted_load_kw": max(loads),
                "avg_predicted_load_kw": round(sum(loads) / len(loads), 2),
                "min_predicted_load_kw": min(loads),
                "peak_hours": peak_hours,
                "total_predicted_energy_kwh": round(sum(loads), 2),
            },
            "recommendations": [
                "18:00-21:00 预计进入高峰，建议启用动态功率调度。",
                "23:00 后工单量回落，适合安排质检复盘和知识库更新。",
            ],
        }
