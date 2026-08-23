#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cost_estimator.py — 企业 AI 落地成本估算脚本（第 01 章配套）

对比两条路线的 18/24 个月总成本（TCO）：
  A. 云 API 路线：按 Token 计费（输入/输出单价不同）
  B. 私有化路线：GPU 月租/折旧 + 电费
两条路线都需叠加：人力成本 + 运维与治理成本

用法：
  python cost_estimator.py               # 用内置默认参数运行
  python cost_estimator.py 50000         # 指定日调用量（次/日）
  python cost_estimator.py --json        # 输出 JSON 格式（方便接报表）

全部为标准库，无需安装任何依赖、无需 API Key。
价格参数可编辑下方 PRICING / 命令行传入，注释里标注了 2026 年常见公开价，
实际请以所选供应商最新报价为准。
"""

import argparse
import json
import sys
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# 价格与配置（按需修改）
# ---------------------------------------------------------------------------

# 云 API 单价（元 / 1M tokens）——示例价格，实际以供应商报价为准
PRICING = {
    "input_per_million": 1.0,    # 输入：1 元 / 百万 token（约 DeepSeek 级别低价模型）
    "output_per_million": 8.0,   # 输出：8 元 / 百万 token（输出通常 4~8 倍于输入）
    "cache_hit_discount": 0.1,   # 缓存命中折扣（0~1，0.1 = 打一折），未命中按 1.0
    "cache_hit_ratio": 0.0,      # 缓存命中率（0~1，简单模型默认不开缓存）
}

# 私有化 GPU 配置（元 / 月）——示例价格，实际以云厂商/采购渠道报价为准
GPU = {
    "name": "A10 (24GB)",
    "cards": 1,                  # 卡数
    "monthly_rent": 4000.0,      # 单卡月租/折旧（元）
    "electricity_per_month": 800.0,  # 单卡月电费（元）
}

# 人力与运维（元 / 月）
LABOR = {
    "fte": 0.5,                  # 全职人力折算（1.0 = 1 个全职）
    "monthly_salary": 30000.0,   # 单人综合月成本（薪资+五险一金+管理摊销）
    "ops_monthly": 3000.0,       # 运维与治理（监控/审计/合规/数据回流）
}

# 场景默认参数：内部知识库问答
SCENARIO = {
    "name": "内部知识库问答",
    "daily_calls": 20000,        # 日调用次数
    "input_tokens_per_call": 800,    # 每次调用平均输入 token
    "output_tokens_per_call": 200,   # 每次调用平均输出 token
    "workdays_per_month": 22,    # 月工作天数
    "peak_ratio": 2.5,           # 峰值/均值比（用于私有化容量评估）
    "months": 18,                # 评估周期（月）
}

# ---------------------------------------------------------------------------


@dataclass
class RouteCost:
    """单条路线的成本快照。"""
    label: str
    model_or_gpu: float   # 模型费（API）或 GPU 费（私有化）
    labor: float          # 人力成本
    ops: float            # 运维与治理
    total: float          # 总成本

    def monthly(self) -> float:
        return (self.model_or_gpu + self.labor + self.ops)


def api_monthly_cost(s: dict, pricing: dict) -> dict:
    """云 API 路线的月成本明细。"""
    daily_input = s["daily_calls"] * s["input_tokens_per_call"]
    daily_output = s["daily_calls"] * s["output_tokens_per_call"]

    in_price = pricing["input_per_million"] / 1_000_000
    out_price = pricing["output_per_million"] / 1_000_000
    # 缓存命中部分按折扣价，未命中按全价
    hit = pricing["cache_hit_ratio"]
    eff_in = in_price * (hit * pricing["cache_hit_discount"] + (1 - hit))

    daily_cost = daily_input * eff_in + daily_output * out_price
    monthly_cost = daily_cost * s["workdays_per_month"]
    return {
        "daily_input_tokens": daily_input,
        "daily_output_tokens": daily_output,
        "daily_cost": daily_cost,
        "monthly_cost": monthly_cost,
        "yearly_cost": monthly_cost * 12,
    }


def gpu_monthly_cost(s: dict, gpu: dict) -> dict:
    """私有化路线的 GPU 月成本（含折旧/租与电费）。"""
    monthly = gpu["cards"] * (gpu["monthly_rent"] + gpu["electricity_per_month"])
    # 按峰值并发估算所需卡数（提示信息，不参与计费）
    peak_qps = s["daily_calls"] / (s["workdays_per_month"] * 8 * 3600) * s["peak_ratio"]
    return {
        "monthly_cost": monthly,
        "yearly_cost": monthly * 12,
        "peak_qps_estimate": peak_qps,
        "cards": gpu["cards"],
        "gpu_name": gpu["name"],
    }


def labor_monthly(s: dict, labor: dict) -> dict:
    """人力 + 运维月成本。"""
    people = labor["fte"] * labor["monthly_salary"]
    ops = labor["ops_monthly"]
    return {"people": people, "ops": ops, "monthly_total": people + ops}


def break_even_daily_calls(s: dict, pricing: dict, gpu: dict) -> float:
    """盈亏平衡日调用量：当 API 月 Token 费 == GPU 月成本（不含人力/运维）。

    人力与运维两条路线基本一致，故只比较差异化成本（模型费 vs GPU 费）。
    """
    daily_input = s["input_tokens_per_call"]
    daily_output = s["output_tokens_per_call"]
    in_price = pricing["input_per_million"] / 1_000_000
    out_price = pricing["output_per_million"] / 1_000_000
    hit = pricing["cache_hit_ratio"]
    eff_in = in_price * (hit * pricing["cache_hit_discount"] + (1 - hit))
    unit_cost = daily_input * eff_in + daily_output * out_price  # 单次调用成本

    gpu_monthly = gpu["cards"] * (gpu["monthly_rent"] + gpu["electricity_per_month"])
    if unit_cost <= 0:
        return float("inf")
    return gpu_monthly / (unit_cost * s["workdays_per_month"])


def build_report(s: dict) -> str:
    """生成可读的成本估算报告（同时供 --json 结构化输出）。"""
    api = api_monthly_cost(s, PRICING)
    gpu = gpu_monthly_cost(s, GPU)
    lab = labor_monthly(s, LABOR)
    months = s["months"]

    api_total = (api["monthly_cost"] + lab["monthly_total"]) * months
    gpu_total = (gpu["monthly_cost"] + lab["monthly_total"]) * months
    be = break_even_daily_calls(s, PRICING, GPU)

    # 结论
    if api_total <= gpu_total:
        conclusion = (
            f"当前用量下：云 API 更省（省 ¥{gpu_total - api_total:,.0f}）。\n"
            f"  盈亏平衡日调用量：约 {be:,.0f} 次/日 —— 超过该量级才考虑私有化。"
        )
    else:
        conclusion = (
            f"当前用量下：私有化更省（省 ¥{api_total - gpu_total:,.0f}）。\n"
            f"  注意：私有化还需额外承担模型升级与 GPU 运维人力，建议留 20% 余量。"
        )

    lines = []
    lines.append("=" * 52)
    lines.append("企业 AI 成本估算报告")
    lines.append("=" * 52)
    lines.append(f"场景：{s['name']}")
    lines.append(
        f"  （日调用 {s['daily_calls']:,} 次，平均 "
        f"{s['input_tokens_per_call']} 输入/{s['output_tokens_per_call']} 输出 token）"
    )
    lines.append("")
    lines.append("【模型成本（云 API 路线）】")
    lines.append(f"  日 Token 用量：输入 {api['daily_input_tokens']:,} / "
                 f"输出 {api['daily_output_tokens']:,}")
    lines.append(f"  日成本：¥ {api['daily_cost']:,.2f}")
    lines.append(f"  月成本（{s['workdays_per_month']} 工作日）：¥ {api['monthly_cost']:,.2f}")
    lines.append(f"  年成本：¥ {api['yearly_cost']:,.2f}")
    lines.append("")
    lines.append("【算力成本（私有化路线）】")
    lines.append(f"  建议配置：{gpu['cards']} × {gpu['gpu_name']}")
    lines.append(f"  月租/折旧：¥ {GPU['monthly_rent']:,.0f} / 月")
    lines.append(f"  年成本：¥ {gpu['yearly_cost']:,.2f}")
    lines.append(f"  （峰值并发估算约 {gpu['peak_qps_estimate']:.1f} QPS，仅作容量参考）")
    lines.append("")
    lines.append("【人力 + 运维（两条路线都需要）】")
    lines.append(f"  人力（{LABOR['fte']} 人 × ¥{LABOR['monthly_salary']:,.0f}）："
                 f"¥ {lab['people']:,.0f} / 月")
    lines.append(f"  运维与治理（¥{LABOR['ops_monthly']:,.0f} / 月）：¥ {lab['ops']:,.0f} / 月")
    lines.append(f"  年人力+运维：¥ {lab['monthly_total'] * 12:,.2f}")
    lines.append("")
    lines.append(f"【总成本对比（{months} 个月）】")
    lines.append(f"  云 API 路线：¥ {api_total:,.2f}")
    lines.append(f"  私有化路线：¥ {gpu_total:,.2f}")
    lines.append("")
    lines.append("【结论】")
    lines.append("  " + conclusion.replace("\n", "\n  "))
    lines.append("=" * 52)
    lines.append("注：价格为示例价，请替换为供应商最新报价；人力按月薪×1.4 综合成本。")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="企业 AI 落地成本估算（API vs 私有化）")
    parser.add_argument("daily_calls", nargs="?", type=int, default=None,
                        help="日调用次数（默认取 SCENARIO.daily_calls）")
    parser.add_argument("--months", type=int, default=None,
                        help="评估周期月数（默认 18）")
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args()

    s = dict(SCENARIO)
    if args.daily_calls:
        s["daily_calls"] = args.daily_calls
    if args.months:
        s["months"] = args.months

    if args.json:
        api = api_monthly_cost(s, PRICING)
        gpu = gpu_monthly_cost(s, GPU)
        lab = labor_monthly(s, LABOR)
        months = s["months"]
        print(json.dumps({
            "scenario": s["name"],
            "months": months,
            "api_route": {
                "monthly_model_cost": round(api["monthly_cost"], 2),
                "monthly_labor_ops": round(lab["monthly_total"], 2),
                "total": round((api["monthly_cost"] + lab["monthly_total"]) * months, 2),
            },
            "private_route": {
                "monthly_gpu_cost": round(gpu["monthly_cost"], 2),
                "monthly_labor_ops": round(lab["monthly_total"], 2),
                "total": round((gpu["monthly_cost"] + lab["monthly_total"]) * months, 2),
            },
            "break_even_daily_calls": round(break_even_daily_calls(s, PRICING, GPU)),
        }, ensure_ascii=False, indent=2))
    else:
        print(build_report(s))
    sys.exit(0)


if __name__ == "__main__":
    main()
