#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
roi_calculator.py — 企业 AI 项目 ROI 测算（第 02 章配套）

输入：
  - 年直接收益（人力节省/错误损失下降等，可验证的数字）
  - 年间接收益（满意度/留存等，保守折算；可设为 0 只算直接收益）
  - 年显性成本（模型 + GPU + 人力 + 运维，可直接用 01 章 cost_estimator.py 输出）
  - 年隐性成本（人工审核兜底、错误善后、评测迭代、合规审计）

输出：
  - 年净收益、ROI%（含/不含间接收益）、投资回收期（月）
  - 悲观/中性/乐观三档敏感性分析

用法：
  python roi_calculator.py                        # 内置示例
  python roi_calculator.py --direct 1200000 --indirect 300000 \
      --explicit 320000 --hidden 150000           # 自定义参数
  python roi_calculator.py --json                 # JSON 输出

全部为标准库，无需安装依赖、无需 API Key。金额单位：元/年。
"""

import argparse
import json
import sys
from dataclasses import dataclass

# 内置示例：智能客服辅助（人机协同）——数值为教学演示，替换为你的真实测算
DEFAULT = {
    "project": "智能客服辅助（人机协同）",
    "direct_annual": 1_200_000,    # 年直接收益（元）
    "indirect_annual": 300_000,    # 年间接收益（元，保守折算，可设 0）
    "explicit_annual": 320_000,    # 年显性成本（元）
    "hidden_annual": 150_000,      # 年隐性成本（元）
    "sensitivity": [0.7, 1.0, 1.3],  # 悲观/中性/乐观收益系数
    "cost_overrun": 1.3,           # 悲观档成本放大系数
}

# 回收期经验门槛（月）：<=12 良好，<=18 可接受，>24 不建议立项
GOOD_MONTHS = 12
ACCEPT_MONTHS = 18
REJECT_MONTHS = 24


@dataclass
class Result:
    label: str
    net: float
    roi: float
    payback: float


def compute(direct: float, indirect: float, explicit: float, hidden: float) -> Result:
    """单次 ROI 计算。"""
    total_cost = explicit + hidden
    total_benefit = direct + indirect
    net = total_benefit - total_cost
    roi = (net / total_cost * 100) if total_cost > 0 else 0.0
    # 回收期 = 年成本 / 年净收益 × 12（月）；净收益 <=0 视为无法回收
    payback = (total_cost / net * 12) if net > 0 else float("inf")
    return Result("", net, roi, payback)


def fmt_money(v: float) -> str:
    return f"¥ {v:,.0f}"


def fmt_payback(months: float) -> str:
    if months == float("inf"):
        return "无法回收（净收益 ≤ 0）"
    if months <= GOOD_MONTHS:
        grade = "良好"
    elif months <= ACCEPT_MONTHS:
        grade = "可接受"
    elif months <= REJECT_MONTHS:
        grade = "偏高，需谨慎"
    else:
        grade = "不建议立项"
    return f"约 {months:.1f} 个月（{grade}）"


def build_report(d: dict) -> str:
    r = compute(d["direct_annual"], d["indirect_annual"],
                d["explicit_annual"], d["hidden_annual"])
    direct_only = compute(d["direct_annual"], 0.0,
                          d["explicit_annual"], d["hidden_annual"])
    total_cost = d["explicit_annual"] + d["hidden_annual"]

    lines = []
    lines.append("=" * 52)
    lines.append("企业 AI 项目 ROI 测算")
    lines.append("=" * 52)
    lines.append(f"项目：{d['project']}")
    lines.append("")
    lines.append("【年收益】")
    lines.append(f"  直接收益：{fmt_money(d['direct_annual'])}（人力节省 + 错误损失下降）")
    lines.append(f"  间接收益：{fmt_money(d['indirect_annual'])}（保守折算，可设 0）")
    lines.append(f"  合计：{fmt_money(d['direct_annual'] + d['indirect_annual'])}")
    lines.append("")
    lines.append("【年成本】")
    lines.append(f"  显性成本：{fmt_money(d['explicit_annual'])}（模型 + 人力 + 运维）")
    lines.append(f"  隐性成本：{fmt_money(d['hidden_annual'])}（审核兜底 + 善后 + 评测迭代）")
    lines.append(f"  合计：{fmt_money(total_cost)}")
    lines.append("")
    lines.append("【ROI 结论】")
    lines.append(f"  年净收益：{fmt_money(r.net)}")
    lines.append(f"  ROI（含间接收益）：{r.roi:.1f}%")
    lines.append(f"  ROI（仅直接收益）：{direct_only.roi:.1f}%")
    lines.append(f"  投资回收期：{fmt_payback(r.payback)}")
    lines.append("")
    lines.append("【敏感性分析（含间接收益）】")
    for k, coef in enumerate(d["sensitivity"]):
        label = ["悲观", "中性", "乐观"][k] if k < 3 else f"档位{k}"
        sr = compute(d["direct_annual"] * coef,
                     d["indirect_annual"] * coef,
                     d["explicit_annual"],
                     d["hidden_annual"] * (d["cost_overrun"] if coef < 1 else 1.0))
        lines.append(f"  {label}（收益 ×{coef}）："
                     f"净收益 {fmt_money(sr.net)}，ROI {sr.roi:.1f}%，"
                     f"回收期 {fmt_payback(sr.payback)}")
    lines.append("=" * 52)
    lines.append("提示：主公式只放可验证的直接收益；间接收益折算区间；")
    lines.append("      定性收益（品牌/员工体验）单独写入立项材料，不进公式。")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="企业 AI 项目 ROI 测算")
    parser.add_argument("--project", default=DEFAULT["project"])
    parser.add_argument("--direct", type=float, default=DEFAULT["direct_annual"], dest="direct")
    parser.add_argument("--indirect", type=float, default=DEFAULT["indirect_annual"], dest="indirect")
    parser.add_argument("--explicit", type=float, default=DEFAULT["explicit_annual"], dest="explicit")
    parser.add_argument("--hidden", type=float, default=DEFAULT["hidden_annual"], dest="hidden")
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args()

    d = {
        "project": args.project,
        "direct_annual": args.direct,
        "indirect_annual": args.indirect,
        "explicit_annual": args.explicit,
        "hidden_annual": args.hidden,
        "sensitivity": DEFAULT["sensitivity"],
        "cost_overrun": DEFAULT["cost_overrun"],
    }

    if args.json:
        r = compute(args.direct, args.indirect, args.explicit, args.hidden)
        print(json.dumps({
            "project": args.project,
            "annual_benefit": {"direct": args.direct, "indirect": args.indirect},
            "annual_cost": {"explicit": args.explicit, "hidden": args.hidden},
            "net_annual": round(r.net, 2),
            "roi_percent": round(r.roi, 2),
            "payback_months": round(r.payback, 2) if r.net > 0 else None,
        }, ensure_ascii=False, indent=2))
    else:
        print(build_report(d))
    sys.exit(0)


if __name__ == "__main__":
    main()
