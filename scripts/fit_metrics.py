#!/usr/bin/env python3
"""
AI 社会推演 · 指标拟合
纯标准库实现，无需 numpy。所有输入均标注来源与日期。
输出：拟合参数 + 阈值穿越日期 + Markdown 表格。
"""
import math
from datetime import date, timedelta

# ---------------------------------------------------------------- 工具函数
def doublings(a, b):
    return math.log2(b / a)

def add_days(d: date, days: float) -> date:
    return d + timedelta(days=round(days))

def fmt(d: date) -> str:
    return f"{d.year}-{d.month:02d}"

def logit(p): return math.log(p / (1 - p))
def inv_logit(z): return 1 / (1 + math.exp(-z))

# ---------------------------------------------------------------- 1. METR 任务时程
# 锚点：2026-11 前沿 27h（TH2 verifiable）；倍增 110d（95% CI 74–150）
ANCHOR_DATE = date(2026, 11, 20)
ANCHOR_H   = 27.0
DOUBLE     = 110.0
CI         = (74.0, 150.0)

print("=" * 74)
print("1. METR 50% 任务时程外推  T(t) = 27h * 2^(t/110d)")
print("=" * 74)
print(f"{'阈值':<22}{'所需的全职人时':<16}{'预计穿越':<14}{'乐观(74d)':<12}{'保守(150d)'}")
rows = []
for label, hours in [("一个工作日", 8), ("一个工作周", 40), ("一个月", 200),
                     ("一个人年", 2000), ("十个人年", 20000), ("一个研究团队年", 100000)]:
    n = doublings(ANCHOR_H, hours)
    if n < 0:
        rows.append((label, hours, "已穿越", "已穿越", "已穿越")); continue
    base = add_days(ANCHOR_DATE, n * DOUBLE)
    opt  = add_days(ANCHOR_DATE, n * CI[0])
    cons = add_days(ANCHOR_DATE, n * CI[1])
    rows.append((label, hours, fmt(base), fmt(opt), fmt(cons)))
    print(f"{label:<22}{hours:<16,}{fmt(base):<14}{fmt(opt):<12}{fmt(cons)}")

# ---------------------------------------------------------------- 2. RSI：无人工干预研究任务完成率
# OpenAI: 13% (2026-03) -> 35% (2026-10)，4–8 小时任务，零人工干预
print()
print("=" * 74)
print("2. RSI 阶梯：无人工干预的 4–8h 研究任务完成率（logit 线性拟合）")
print("=" * 74)
d1, p1 = date(2026, 3, 15), 0.13
d2, p2 = date(2026, 10, 15), 0.35
months = (d2 - d1).days / 30.44
slope = (logit(p2) - logit(p1)) / months
intercept = logit(p1) - slope * 0  # t 以 d1 为原点
print(f"观测: {p1:.0%} ({fmt(d1)}) -> {p2:.0%} ({fmt(d2)}), {months:.1f} 个月")
print(f"logit 斜率 = {slope:.3f}/月  (即优势比每年 x{math.exp(slope*12):.1f})")
for target in (0.5, 0.8, 0.9, 0.95):
    t = (logit(target) - logit(p1)) / slope  # 月
    print(f"  达 {target:.0%}: {fmt(add_days(d1, t*30.44))}  (距今 {t/12:.1f} 年)")

# ---------------------------------------------------------------- 3. RSI 指数
print()
print("=" * 74)
print("3. FPS RSI 指数：11.2 (2024Q1) -> 43.8 (2025Q3) -> 79.1 (2026Q3)")
print("=" * 74)
pts = [(2024.25, 11.2), (2025.75, 43.8), (2026.75, 79.1)]
for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
    years = x1 - x0
    g = (math.log(y1) - math.log(y0)) / years
    print(f"  {x0:.2f}->{x1:.2f}: {y1/y0:.2f}x / {years:.2f}y  => 倍增 {12*math.log(2)/g:.1f} 个月")
print("  注意：最近 12 个月增速明显放缓（1.81x/年 vs 前期 ~2.7x/年），指数接近饱和区")

# ---------------------------------------------------------------- 4. 劳动收入份额
print()
print("=" * 74)
print("4. 美国劳动收入份额（占 GDI）")
print("=" * 74)
ls_2020, ls_2026 = 55.5, 49.6
slope_ls = (ls_2026 - ls_2020) / 6.0
print(f"  2020 均值 {ls_2020}% -> 2026Q3 {ls_2026}%  =>  {slope_ls:+.2f} pp/年")
for y in (2028, 2030, 2032, 2035):
    lin = ls_2026 + slope_ls * (y - 2026)
    print(f"  {y}: 线性外推 {lin:.1f}%  (无下界，仅示趋势；不可能线性到底)")

# ---------------------------------------------------------------- 5. 初级岗位缺口
print()
print("=" * 74)
print("5. 22–25 岁 / AI 高暴露职业 相对就业缺口")
print("=" * 74)
# 2025-08 首次记录，2026-06 为 -19%；缺口"稳步扩大"
gap_2025, gap_2026 = -13.0, -19.0  # 假设 2025-08 约 -13%（-19/+? 的保守起点）
slope_gap = (gap_2026 - gap_2025) / (10 / 12)
print(f"  约 {slope_gap:.1f} pp/年 扩大")
for y in (2028, 2030, 2035):
    print(f"  {y}: 缺口 ≈ {gap_2026 + slope_gap*(y-2026):.0f}%")

# ---------------------------------------------------------------- 6. 企业采纳率
print()
print("=" * 74)
print("6. 美国企业 AI 使用率（Census BTOS）：17.3% (2025-11) -> 23.8% (2026-09)")
print("=" * 74)
p0, p1_ = 0.173, 0.238
months = 10
r_lin = (p1_ - p0) / months            # 每月百分点（小数）
print(f"  线性斜率 {r_lin*100:.2f} pp/月 = {r_lin*1200:.1f} pp/年")
L = 0.70                               # 假设饱和上限 70%
r_m = r_lin / (p1_ * (1 - p1_ / L))    # logistic 月增长率
print(f"  若饱和上限 L=70%，隐含 logistic r = {r_m*12:.3f}/年")
# 校验：logistic 从 p0 到 p1 的理论月数
t_check = (math.log(L/p1_ - 1) - math.log(L/p0 - 1)) / (-r_m)
print(f"  拟合校验：从 {p0:.1%} 到 {p1_:.1%} 需 {t_check:.1f} 个月（观测 {months} 个月）")
for target in (0.35, 0.50, 0.60):
    tt = (math.log(L/p0 - 1) - math.log(L/target - 1)) / r_m
    print(f"  达 {target:.0%}: 约 {2025.9 + tt/12:.1f} 年")

# ---------------------------------------------------------------- 7. 算力资本
print()
print("=" * 74)
print("7. 超大规模 AI 资本开支")
print("=" * 74)
for y, v in [(2025, 388), (2026, 740), (2027, 950)]:
    print(f"  {y}: ${v}B")
print(f"  2025->2026: {740/388:.2f}x/年；占美国 GDP 2.5% (2026)")

# ---------------------------------------------------------------- 8. 分叉判分
print()
print("=" * 74)
print("8. 分叉判分卡（数据当前指向哪个分支）")
print("=" * 74)
score = [
    ("F1 验证自动化", "可验证域 1.65 月倍增 vs 判断域落后", "分裂：S2 快 / S1' 慢"),
    ("F2 责任归属",   "完全自主研发 0%；AI 责任保险市场未成形", "未解决（法律瓶颈）"),
    ("F3 算力归属",   "capex 2.5% GDP，几乎全为私人资本", "私人寡头 / 租金社会"),
    ("F4 再分配",     "劳动份额 49.6% 创新低，无大规模再分配立法", "滞后 15–30 年 / 动荡"),
]
for f, e, v in score:
    print(f"  {f:<14} | {e:<44} | {v}")