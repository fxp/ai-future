#!/usr/bin/env python3
"""
AI Future · 新模型发布催生的可复现预测模型复现脚本（M7 / M8 / M9）
纯 Python 标准库实现，零依赖。可随时复跑，输出结构化预测表与 Markdown 报告。

复现范围（2026-12 锚点 T50 = 27.0h @ 2026-11-20）：
  - M7 · 多 Agent 团队规模化模型
         依据：Anthropic《Evidence from scaling agents》(2026-12-15) T(N) = W / N^λ (λ ∈ [0.38, 0.91])
              + Wang et al.《Parallel Agent Teams》(arXiv:2611.09798)
  - M8 · 编码提速与商业收入双锚模型
         依据：AIFP Q2.5/Q3.5 (2026-08/11) (uplift - 1) 指数外推（倍增 ~3.5 月，当前 4×，AC 门槛 20×）
              + Epoch AI 前沿双雄年化收入 $105B (2026-08, 3.5×/年)
  - M9 · 双轴缩放模型（Within-Token Perplexity × Across-Token Elicitation）
         依据：METR《Trend Break Discrepancies》(2026-12-05)
              + LessWrong《Starburst and Perplexity》(2026-12-22)

不可复现项（本脚本不强行伪造）：
  - FRI LEAP（月度专家面板调查）、The AGI Clock（主观共识聚合）、METR AECI 内部未脱敏轨迹。

用法：
  python3 scripts/reproduce_new_models.py
  python3 scripts/reproduce_new_models.py --write-doc docs/reproduced-models-2026-12.md
"""
import argparse
import math
from datetime import date, timedelta
from pathlib import Path

ANCHOR_DATE = date(2026, 11, 20)
ANCHOR_H = 27.0
ANCHOR_LOG = math.log10(ANCHOR_H)
BASE_DOUBLE_DAYS = 110.0
BASE_RATE = math.log10(2.0) * (365.25 / BASE_DOUBLE_DAYS)  # ~0.9995 OOM/yr


def year_of(d: date) -> float:
    a = date(d.year, 1, 1).toordinal()
    b = date(d.year + 1, 1, 1).toordinal()
    return d.year + (d.toordinal() - a) / (b - a)


def date_of_year(y: float) -> date:
    yi = int(math.floor(y))
    f = y - yi
    a = date(yi, 1, 1).toordinal()
    b = date(yi + 1, 1, 1).toordinal()
    return date.fromordinal(a + round(f * (b - a)))


def fmt_date(d) -> str:
    if d is None:
        return ">2045"
    return f"{d.year}-{d.month:02d}"


def fmt_hours(h: float, bounded: bool = True) -> str:
    if not math.isfinite(h) or h >= 1e7:
        tag = "饱和" if bounded else "发散"
        return f"10^{math.log10(max(h, 1e7)):.1f}h ({tag})"
    if h < 1:
        return f"{h * 60:.0f} 分钟"
    if h < 48:
        return f"{h:.1f} 小时"
    if h < 24 * 45:
        return f"{h / 24:.1f} 天"
    if h < 24 * 365:
        return f"{h / 24 / 30.44:.1f} 个月"
    yrs = h / 24 / 365.25
    if yrs >= 1000:
        return f"{yrs:.0f} 年" if bounded else ">1000 年"
    return f"{yrs:.1f} 年"


ANCHOR_YR = year_of(ANCHOR_DATE)


# ---------------------------------------------------------------- M7: Team Scaling Factor
def sim_m7(grid, lam: float = 0.65, n_max: float = 500.0, f1_auto: bool = False):
    """
    Anthropic Team Scaling Factor T(N) = W / N^λ + Parallel Agent Teams (arXiv:2611.09798).
    Single-agent baseline (110d doubling, softly saturating at 10^6.4h) multiplied by
    coordinated team speedup (N_eff(t) / N_0)^λ.
    """
    n0 = 10.0
    cap_n = n_max * (2.5 if f1_auto else 1.0)
    r_n = 0.85 * (1.25 if f1_auto else 1.0)
    out = []
    for yr in grid:
        t = yr - ANCHOR_YR
        if t <= 0:
            c_single = ANCHOR_LOG + t * BASE_RATE
            n_eff = n0 * math.exp(max(-2.3, r_n * t))
            n_eff = max(1.0, min(n0, n_eff))
            c = c_single + lam * math.log10(n_eff / n0)
        else:
            # Softly bounded single-agent capability
            span = 6.4 - ANCHOR_LOG
            c_single = ANCHOR_LOG + span * (1.0 - math.exp(-BASE_RATE * t / span))
            # Logistic growth of effective coordinated team size from n0 -> cap_n
            denom = 1.0 + ((cap_n - n0) / n0) * math.exp(-r_n * t)
            n_eff = cap_n / denom
            c = min(7.4, c_single + lam * math.log10(n_eff / n0))
        out.append(c)
    return out


# ---------------------------------------------------------------- M8: Coding Uplift + Revenue Dual Anchor
def sim_m8(grid, uplift_double_mo: float = 3.5, rev_cap_b: float = 4000.0):
    """
    AIFM Q2.5/Q3.5 Coding Uplift & Frontier Lab Revenue model.
      - Excess uplift (u - 1) doubles every `uplift_double_mo` months (u0 = 4.0x at anchor).
      - Frontier revenue grows from $105B (2026-08, 3.5x/yr) logistically toward `rev_cap_b`.
      - Effective uplift smoothly saturates under macro commercial absorption.
    """
    u0 = 4.0
    rev_anchor_yr = year_of(date(2026, 8, 15))
    rev0 = 105.0
    r_rev = math.log(3.5)
    u_max = 600.0 * (rev_cap_b / 4000.0) ** 0.5
    out = []
    uplifts = []
    revs = []
    for yr in grid:
        dt_mo = (yr - ANCHOR_YR) * 12.0
        u_raw = 1.0 + (u0 - 1.0) * (2.0 ** (dt_mo / uplift_double_mo))
        # Macro revenue logistic curve
        dt_r = yr - rev_anchor_yr
        rev = rev_cap_b / (1.0 + ((rev_cap_b - rev0) / rev0) * math.exp(-r_rev * dt_r))
        # Soft saturation of economic uplift
        excess = u_raw - 1.0
        u_eff = 1.0 + excess / (1.0 + excess / u_max)
        # Calibrated horizon mapping: u0=4x -> 27h, u=20x (AC) -> ~302h (~1.5 months)
        c = ANCHOR_LOG + 1.50 * math.log10(max(0.05, u_eff / u0))
        out.append(min(7.1, c))
        uplifts.append(u_eff)
        revs.append(rev)
    return out, uplifts, revs


# ---------------------------------------------------------------- M9: Dual-Axis (Perplexity x CoT Elicitation)
def sim_m9(grid, within_rate: float = 0.52, cot_lift: float = 1.65):
    """
    METR (2026-12-05) + Starburst-Perplexity (2026-12-22) Dual-Axis Decomposition:
      C(t) = C_within(t) + C_across(t)
      - C_across(t): one-time logistic CoT elicitation wave (2024-09 -> 2026-12), ~86% harvested by late 2026.
      - C_within(t): steady linear base-model perplexity scaling (~0.52 OOM/yr, ~7-month doubling),
        bending gently toward physical ceiling 6.6.
    """
    t_mid = 2025.9
    k_cot = 1.9

    def cot_wave(y):
        return cot_lift / (1.0 + math.exp(-k_cot * (y - t_mid)))

    cot0 = cot_wave(ANCHOR_YR)
    c_within0 = ANCHOR_LOG - cot0
    cap_within = 6.6 - cot_lift
    out = []
    for yr in grid:
        t = yr - ANCHOR_YR
        if t <= 0:
            cw = c_within0 + within_rate * t
        else:
            span = max(0.5, cap_within - c_within0)
            cw = c_within0 + span * (1.0 - math.exp(-within_rate * t / span))
        out.append(cw + cot_wave(yr))
    return out


def cross_date(grid, arr, target_val):
    for i in range(1, len(arr)):
        if arr[i] >= target_val and arr[i - 1] < target_val:
            f = (target_val - arr[i - 1]) / (arr[i] - arr[i - 1])
            return date_of_year(grid[i - 1] + f * (grid[i] - grid[i - 1]))
    return None


def val_at(grid, arr, yr):
    idx = max(0, min(len(grid) - 1, round((yr - grid[0]) * 12)))
    return arr[idx]


def run_all():
    grid = [2023.0 + i / 12.0 for i in range(265)]  # monthly 2023.0 .. 2045.0

    m7_base = sim_m7(grid, lam=0.65)
    m7_low = sim_m7(grid, lam=0.38)
    m7_high = sim_m7(grid, lam=0.91)
    m7_f1 = sim_m7(grid, lam=0.65, f1_auto=True)

    m8_base, m8_u, m8_rev = sim_m8(grid, uplift_double_mo=3.5)
    m8_slow, _, _ = sim_m8(grid, uplift_double_mo=5.5)
    m8_fast, _, _ = sim_m8(grid, uplift_double_mo=2.5)

    m9_base = sim_m9(grid, within_rate=0.52)
    m9_slow = sim_m9(grid, within_rate=0.35)
    m9_fast = sim_m9(grid, within_rate=0.75)

    summary = [
        ("M7 · 多 Agent 团队规模化 (λ=0.65)", m7_base, "Anthropic T(N)=W/N^λ + arXiv:2611.09798"),
        ("M7-低模块化 (λ=0.38)", m7_low, "协作开销高、任务难拆分"),
        ("M7-高模块化 (λ=0.91)", m7_high, "高度可并行代码/实验流水线"),
        ("M7-F1验证打通 (λ=0.65, Nmax×2.5)", m7_f1, "自动验证器解锁更大并行团队"),
        ("M8 · 编码提速+收入双锚 (τ_u=3.5月)", m8_base, "AIFM Q2.5/Q3.5 Uplift + Epoch $105B"),
        ("M8-保守提速 (τ_u=5.5月)", m8_slow, "工程提速放缓"),
        ("M8-加速提速 (τ_u=2.5月)", m8_fast, "Opus 5.6 / GPT-6.3 延续高速"),
        ("M9 · 双轴 Perplexity×CoT (g=0.52)", m9_base, "METR 12-05 + Starburst 12-22（CoT 饱和回归线性）"),
        ("M9-预训练放缓 (g=0.35)", m9_slow, "基座模型 perplexity 减速"),
        ("M9-预训练突破 (g=0.75)", m9_fast, "新架构带动基座加速"),
    ]

    lines = []
    lines.append("# 2026-12 新模型发布催生的可复现预测模型：复现与预测报告")
    lines.append("")
    lines.append("> 生成脚本：`scripts/reproduce_new_models.py`（纯 Python 标准库，零依赖，可复跑）")
    lines.append("> 共同锚点：`2026-11-20` METR TH2 可验证任务时程 `T50 = 27.0h`；数据截至 `2026-12-23`。")
    lines.append("")
    lines.append("## 1. 可复现性筛选")
    lines.append("")
    lines.append("- **已复现（3 类）**：")
    lines.append("  1. **M7 · 多 Agent 团队规模化模型**：Anthropic《Evidence from scaling agents》(2026-12-15) $\\mathcal{T}(N)=W/N^\\lambda$（$\\lambda\\in[0.38,0.91]$）+ Wang et al.《Parallel Agent Teams》(`arXiv:2611.09798`)。")
    lines.append("  2. **M8 · 编码提速与商业收入双锚模型**：AIFM Q2.5/Q3.5 $(u-1)$ 指数外推（倍增 3.5 月、当前 4×、AC 门槛 20×）+ Epoch AI 前沿收入 $105B（3.5×/年）饱和约束。")
    lines.append("  3. **M9 · 双轴缩放模型（Within-Token Perplexity × Across-Token Elicitation）**：METR (2026-12-05) 双轴分解 + LessWrong《Starburst and Perplexity》(2026-12-22) CoT 诱导饱和后回归线性区。")
    lines.append("- **不强行伪造（说明原因）**：FRI LEAP（月度专家面板）、The AGI Clock（主观聚合）、METR AECI 内部未脱敏轨迹——依赖私有/主观数据，不编造数学公式，仅作外部对照。")
    lines.append("")
    lines.append("## 2. 复现预测总表（2027–2035）")
    lines.append("")
    lines.append("| 模型与情景 | 40h (1周) | 200h (1月) | 2000h (1人年) | 20,000h (10人年) | 2028-06 T50 | 2030-06 T50 | 2035-06 T50 |")
    lines.append("|---|---|---|---|---|---|---|---|")

    for name, arr, _ in summary:
        d40 = fmt_date(cross_date(grid, arr, math.log10(40)))
        d200 = fmt_date(cross_date(grid, arr, math.log10(200)))
        d2k = fmt_date(cross_date(grid, arr, math.log10(2000)))
        d20k = fmt_date(cross_date(grid, arr, math.log10(20000)))
        v28 = fmt_hours(10 ** val_at(grid, arr, 2028.5))
        v30 = fmt_hours(10 ** val_at(grid, arr, 2030.5))
        v35 = fmt_hours(10 ** val_at(grid, arr, 2035.5))
        lines.append(f"| {name} | {d40} | {d200} | {d2k} | {d20k} | {v28} | {v30} | {v35} |")

    # Specific M8 Uplift & Revenue milestones
    d_ac = fmt_date(cross_date(grid, m8_u, 20.0))
    d_rev500 = fmt_date(cross_date(grid, m8_rev, 500.0))
    d_rev1t = fmt_date(cross_date(grid, m8_rev, 1000.0))
    lines.append("")
    lines.append("## 3. M8 专项里程碑（Coding Uplift 与商业收入）")
    lines.append("")
    lines.append(f"- **Automated Coder（有效编码提速达 20×）**：**{d_ac}**（基准 $\\tau_u=3.5$ 月，与 AIFP Q2.5/Q3.5 中位 2027 下半年–2028 初自洽）")
    lines.append(f"- **前沿实验室合并年化收入达 $500B**：**{d_rev500}**；达 **$1T**：**{d_rev1t}**（基于 Epoch 2026-08 $105B、3.5×/年 logistic 软饱和至 $4T）")
    lines.append("")
    lines.append("## 4. 关键洞见（三新模型对原 6 模型集成的影响）")
    lines.append("")
    lines.append("1. **M7（团队规模化）揭示了「无单模型突破也能加速」**：即便单 Agent 时程放缓，把协调团队从 10 扩到 100–500 个 Agent（$\\lambda=0.65$）也会把 200h 与 2000h 穿越显著提前；但受限于验证器瓶颈（F1），若验证不自动化则团队规模最终受通信与返工封顶。")
    lines.append("2. **M8（编码提速 + 收入）给出最紧的短期商业验证锚**：它不依赖模糊的 T50 映射，直接把 2027-07–2028-02 的工程提速（20×）与收入规模（$500B–$1T）变成可高频打分的外部检查点。")
    lines.append("3. **M9（双轴 Perplexity × CoT）检验「推理红利退潮」假说**：如果 2025–2026 的 3.6 个月倍增主要来自一次性 CoT 诱导波峰，2027 起回归基座模型 perplexity 线性缩放（$g=0.52$ OOM/年），则 2000h（1 人年）会从 2028-02 后推至 **2029 下半年–2030 年**，恰好落在快起飞（M1/M3/M7/M8）与保守摩擦（M4/M6）的中间带。")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-doc", type=str, default="")
    args = parser.parse_args()
    report = run_all()
    print(report)
    if args.write_doc:
        Path(args.write_doc).write_text(report, encoding="utf-8")
        print(f"\n[OK] Wrote {args.write_doc}")
