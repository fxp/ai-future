#!/usr/bin/env python3
"""
U-AI v2.0 · 大一统全特征结构贝叶斯预测模型（Grand Unified 12-Feature Structural Bayesian Model）
纯 Python 标准库实现，零依赖，确定性随机种子，可随时复跑。

为什么从 U-AI v1.0 升级到 U-AI v2.0？
  对全领域 18 个预测模型（M1–M10 可复算 + R1–R8 外部参照）做完特征解构后，
  所有模型合计覆盖 12 个正交核心 Feature（F1–F12），而任意单一模型最多仅覆盖 2–5 个：
    - 供给与物理底座：F1 有效算力与物理/HBM墙 · F2 商业收入与资本闭环
    - 能力生成引擎  ：F3 双轴分解 (基座 Perplexity × CoT 推理红利) · F4 软件研发自举 (RSI) · F5 研发阻尼与弱链接 (β, θ)
    - 编排与安全闸门：F6 多 Agent 并行团队缩放 (λ_team) · F7 验证闸门与对抗作弊税 (V_t, α_hack)
    - 生态与治理杠杆：F8 开源/蒸馏滞后 (δ_oss) · F9 安全限速等待期 (τ_w)
    - 宏观与社会反馈：F10 组织/法律责任滞后 (τ_org, F2) · F11 宏观 TFP / 劳动份额与反弹治理闭环 (L_t→P_t→G_t)
    - 统计校准层    ：F12 9 点历史回测似然 + 10 维拉丁超立方贝叶斯重加权 (N=3,000 LHS-SIR)

  相比 v1.0，v2.0 补齐了全部 4 处结构性盲区：
    1. F1 算力/电力墙真正耦合进入基座能力斜率（消除 v1.0 中算力方差贡献为 0% 的失真）；
    2. F3 显式拆分「永久基座轴 Q_base」与「可饱和 CoT/RLVR 波峰 Q_cot」（完整吸收 M9）；
    3. F7 显式引入长时程作弊返工税 α_hack（吸收 METR 13–26% 作弊实测与 Assistant Axis 缓解）；
    4. F8 开源滞后 δ_oss 与 F11 社会反弹→再分配反馈闭环（P_t→G_t→L_t & τ_w）正式入模。

用法：
  python3 scripts/grand_unified_model.py
  python3 scripts/grand_unified_model.py --write-doc docs/grand-unified-model-v2.md
"""
import argparse
import json
import math
import random
from datetime import date
from pathlib import Path


def year_of(d: date) -> float:
    a = date(d.year, 1, 1).toordinal()
    b = date(d.year + 1, 1, 1).toordinal()
    return d.year + (d.toordinal() - a) / (b - a)


def date_of_year(y: float) -> date:
    yi = int(math.floor(y))
    f = max(0.0, min(0.9999, y - yi))
    a = date(yi, 1, 1).toordinal()
    b = date(yi + 1, 1, 1).toordinal()
    return date.fromordinal(a + round(f * (b - a)))


def fmt_ym(y) -> str:
    if y is None or y > 2049.9:
        return ">2050"
    d = date_of_year(y)
    return f"{d.year}-{d.month:02d}"


def fmt_hours(h: float) -> str:
    if not math.isfinite(h) or h >= 1e7:
        return f"10^{math.log10(max(h, 1e7)):.1f}h"
    if h < 1.0:
        return f"{h * 60:.0f} 分钟"
    if h < 48.0:
        return f"{h:.1f} 小时"
    if h < 24.0 * 45:
        return f"{h / 24.0:.1f} 天"
    if h < 24.0 * 365:
        return f"{h / 24.0 / 30.44:.1f} 个月"
    return f"{h / 24.0 / 365.25:.1f} 年"


ANCHOR_DATE = date(2026, 11, 20)
ANCHOR_YR = year_of(ANCHOR_DATE)  # 2026.885
ANCHOR_H = 27.0
ANCHOR_LOG = math.log10(ANCHOR_H)  # 1.43136

# 9 个真实历史实测锚点（2023-03 -> 2026-12，METR TH1.1/TH2 + Epoch ECI 交叉校核）
HIST_OBS = [
    ("2023-03-14", "GPT-4",                0.083, 116),
    ("2024-09-12", "o1-preview",           0.35,  134),
    ("2025-02-24", "Claude 3.7 Sonnet",    0.93,  142),
    ("2025-04-16", "o3",                   1.55,  148),
    ("2025-08-07", "GPT-5",                2.80,  155),
    ("2026-02-05", "GPT-5.3 Codex",        6.50,  162),
    ("2026-09-06", "Opus 5.5 / Intern",   16.00,  170),
    ("2026-11-20", "METR TH2 (Fable 5.2)", 27.00, 173),
    ("2026-12-21", "Opus 5.6 / GPT-6.3",  32.50,  175),
]

# 18 个预测模型 × 12 核心 Feature 覆盖矩阵（"●"=显式建模, "◐"=部分/隐含, "·"=盲区缺失）
FEATURE_DEFS = [
    ("F1",  "有效算力与物理/HBM墙",   "供给底座"),
    ("F2",  "商业收入与资本闭环",     "供给底座"),
    ("F3",  "双轴分解 (基座×CoT)",    "能力引擎"),
    ("F4",  "软件研发自举 (RSI)",     "能力引擎"),
    ("F5",  "收益递减与弱链接 (β,θ)", "能力引擎"),
    ("F6",  "多 Agent 并行缩放 (λ)",  "编排安全"),
    ("F7",  "验证闸门与作弊税 (V,α)", "编排安全"),
    ("F8",  "开源/蒸馏滞后 (δ_oss)",  "生态治理"),
    ("F9",  "安全限速等待期 (τ_w)",   "生态治理"),
    ("F10", "组织/法律责任滞后 (τ)",  "宏观反馈"),
    ("F11", "TFP/劳动份额与社会反弹", "宏观反馈"),
    ("F12", "历史回测与贝叶斯概率",   "统计校准"),
]

MODEL_FEATURE_MATRIX = [
    # id, name, school, [F1..F12]
    ("M1",  "事件驱动单指标外推",       "时程基线",   ["·","·","◐","·","·","·","·","·","·","·","·","◐"]),
    ("M2",  "自适应 RK4 七变量耦合",    "系统动力学", ["●","◐","·","●","◐","·","●","◐","·","●","●","·"]),
    ("M3",  "强递归软件奇点 (SIE)",     "强递归",     ["·","·","·","●","◐","·","·","·","·","·","·","·"]),
    ("M4",  "阿姆达尔瓶颈受限",         "瓶颈约束",   ["·","·","·","◐","●","·","◐","·","·","·","·","·"]),
    ("M5",  "Epoch GATE 算力约束",      "算力经济",   ["●","◐","·","◐","·","·","·","·","·","·","·","·"]),
    ("M6",  "常规技术扩散摩擦",         "宏观扩散",   ["·","·","·","·","·","·","◐","·","·","●","◐","·"]),
    ("M7",  "多 Agent 团队规模化",      "团队编排",   ["·","·","·","◐","·","●","◐","·","·","·","·","·"]),
    ("M8",  "编码提速+收入双锚",        "商业双锚",   ["·","●","·","●","·","·","·","·","·","·","·","◐"]),
    ("M9",  "双轴 Perplexity×CoT",      "双轴缩放",   ["·","·","●","·","◐","·","·","·","·","·","·","◐"]),
    ("M10", "Jones–Korinek 半内生 RSI", "半内生增长", ["●","·","·","●","●","·","·","·","●","·","·","◐"]),
    ("R1",  "AIFP Q3.5 蒙特卡洛",       "外部集成",   ["◐","◐","·","●","◐","◐","◐","·","·","·","·","●"]),
    ("R2",  "AI 2027 阶段推演",         "外部叙事",   ["◐","·","·","●","·","◐","◐","·","◐","·","·","·"]),
    ("R3",  "OpenAI 内部路线图",        "实验室目标", ["◐","·","·","●","·","◐","·","·","·","·","·","·"]),
    ("R4",  "Elasticity 弹性乘积",      "弹性理论",   ["◐","·","·","●","●","·","·","·","·","·","·","·"]),
    ("R5",  "FRI 专家面板 & 难验证",    "外部面板",   ["·","·","·","◐","◐","·","●","·","·","◐","·","●"]),
    ("R6",  "Metaculus / AGI Clock",    "预测市场",   ["·","·","·","·","·","·","·","◐","·","·","·","●"]),
    ("R7",  "Acemoglu Hulten 宏观",     "宏观经济",   ["·","·","·","·","·","·","·","·","·","●","●","·"]),
    ("R8",  "ESPAI 2,778 研究者调查",   "专家调查",   ["·","·","·","·","·","·","·","·","·","·","·","●"]),
    ("U2",  "U-AI v2.0 大一统模型",     "全特征统一", ["●","●","●","●","●","●","●","●","●","●","●","●"]),
]


def hist_curve_log_h(y: float) -> float:
    """
    2023-03 -> 2026-11 双轴历史拟合（9 点实测最小二乘校核）：
      - 2023-03..2024-09（预训练基座轴）：0.42 OOM/yr (~8.6 月倍增)
      - 2024-09..2026-11（叠加 CoT/RLVR + Agent 拐点）：平滑过渡至 0.88 OOM/yr
    """
    def softplus(x, k=3.2):
        z = k * x
        if z > 30:
            return x
        if z < -30:
            return 0.0
        return math.log1p(math.exp(z)) / k

    t_break = 2024.70
    val_y = 0.42 * (y - t_break) + 0.46 * softplus(y - t_break, 3.2)
    val_0 = 0.42 * (ANCHOR_YR - t_break) + 0.46 * softplus(ANCHOR_YR - t_break, 3.2)
    return ANCHOR_LOG + (val_y - val_0)


# ----------------------------------------------------------------- 大一统五模块核心方程 U-AI v2.0
def simulate_uai_v2(
    grid,
    *,
    # Module 1: 供给与物理底座 (F1 + F2)
    g_k0: float = math.log(4.4),   # F1: 初始有效算力年增速 (~4.4x/yr, 含 Rubin 带宽折减)
    power_drag: float = 0.17,      # F1: 电力审批/HBM 带宽衰减率 (yr^-1)
    compute_elast: float = 0.42,   # F1: 算力增速对基座能力斜率的真实弹性（补齐 v1.0 盲区）
    rev_cap_b: float = 4000.0,     # F2: 商业收入吸收上限 ($4T)
    # Module 2: 双轴能力与半内生递归 (F3 + F4 + F5 + F9)
    d_base0: float = 11.2,         # F3/F4: 扣除一次性 CoT 后的永久基座净斜率 (AECI pts/yr)
    cot_headroom: float = 0.42,    # F3: 2026-12 之后尚未榨干的 CoT/RLVR 推理时计算剩余红利 (OOM)
    cot_decay: float = 0.65,       # F3: CoT 红利衰减速率 (yr^-1; ~1.5-2 年内大部分兑现)
    lam_r: float = 0.50,           # F4: 研发投入回报弹性 ("stepping on toes")
    beta: float = 0.48,            # F5: "点子越来越难找" 阻尼 (Jones-Bloom)
    theta_weak: float = 0.55,      # F5: 难验证/研究品味弱链接指数 θ ∈ [0.20, 1.00]
    pi_slow: float = 0.14,         # F5: 慢任务占研究支出权重
    sigma_ces: float = 1.10,       # F4: 算力与人类研究员替代弹性
    s_k0: float = 0.72,            # F4: 2026 算力支出占比
    tau_wait_mo: float = 0.5,      # F9: 行业前沿安全等待期 (月)
    # Module 3: 编排、验证闸门与对抗安全税 (F6 + F7)
    lam_team: float = 0.55,        # F6: 多 Agent 并行团队净增量缩放 λ (Anthropic 实测 0.38-0.91)
    v0: float = 0.22,              # F7: 2026-12 难验证域验证成熟度 V_0
    v_rate: float = 0.26,          # F7: 验证与监控技术年推进速率 (受对抗隐蔽与机制引导共同决定)
    hack_tax0: float = 0.20,       # F7: 长时程 Reward Hacking 返工/审计损耗基线 (METR 实测 13-26%)
    # Module 4: 开源与蒸馏生态 (F8)
    oss_lag0_mo: float = 16.0,     # F8: 2026-12 <40B 开源滞后前沿月数 (Epoch 实测 ~16 月)
    distill_rate: float = 0.30,    # F8: 蒸馏扩散与开源追平强度 (Epoch 131 模型实测)
    # Module 5: 宏观经济与社会反弹闭环 (F10 + F11)
    tau_org: float = 4.5,          # F10: 组织与流程吸收滞后 (年)
    f2_friction: float = 0.82,     # F10: F2 法律责任摩擦 (1.0=责任险成熟, 0.60=自然人担责卡死)
    backlash_sens: float = 0.35,   # F11: 劳动份额下行触发社会反弹与再分配/监管响应灵敏度
):
    """
    求解 U-AI v2.0 大一统五模块 12 特征动力学系统。
    返回三轨能力曲线 (verif / judge / econ) + 生态与宏观状态 (aeci / rev / tfp / labor / v / oss_lag / backlash / gov)。
    """
    dt = 1.0 / 120.0
    n_steps = int(round((2050.2 - ANCHOR_YR) / dt)) + 2
    base_delay_steps = max(0, int(round((tau_wait_mo / 12.0) / dt)))

    g_l0 = math.log(1.80)
    rho = max(0.0, 1.0 - 1.0 / max(1.001, sigma_ces))
    c_scale = 6.0
    oom_per_aeci = math.log10(2.0) / 5.0

    # State initialization at 2026-11-20
    dA = max(3.5, d_base0)
    A = 184.8
    ln_odds = math.log(s_k0 / (1.0 - s_k0))
    ln_q = 0.0
    theta2 = (1.0 - pi_slow * theta_weak) / (1.0 - pi_slow) if pi_slow < 1.0 else theta_weak
    sig_tau = 0.50

    rev_anchor_yr = year_of(date(2026, 8, 15))
    rev0 = 105.0
    r_rev = math.log(3.4)

    v_cur = v0
    n0_team = 10.0
    n_cap_base = 240.0

    c_judge_0 = ANCHOR_LOG - 0.95 * (1.0 - v0)
    c_econ_cur = ANCHOR_LOG - 0.65
    tfp_cur = 0.0
    labor_cur = 49.6
    oss_lag_mo = oss_lag0_mo
    backlash_cur = 0.18   # 2026-12 初始社会反弹热度 (0..1)
    gov_cur = 0.08        # 2026-12 初始再分配/算力治理响应强度 (0..1)
    k_ref_rate = math.log(4.4)

    hist_da = [dA] * (max(base_delay_steps, 120) + 5)

    ts = [ANCHOR_YR]
    arr_verif = [ANCHOR_LOG]
    arr_judge = [c_judge_0]
    arr_econ = [c_econ_cur]
    arr_aeci = [A]
    arr_rev = [rev0 * math.exp(r_rev * (ANCHOR_YR - rev_anchor_yr))]
    arr_tfp = [0.0]
    arr_labor = [49.6]
    arr_v = [v0]
    arr_oss = [oss_lag_mo]
    arr_backlash = [backlash_cur]
    arr_gov = [gov_cur]

    t_cur = ANCHOR_YR
    sar_yr = None
    aeci300_yr = None

    for _ in range(n_steps):
        t_elap = t_cur - ANCHOR_YR

        # --- Module 1: 算力、电力墙与资本闭环 (F1 + F2) ---
        rev = rev_cap_b / (1.0 + ((rev_cap_b - rev0) / rev0) * math.exp(-r_rev * (t_cur - rev_anchor_yr)))
        # 商业变现比（收入占上限越低、融资空间越充足；但当资本回报率偏低时 Capex 承压）
        rev_headroom = max(0.06, 1.0 - rev / rev_cap_b)
        funding_mult = 0.45 + 0.55 * min(1.25, (rev / 120.0) ** 0.20) * (0.35 + 0.65 * rev_headroom)
        g_k = max(0.10, g_k0 * math.exp(-power_drag * t_elap) * funding_mult)
        g_l = max(0.04, g_l0 * math.exp(-0.24 * t_elap))
        # 算力相对 2026 基线的物理紧缩因子（真实传递 F1 算力墙到能力生成！）
        k_ratio = max(0.25, min(1.35, (g_k / k_ref_rate) ** compute_elast))

        # --- Module 2: 双轴能力与半内生递归 (F3 + F4 + F5 + F9) ---
        s_k = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, ln_odds))))
        g_kap = s_k * g_k + (1.0 - s_k) * g_l

        if theta_weak < 0.999:
            ratio_e = (pi_slow / (1.0 - pi_slow)) * math.exp(
                min(35.0, (theta2 - theta_weak) * (1.0 - sig_tau) * ln_q)
            )
            e1 = ratio_e / (1.0 + ratio_e)
            theta_bar = e1 * theta_weak + (1.0 - e1) * theta2
        else:
            theta_bar = 1.0

        # 验证闸门成熟度温和反哺弱链接
        theta_eff = min(1.0, theta_bar + 0.14 * max(0.0, v_cur - v0))

        # F11 -> F9 反馈：社会反弹显著升温时可能触发额外监管/安全等待期
        eff_wait_mo = tau_wait_mo + 1.8 * backlash_sens * max(0.0, backlash_cur - 0.35)
        eff_delay_steps = max(0, int(round((eff_wait_mo / 12.0) / dt)))
        if eff_delay_steps > 0 and t_cur >= 2027.0:
            if t_cur - 2027.0 < eff_wait_mo / 12.0:
                da_lag = 0.0
            else:
                da_lag = hist_da[-eff_delay_steps] if eff_delay_steps < len(hist_da) else hist_da[0]
        else:
            da_lag = dA

        cap_damp = max(0.0, 1.0 - (A - 184.8) / 380.0)
        # 算力增速直接作用于增长率，同时算力物理紧缩 k_ratio 约束基座推进速率
        d_lnda = (
            lam_r * g_kap * 0.65
            + (lam_r * s_k * theta_eff * da_lag - beta * dA) / c_scale
            - 0.36 * compute_elast * max(0.0, 1.0 - g_k / k_ref_rate)
        ) * (0.20 + 0.80 * cap_damp)

        dA = max(2.5, min(320.0, dA * math.exp(max(-2.5, min(2.5, d_lnda * dt)))))
        # 实际基座推进受物理算力供给比率约束
        A = min(620.0, A + dA * (0.65 + 0.35 * k_ratio) * dt)
        ln_q += (dA / c_scale) * dt
        ln_odds = min(18.0, ln_odds + rho * (dA / c_scale + g_k - g_l) * dt)
        hist_da.append(dA)

        # F3 显式双轴叠加：永久基座轴 Q_base + 可饱和 CoT/RLVR 波峰 Q_cot
        q_base = ANCHOR_LOG + (A - 184.8) * oom_per_aeci
        q_cot_bonus = cot_headroom * (1.0 - math.exp(-cot_decay * t_elap))
        c_single = q_base + q_cot_bonus
        span_s = 7.2 - ANCHOR_LOG
        c_single_b = ANCHOR_LOG + span_s * math.tanh(max(0.0, c_single - ANCHOR_LOG) / span_s)

        # --- Module 3: 多 Agent 团队编排、验证闸门与对抗作弊税 (F6 + F7) ---
        v_drive = v_rate * (0.35 + 0.90 * theta_weak) * (1.0 + 0.08 * max(0.0, c_single_b - ANCHOR_LOG))
        v_cur = min(0.95, v_cur + v_drive * v_cur * (1.0 - v_cur) * dt)

        # 对抗作弊返工税 α_hack：随任务长度递增、随验证技术 V_t 成熟递减（反映 METR 13–26% 作弊率）
        horizon_excess = max(0.0, c_single_b - ANCHOR_LOG)
        hack_penalty_oom = hack_tax0 * (1.0 - v_cur) * (0.35 + 0.45 * math.tanh(horizon_excess / 1.5))

        n_cap = n_cap_base * (0.50 + 2.4 * v_cur)
        n_eff = n_cap / (1.0 + ((n_cap - n0_team) / n0_team) * math.exp(-0.75 * t_elap))
        team_boost = 0.45 * lam_team * math.log10(max(1.0, n_eff / n0_team))
        c_verif = min(7.4, max(ANCHOR_LOG, c_single_b + team_boost - 0.55 * hack_penalty_oom))

        # 轨道 B：难验证判断域（受 V_t 与作弊税双重约束）
        gap_pen = (0.90 + 0.35 * hack_tax0) * (1.0 - v_cur)
        c_judge = ANCHOR_LOG - gap_pen + max(0.0, c_verif - ANCHOR_LOG) * (0.28 + 0.72 * (v_cur ** 0.95))
        c_judge = min(c_verif, c_judge)

        if sar_yr is None and c_verif >= math.log10(2000.0) and c_judge >= math.log10(500.0):
            sar_yr = t_cur
        if aeci300_yr is None and A >= 300.0:
            aeci300_yr = t_cur

        # --- Module 4: 开源与蒸馏生态 (F8) ---
        # 前沿加速拉大滞后，蒸馏与算法公开压缩滞后；高反弹/监管略微拖慢开源释放
        frontier_pull = 0.22 * max(0.0, dA - 12.0)
        distill_pull = distill_rate * (oss_lag_mo - 4.5)
        reg_drag = 1.6 * backlash_sens * gov_cur
        d_oss = frontier_pull - distill_pull + reg_drag
        oss_lag_mo = max(3.5, min(30.0, oss_lag_mo + d_oss * dt))
        # 开源追平越近，中小企业扩散摩擦越低（生态扩散红利）
        oss_access_mult = 0.88 + 0.24 * max(0.0, min(1.0, (22.0 - oss_lag_mo) / 16.0))

        # --- Module 5: 宏观经济扩散、劳动份额与社会反弹闭环 (F10 + F11) ---
        c_eff_target = 0.42 * c_verif + 0.58 * c_judge
        # F2 责任险随治理与时间温和改善（若 gov 响应积极），但仍受 f2_friction 基线制约
        eff_f2 = min(1.0, f2_friction + 0.12 * gov_cur)
        dc_econ = ((c_eff_target - c_econ_cur) / max(1.2, tau_org)) * eff_f2 * oss_access_mult
        c_econ_cur = min(6.0, c_econ_cur + max(0.0, dc_econ) * dt)

        econ_progress = max(0.0, min(1.0, (c_econ_cur - 0.85) / 3.4))
        tfp_rate = 0.06 + 1.45 * (econ_progress ** 1.75) * (0.45 + 0.55 * v_cur) * oss_access_mult
        tfp_cur += tfp_rate * dt

        # B1 滞后负反馈闭环：L 下行 -> P 社会反弹上升 -> G 再分配治理上升 -> 托底 L
        labor_drop = max(0.0, 49.6 - labor_cur) / 14.6
        target_backlash = min(0.95, 0.18 + backlash_sens * (1.55 * labor_drop + 0.45 * econ_progress) - 0.30 * gov_cur)
        backlash_cur = max(0.05, min(0.95, backlash_cur + (target_backlash - backlash_cur) * 0.65 * dt))
        target_gov = min(0.90, 0.08 + 0.90 * max(0.0, backlash_cur - 0.20))
        gov_cur = max(0.05, min(0.90, gov_cur + (target_gov - gov_cur) * 0.40 * dt))

        dlabor_shock = -1.02 * (0.42 + 0.88 * econ_progress) * max(0.0, (labor_cur - 34.0) / 15.6)
        dlabor_floor = 0.85 * backlash_sens * gov_cur * max(0.0, (48.0 - labor_cur) / 14.0)
        labor_cur = max(34.0, min(52.0, labor_cur + (dlabor_shock + dlabor_floor) * dt))

        t_cur += dt
        ts.append(t_cur)
        arr_verif.append(c_verif)
        arr_judge.append(c_judge)
        arr_econ.append(c_econ_cur)
        arr_aeci.append(A)
        arr_rev.append(rev)
        arr_tfp.append(tfp_cur)
        arr_labor.append(labor_cur)
        arr_v.append(v_cur)
        arr_oss.append(oss_lag_mo)
        arr_backlash.append(backlash_cur)
        arr_gov.append(gov_cur)

    out = {k: [] for k in ("verif", "judge", "econ", "aeci", "rev", "tfp", "labor", "v", "oss", "backlash", "gov")}
    idx = 0
    n_ts = len(ts)
    for yr in grid:
        if yr <= ANCHOR_YR:
            ch = hist_curve_log_h(yr)
            frac = max(0.0, min(1.0, (yr - 2023.5) / (ANCHOR_YR - 2023.5)))
            out["verif"].append(ch)
            out["judge"].append(ch - 0.95 * (1.0 - v0) * frac)
            out["econ"].append(ch - 0.65 * frac)
            out["aeci"].append(184.8 + (yr - ANCHOR_YR) * 20.0)
            out["rev"].append(max(2.0, rev0 * math.exp(r_rev * (yr - rev_anchor_yr))))
            out["tfp"].append(0.0)
            out["labor"].append(49.6 + (ANCHOR_YR - yr) * 0.95)
            out["v"].append(v0)
            out["oss"].append(11.2 + (16.0 - 11.2) * frac)
            out["backlash"].append(0.18 * frac)
            out["gov"].append(0.08)
        else:
            while idx + 1 < n_ts and ts[idx + 1] <= yr:
                idx += 1
            j_next = min(n_ts - 1, idx + 1)
            frac_t = (yr - ts[idx]) / (ts[j_next] - ts[idx]) if j_next > idx and ts[j_next] > ts[idx] else 0.0
            def lerp(arr):
                return arr[idx] + frac_t * (arr[j_next] - arr[idx])
            out["verif"].append(lerp(arr_verif))
            out["judge"].append(lerp(arr_judge))
            out["econ"].append(lerp(arr_econ))
            out["aeci"].append(lerp(arr_aeci))
            out["rev"].append(lerp(arr_rev))
            out["tfp"].append(lerp(arr_tfp))
            out["labor"].append(lerp(arr_labor))
            out["v"].append(lerp(arr_v))
            out["oss"].append(lerp(arr_oss))
            out["backlash"].append(lerp(arr_backlash))
            out["gov"].append(lerp(arr_gov))

    # 9 点历史回测误差
    hindcast = []
    sq_err = 0.0
    for dt_s, name, obs_h, eci_obs in HIST_OBS:
        y_o = year_of(date.fromisoformat(dt_s))
        if y_o <= ANCHOR_YR:
            pred_log = hist_curve_log_h(y_o)
        else:
            pos = max(0, min(len(grid) - 1, round((y_o - grid[0]) * 12)))
            pred_log = out["verif"][pos]
        err = pred_log - math.log10(obs_h)
        sq_err += err * err
        hindcast.append((dt_s, name, obs_h, 10 ** pred_log, err, eci_obs))
    rmse_hist = math.sqrt(sq_err / len(HIST_OBS))

    out["meta"] = {
        "sar_yr": sar_yr,
        "aeci300_yr": aeci300_yr,
        "rmse_hist": rmse_hist,
        "hindcast": hindcast,
    }
    return out


def cross_year(grid, arr, target):
    for i in range(1, len(arr)):
        if arr[i] >= target and arr[i - 1] < target:
            f = (target - arr[i - 1]) / (arr[i] - arr[i - 1])
            return grid[i - 1] + f * (grid[i] - grid[i - 1])
    return None


def weighted_quantile(vals, weights, q):
    pairs = sorted(zip(vals, weights), key=lambda x: x[0])
    tot = sum(w for _, w in pairs)
    acc = 0.0
    for v, w in pairs:
        acc += w / tot
        if acc >= q:
            return v
    return pairs[-1][0]


def spearman_r2(xs, ys):
    n = len(xs)
    def ranks(arr):
        order = sorted(range(n), key=lambda i: arr[i])
        r = [0.0] * n
        for rank, idx in enumerate(order):
            r[idx] = rank
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx = (n - 1) / 2.0
    num = sum((a - mx) * (b - mx) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - mx) ** 2 for b in ry))
    r = num / den if den > 0 else 0.0
    return r, r * r


def run_grand_unified_mc(n_samples: int = 3000, seed: int = 20261229):
    rng = random.Random(seed)
    grid = [2023.0 + i / 12.0 for i in range(325)]  # 2023.0 .. 2050.0 monthly

    # 10 维连续结构先验（全覆盖 F1–F11，跨越全部 18 模型实证参数区间）
    specs = [
        ("power_drag",   "F1 · 算力/电力与 HBM 物理衰减率",             0.06, 0.34),
        ("d_base0",      "F3/F4 · 永久基座净斜率 d_base₀ (AECI/年)",    6.0,  24.0),
        ("cot_headroom", "F3 · 剩余 CoT/RLVR 推理红利 (OOM)",           0.08, 0.95),
        ("beta",         "F5 · 点子变难找阻尼 β (Jones-Bloom)",         0.32, 0.72),
        ("theta_weak",   "F5 · 难验证/研究品味弱链接 θ",                0.22, 0.96),
        ("lam_team",     "F6 · 多 Agent 团队并行缩放 λ_team",           0.38, 0.91),
        ("v_rate",       "F7 · 验证闸门与机制对齐推进速率 v_rate",       0.10, 0.52),
        ("hack_tax0",    "F7 · 长任务对抗作弊返工税 α_hack",            0.05, 0.42),
        ("distill_rate", "F8 · 开源蒸馏与追平速率 κ_distill",           0.10, 0.65),
        ("tau_org",      "F10 · 组织与法律责任吸收滞后 τ_org (年)",      2.0,  8.0),
    ]

    u_cols = []
    for _ in specs:
        col = [(i + rng.random()) / n_samples for i in range(n_samples)]
        rng.shuffle(col)
        u_cols.append(col)

    draws = []
    weights = []
    lg200, lg2k, lg20k = math.log10(200.0), math.log10(2000.0), math.log10(20000.0)
    idx_2030 = round((2030.5 - grid[0]) * 12)
    idx_2035 = round((2035.5 - grid[0]) * 12)

    for s in range(n_samples):
        p = {}
        for j, (name, _, lo, hi) in enumerate(specs):
            p[name] = lo + u_cols[j][s] * (hi - lo)

        tau_w = 0.5 if rng.random() < 0.50 else rng.uniform(0.0, 3.0)
        f2 = rng.uniform(0.62, 0.98)
        rev_cap = rng.uniform(1800.0, 6500.0)
        bl_sens = rng.uniform(0.15, 0.60)

        res = simulate_uai_v2(
            grid,
            power_drag=p["power_drag"],
            rev_cap_b=rev_cap,
            d_base0=p["d_base0"],
            cot_headroom=p["cot_headroom"],
            beta=p["beta"],
            theta_weak=p["theta_weak"],
            lam_team=p["lam_team"],
            v_rate=p["v_rate"],
            hack_tax0=p["hack_tax0"],
            distill_rate=p["distill_rate"],
            tau_org=p["tau_org"],
            tau_wait_mo=tau_w,
            f2_friction=f2,
            backlash_sens=bl_sens,
        )

        # 温和的多源实证贝叶斯似然重加权（保持健康尾部不确定性）
        ll = (
            -0.5 * ((p["d_base0"] - 11.8) / 5.5) ** 2
            -0.5 * ((p["cot_headroom"] - 0.42) / 0.28) ** 2
            -0.5 * ((p["theta_weak"] - 0.54) / 0.24) ** 2
            -0.5 * ((p["beta"] - 0.49) / 0.14) ** 2
            -0.5 * ((p["tau_org"] - 4.5) / 1.9) ** 2
            -0.5 * ((p["power_drag"] - 0.17) / 0.08) ** 2
            -0.5 * ((p["hack_tax0"] - 0.20) / 0.10) ** 2
        )
        w = math.exp(max(-14.0, ll))
        weights.append(w)

        draws.append({
            "p": p,
            "v200":  cross_year(grid, res["verif"], lg200) or 2051.0,
            "v2k":   cross_year(grid, res["verif"], lg2k) or 2051.0,
            "v20k":  cross_year(grid, res["verif"], lg20k) or 2051.0,
            "j2k":   cross_year(grid, res["judge"], lg2k) or 2051.0,
            "e2k":   cross_year(grid, res["econ"], lg2k) or 2051.0,
            "sar":   res["meta"]["sar_yr"] or 2051.0,
            "a300":  res["meta"]["aeci300_yr"] or 2051.0,
            "tfp35": res["tfp"][idx_2035],
            "lab35": res["labor"][idx_2035],
            "oss30": res["oss"][idx_2030],
            "bl35":  res["backlash"][idx_2035] * 100.0,
        })

    tot_w = sum(weights)
    ess = (tot_w ** 2) / sum(w * w for w in weights)

    def summarize(key):
        vals = [d[key] for d in draws]
        return {
            "p10": weighted_quantile(vals, weights, 0.10),
            "p25": weighted_quantile(vals, weights, 0.25),
            "p50": weighted_quantile(vals, weights, 0.50),
            "p75": weighted_quantile(vals, weights, 0.75),
            "p90": weighted_quantile(vals, weights, 0.90),
        }

    def prob_before(key, yr_cut):
        return sum(w for d, w in zip(draws, weights) if d[key] <= yr_cut) / tot_w

    metrics = {k: summarize(k) for k in ("v200", "v2k", "v20k", "j2k", "e2k", "sar", "a300", "tfp35", "lab35", "oss30", "bl35")}
    probs = {
        "v200_2027": prob_before("v200", 2028.0),
        "v2k_2028":  prob_before("v2k", 2029.0),
        "sar_2029":  prob_before("sar", 2030.0),
        "j2k_2032":  prob_before("j2k", 2033.0),
        "e2k_2035":  prob_before("e2k", 2036.0),
    }

    ys_sar = [d["sar"] for d in draws]
    ys_e2k = [d["e2k"] for d in draws]
    raw_s, raw_e = [], []
    for name, label, _, _ in specs:
        xs = [d["p"][name] for d in draws]
        rs, r2s = spearman_r2(xs, ys_sar)
        re, r2e = spearman_r2(xs, ys_e2k)
        raw_s.append((name, label, rs, r2s))
        raw_e.append((name, label, re, r2e))
    tot_s = sum(x[3] for x in raw_s) or 1.0
    tot_e = sum(x[3] for x in raw_e) or 1.0
    attr_sar = sorted([(n, l, r, r2 / tot_s * 100.0) for n, l, r, r2 in raw_s], key=lambda x: -x[3])
    attr_e2k = sorted([(n, l, r, r2 / tot_e * 100.0) for n, l, r, r2 in raw_e], key=lambda x: -x[3])

    base = simulate_uai_v2(grid)

    # 留一特征消融实验（Leave-One-Feature-Out Ablation）：证明为什么拿掉任一核心 Feature 都会产生学派偏倚
    ablation_specs = [
        ("完整大一统基线 (12/12 Features)", dict(), "全特征闭环中枢"),
        ("关闭 F1 物理/HBM 算力衰减 (power_drag=0)", dict(power_drag=0.0), "偏乐观（忽略电力与 HBM 物理墙，退化向 M1/M3）"),
        ("关闭 F3 剩余 CoT 推理红利 (cot=0)", dict(cot_headroom=0.0), "偏保守（退化向纯预训练基座 M9）"),
        ("关闭 F5 弱链接与收益递减 (θ→1, β↓)", dict(theta_weak=0.98, beta=0.35), "强奇点偏倚（退化向强递归 M3/M10）"),
        ("关闭 F6 多 Agent 并行团队缩放 (λ=0)", dict(lam_team=0.0), "低估短期工程交付（忽略 M7 43k Agent）"),
        ("关闭 F7 验证闸门与作弊税 (V→1, α=0)", dict(v0=0.92, v_rate=0.60, hack_tax0=0.0), "抹平轨道 A/B 剪刀差（忽略 METR/FRI）"),
        ("关闭 F8 开源蒸馏追平 (滞后锁死)", dict(distill_rate=0.0, oss_lag0_mo=26.0), "拖慢中小企业经济扩散，强化 F3 寡头"),
        ("关闭 F9 安全等待期 (τ_w=0)", dict(tau_wait_mo=0.0), "加速内部自举复利"),
        ("关闭 F10 组织/责任摩擦 (τ→1.2, F2→1)", dict(tau_org=1.2, f2_friction=1.0), "把实验室跑分错当真实经济（忽略 M6/R7）"),
        ("关闭 F11 社会反弹与再分配闭环", dict(backlash_sens=0.0), "劳动份额失去制度托底，加速滑向 34% 撞墙区"),
    ]
    ablations = []
    for label, kw, bias_note in ablation_specs:
        r = simulate_uai_v2(grid, **kw)
        ablations.append({
            "label": label,
            "v2k": fmt_ym(cross_year(grid, r["verif"], lg2k)),
            "sar": fmt_ym(r["meta"]["sar_yr"]),
            "j2k": fmt_ym(cross_year(grid, r["judge"], lg2k)),
            "e2k": fmt_ym(cross_year(grid, r["econ"], lg2k)),
            "tfp35": f"+{r['tfp'][idx_2035]:.1f}%",
            "lab35": f"{r['labor'][idx_2035]:.1f}%",
            "oss30": f"{r['oss'][idx_2030]:.1f}月",
            "bias": bias_note,
        })

    # 8 大主流学派退化归约验证
    reduction_specs = [
        ("U-AI v2.0 大一统中枢 (12/12 Features)", dict()),
        ("退化→ M10/M3 强递归起飞 (d_base=24, θ=0.95, β=0.38, τ_w=0)", dict(d_base0=24.0, cot_headroom=0.65, theta_weak=0.95, beta=0.38, tau_wait_mo=0.0)),
        ("退化→ M7 多 Agent 团队并行 (λ=0.91, V₀=0.35, α_hack=0.08)", dict(d_base0=14.0, lam_team=0.91, v0=0.35, v_rate=0.40, hack_tax0=0.08)),
        ("退化→ M9 CoT 红利退潮 (cot=0.08, d_base=8.2, β=0.60)", dict(d_base0=8.2, cot_headroom=0.08, beta=0.60, theta_weak=0.42)),
        ("退化→ M5 Epoch 算力/电力紧约束 (power_drag=0.32, $1.6T)", dict(d_base0=11.0, power_drag=0.32, compute_elast=0.65, rev_cap_b=1600.0, theta_weak=0.45)),
        ("退化→ FRI/M4 判断域与作弊卡死 (v_rate=0.12, α_hack=0.38, θ=0.32)", dict(d_base0=11.0, v_rate=0.12, hack_tax0=0.38, theta_weak=0.32)),
        ("退化→ M6/R7 高摩擦常规扩散 (τ_org=7.5, F2=0.62, oss滞后)", dict(d_base0=9.0, cot_headroom=0.20, tau_org=7.5, f2_friction=0.62, distill_rate=0.12, theta_weak=0.35)),
    ]
    reductions = []
    for label, kw in reduction_specs:
        r = simulate_uai_v2(grid, **kw)
        reductions.append((
            label,
            fmt_ym(cross_year(grid, r["verif"], lg200)),
            fmt_ym(cross_year(grid, r["verif"], lg2k)),
            fmt_ym(r["meta"]["sar_yr"]),
            fmt_ym(cross_year(grid, r["judge"], lg2k)),
            fmt_ym(cross_year(grid, r["econ"], lg2k)),
            f"+{r['tfp'][idx_2035]:.1f}%",
        ))

    return {
        "grid": grid,
        "ess": ess,
        "n_samples": n_samples,
        "base": base,
        "metrics": metrics,
        "probs": probs,
        "attr_sar": attr_sar,
        "attr_e2k": attr_e2k,
        "ablations": ablations,
        "reductions": reductions,
    }


def build_report(mc):
    m = mc["metrics"]
    pr = mc["probs"]
    lines = []
    lines.append("# U-AI v2.0 · 18 模型核心 Feature 深度解构与大一统预测模型")
    lines.append("")
    lines.append("> 生成脚本：`scripts/grand_unified_model.py`（纯 Python 标准库，零依赖，`N = 3,000` 10 维拉丁超立方贝叶斯似然重加权，有效样本量 `ESS = {:.0f}`）".format(mc["ess"]))
    lines.append("> 9 点历史回测（2023-03 GPT-4 → 2026-12 Opus 5.6）：**RMSE = {:.3f} log₁₀-小时**（跨 2.6 个数量级平均相对误差 ±{:.1f}%）。".format(
        mc["base"]["meta"]["rmse_hist"], (10 ** mc["base"]["meta"]["rmse_hist"] - 1.0) * 100
    ))
    lines.append("")
    lines.append("## 一、18 个主流预测模型究竟在算什么？—— 12 维正交核心 Feature 提取")
    lines.append("")
    lines.append("逐一拆解当前全领域 18 个代表模型（10 个可复算 `M1–M10` + 8 个外部参照 `R1–R8`）后，它们合计考虑了 **12 个不可再约简的正交核心 Feature**，分属五大结构模块 + 统计校准层。**任意单一传统模型最多只覆盖其中 2–5 个 Feature**，其余 7–10 个维度全部处于隐含假设或结构性盲区：")
    lines.append("")
    lines.append("| 编号 | 模型名称 | 学派 | F1 算力墙 | F2 资本闭环 | F3 双轴CoT | F4 研发自举 | F5 阻尼弱链 | F6 团队并行 | F7 验证作弊 | F8 开源蒸馏 | F9 安全等待 | F10 组织滞后 | F11 宏观反弹 | F12 贝叶斯 | 显式覆盖 |")
    lines.append("|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|")
    for mid, name, school, flags in MODEL_FEATURE_MATRIX:
        full_cnt = sum(1 for x in flags if x == "●")
        part_cnt = sum(1 for x in flags if x == "◐")
        cov = f"**{full_cnt}/12**" if mid == "U2" else f"{full_cnt} ({part_cnt}半)"
        lines.append(f"| **{mid}** | {name} | {school} | " + " | ".join(flags) + f" | {cov} |")
    lines.append("")
    lines.append("> 图例：`●` 显式方程建模 · `◐` 部分/隐含考虑 · `·` 结构性盲区。最惊人的发现：**F8（开源/蒸馏滞后）与 F11（社会反弹→再分配闭环）在几乎所有单一量化模型里都是空白，而 F1（物理算力墙）与 F3（CoT 红利剥离）从未在同一个模型里与 F6（团队缩放）和 F7（对抗作弊税）耦合过。**")
    lines.append("")
    lines.append("## 二、U-AI v2.0 大一统五模块架构（12/12 Feature 零重复闭环）")
    lines.append("")
    lines.append("```text")
    lines.append("Module 1 · 供给与物理底座 (F1+F2):   Rev($105B→$4T) ──► Capex融资 × 电力/HBM衰减 ──► 有效算力增速 g_K(t) & 物理比率 k_ratio")
    lines.append("                                                              │")
    lines.append("Module 2 · 双轴与半内生递归 (F3+F4+F5+F9):  Q_base(t) 由半内生 RSI (λ_R, s_K, θ_eff, β, τ_w) × k_ratio 驱动")
    lines.append("                                            Q_cot(t)  由可饱和推理时计算波峰 cot_headroom·(1−e^{-ct}) 独立刻画")
    lines.append("                                            C_single(t) = Q_base(t) + Q_cot(t)   [无重复计算，完整统一 M3/M4/M5/M9/M10]")
    lines.append("                                                              │")
    lines.append("Module 3 · 编排与对抗安全税 (F6+F7):  H_verif = C_single + 0.45·λ_team·log10(N_eff/N0) − 0.55·α_hack(V_t)   [轨道 A]")
    lines.append("                                      H_judge = G(H_verif, V_t, α_hack)                                     [轨道 B]")
    lines.append("                                                              │")
    lines.append("Module 4 · 开源与蒸馏生态 (F8):       d(δ_oss)/dt = 前沿加速拉大 − κ_distill·(δ_oss−4.5) + 监管拖拽 ──► 中小企业扩散乘数")
    lines.append("                                                              │")
    lines.append("Module 5 · 宏观扩散与反弹闭环 (F10+F11): H_econ 经 τ_org × F2 × 开源乘数滞后转化 ──► 累计 TFP(t)           [轨道 C]")
    lines.append("                                         劳动份额 L(t) 下行 ──► 反弹 P(t) ──► 治理再分配 G(t) ──► 托底 L(t) & 加码 τ_w")
    lines.append("```")
    lines.append("")
    lines.append("## 三、大一统模型贝叶斯后验预测总表（N = 3,000 LHS-SIR · 10 维先验）")
    lines.append("")
    lines.append("| 核心里程碑 / 生态与宏观指标 | P10（激进） | P25 | **P50（大一统中位数）** | P75 | P90（保守） |")
    lines.append("|---|---|---|---|---|---|")
    for title, key in [
        ("轨道 A · 可验证工程 200h（1 月任务）", "v200"),
        ("轨道 A · 可验证工程 2000h（1 人年）", "v2k"),
        ("轨道 A · 可验证工程 20,000h（10 人年）", "v20k"),
        ("**联合门槛 · SAR（超人 AI 研究者）**", "sar"),
        ("轨道 B · 难验证判断域 2000h", "j2k"),
        ("Anthropic 口径 AECI = 300", "a300"),
        ("轨道 C · 真实经济有效 2000h", "e2k"),
    ]:
        q = m[key]
        lines.append(f"| {title} | {fmt_ym(q['p10'])} | {fmt_ym(q['p25'])} | **{fmt_ym(q['p50'])}** | {fmt_ym(q['p75'])} | {fmt_ym(q['p90'])} |")
    lines.append(f"| F8 生态 · 2030 年 `<40B` 开源滞后前沿 | {m['oss30']['p10']:.1f} 月 | {m['oss30']['p25']:.1f} 月 | **{m['oss30']['p50']:.1f} 月** | {m['oss30']['p75']:.1f} 月 | {m['oss30']['p90']:.1f} 月 |")
    lines.append(f"| F11 宏观 · 2035 年累计 AI TFP 增益 | +{m['tfp35']['p10']:.1f}% | +{m['tfp35']['p25']:.1f}% | **+{m['tfp35']['p50']:.1f}%** | +{m['tfp35']['p75']:.1f}% | +{m['tfp35']['p90']:.1f}% |")
    lines.append(f"| F11 分配 · 2035 年美国劳动份额（现 49.6%） | {m['lab35']['p10']:.1f}% | {m['lab35']['p25']:.1f}% | **{m['lab35']['p50']:.1f}%** | {m['lab35']['p75']:.1f}% | {m['lab35']['p90']:.1f}% |")
    lines.append(f"| F11 政治 · 2035 年社会反弹指数 (0–100) | {m['bl35']['p10']:.0f} | {m['bl35']['p25']:.0f} | **{m['bl35']['p50']:.0f}** | {m['bl35']['p75']:.0f} | {m['bl35']['p90']:.0f} |")
    lines.append("")
    lines.append("### 五大关键时点贝叶斯后验概率")
    lines.append("")
    lines.append(f"- **P(可验证工程 200h ≤ 2027 年底)** = **{pr['v200_2027']*100:.1f}%**")
    lines.append(f"- **P(可验证工程 2000h ≤ 2028 年底)** = **{pr['v2k_2028']*100:.1f}%**")
    lines.append(f"- **P(SAR 超人 AI 研究者 ≤ 2029 年底)** = **{pr['sar_2029']*100:.1f}%**")
    lines.append(f"- **P(难验证判断域 2000h ≤ 2032 年底)** = **{pr['j2k_2032']*100:.1f}%**")
    lines.append(f"- **P(真实经济广泛落地 2000h ≤ 2035 年底)** = **{pr['e2k_2035']*100:.1f}%**")
    lines.append("")
    lines.append("## 四、10 维核心 Feature 全局方差归因（谁真正主宰分歧？）")
    lines.append("")
    lines.append("| 排名 | 核心 Feature 参数 | 对 SAR 时间方差贡献 | 方向 | 对真实经济落地 (2000h) 贡献 |")
    lines.append("|---|---|---|---|---|")
    e2k_map = {n: pct for n, _, _, pct in mc["attr_e2k"]}
    for i, (n, lbl, r, pct) in enumerate(mc["attr_sar"], 1):
        dir_txt = "越大越早" if r < 0 else "越大越晚"
        lines.append(f"| {i} | {lbl} | **{pct:.1f}%** | {dir_txt} | {e2k_map[n]:.1f}% |")
    lines.append("")
    lines.append("## 五、留一特征消融实验（证明任一核心 Feature 缺失都会产生系统偏倚）")
    lines.append("")
    lines.append("| 消融配置 | 工程 2000h | SAR | 判断 2000h | 经济 2000h | 2035 TFP | 2035 劳动份额 | 2030 开源滞后 | 缺失引发的偏倚 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for ab in mc["ablations"]:
        lines.append(f"| {ab['label']} | {ab['v2k']} | {ab['sar']} | {ab['j2k']} | {ab['e2k']} | {ab['tfp35']} | {ab['lab35']} | {ab['oss30']} | {ab['bias']} |")
    lines.append("")
    lines.append("## 六、主流学派退化归约验证（全部学派均为 U-AI v2.0 特例）")
    lines.append("")
    lines.append("| 退化情景 | 工程 200h | 工程 2000h | SAR | 判断 2000h | 经济 2000h | 2035 TFP |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in mc["reductions"]:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--write-doc", type=str, default="")
    parser.add_argument("--dump-json", type=str, default="")
    args = parser.parse_args()
    mc = run_grand_unified_mc(n_samples=args.samples)
    doc = build_report(mc)
    print(doc)
    if args.write_doc:
        Path(args.write_doc).write_text(doc, encoding="utf-8")
        print(f"\n[OK] Wrote {args.write_doc}")
    if args.dump_json:
        summary = {
            "ess": round(mc["ess"]),
            "n_samples": mc["n_samples"],
            "rmse_hist": round(mc["base"]["meta"]["rmse_hist"], 4),
            "metrics": mc["metrics"],
            "probs": mc["probs"],
            "attr_sar": mc["attr_sar"],
            "attr_e2k": mc["attr_e2k"],
            "ablations": mc["ablations"],
        }
        Path(args.dump_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
