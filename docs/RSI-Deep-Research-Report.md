# RSI 与 AI Researcher 到达时间：深度研究报告

**副标题**：证据、模型、预测与监测框架  
**版本**：v2.0（Deep Research）  
**日期**：2026-12-08  
**数据截止**：各来源不同，主线为 2026-11-20 / 2026-12-06  
**研究方法**：原始论文与模型优先 → 独立评估 → 公司披露 → 预测聚合 → 评论与追踪，五类来源交叉验证

---

## 摘要（Executive Summary）

本报告回答一个问题：**AI 什么时候能够达到“递归自我改进（RSI）”或“超级 AI 研究者（SAR）”的水平？** 我们把分散在模型、评测、经济学和预测市场中的证据放进同一个框架，并给出可操作的判断与监测指标。

### 十条核心发现

1. **“执行”已经高度自动化，“判断”仍是瓶颈。** Anthropic 内部 90%+ 的代码由 Claude 贡献，AL4+（AI 主导）任务占比从 2026 年 2 月的 <1% 升到 8 月的 26%；但 AL5（完全无人类）仍为 0%，研究判断（research taste）仍是主要缺口。
2. **公开指标没有明显加速，内部指标有。** ECI 前沿自 2024 年 9 月以来约 **+14 点/年**，最大 12 个月涨幅约 **23 点**；但 METR 对 Anthropic 的评估显示 AECI 增速为 **1.9×**（95% CI 1.5–2.8），约 **80% 归因于 AI**，即 **1.7× AI 归因加速**。
3. **“2027–2028”是趋势外推的自然结果，不是单一模型的臆测。** OpenAI 目标是 2028 年 3 月的自动化 AI 研究者；Wildeford 的 Takeoff Tracker 对 AL5、CoBench、METR 174 小时等指标的默认外推集中在 **2027 年中到 2028 年中**。
4. **AIFP 在 METR 报告后把 SAR 中位预测提前到 2027 年。** 多种方法给出 **2027 年 2 月–11 月** 的区间；1.7× 加速条件下，**90% 的模拟轨迹在 2027 年底前达到 SAR**。
5. **但严格 RSI 仍未发生。** Scale Labs 2026 年 12 月的 RSI Bench 显示，最强模型 GPT-6.2 Astra 只缩小了 **29.7%** 的“从基线到理论最优”的差距；预训练任务平均不超过 **6.2%**。RAND 的结论类似：没有公开系统能“设定自己的研究议程、持续数周开放研究、或设计自己的后继者”。
6. **经济学判据给出“尚未自持”的结论。** Elasticity Institute 的校准认为，自持加速需要“每 1 点 ECI 带来 ≥15% 的 AI 研发生产率提升”；当前估计约为 **9%**，低于阈值，但正在增强。
7. **预测聚合明显比最激进模型保守。** FRI 的 LLM ensemble 认为“快速年”（ECI 12 个月涨 30+ 点）在 2027 年底前发生的概率约 **35.8%**，2030 年底前约 **60.5%**；纯趋势模型只给 **12% / 38%**。
8. **“快速年”不等于“RSI”。** 快速年可能由人类发现的范式突破（如 2024 年的推理模型）引起；RSI 也可能因算力瓶颈而不产生快速年。二者是相关但不同的预测对象。
9. **定义差异是预测差异的最大来源之一。** “RSI 公告”“SAR”“TED-AI”“严格 RSI”“自持加速”是五个不同对象；把 2027 与 2052 放在一起比较，往往是在比较不同的东西。
10. **最稳健的综合判断：SAR 的合理中位窗口是 2027–2028；严格 RSI 更可能落在 2028–2030 或更晚；广泛加速（broad acceleration）仍高度不确定。**

### 一句话结论

> **2027–2028 年出现“超级 AI 研究者”是可信的；但“完全自主、自我维持、广泛加速的 RSI”更可能是 2028 年之后的事，而且取决于 research taste 能否从 benchmark 迁移到真实研发。**

---

## 1. 研究问题、范围与方法

### 1.1 研究问题

本报告聚焦四个层层递进的问题：

| 层级 | 问题 | 对应里程碑 |
|---|---|---|
| Q1 | AI 能在多大程度上自动化 AI 研发的**执行**工作？ | Automated Coder（AC） |
| Q2 | AI 能否达到顶级人类研究者的**判断**水平？ | Superhuman AI Researcher（SAR） |
| Q3 | 这种自动化是否会让 AI 能力进步**显著加速**？ | 快速年 / 自持加速 |
| Q4 | 加速是否**广泛**扩散到其他领域？ | TED-AI / 广义 RSI |

### 1.2 方法

本报告采用“**证据分层 + 交叉验证**”的方法：

1. **原始来源优先**：模型论文（AIFP、Davidson & Houlden、Kwa、Cunningham et al.）、评测报告（METR、TasteVal、Scale RSI Bench）、公司披露（OpenAI、Anthropic）。
2. **独立评估次之**：METR 对 Anthropic 的外部评估、FRI 的文献综述与预测聚合、RAND 的政策评估。
3. **预测聚合再次之**：Metaculus、Kalshi、Polymarket、FRI LLM ensemble、FutureSearch。
4. **评论与追踪最后**：个人预测、行业访谈、媒体追踪，用于捕捉共识与分歧，但不作为硬证据。
5. **交叉验证**：同一结论至少用两种独立来源校验；冲突时标注，不强行统一。

### 1.3 本报告的分析框架：三个时钟

我们提出一个简单的综合框架。RSI 需要三个“时钟”同时走到位：

```
时钟 A：能力（Capability）    ECI / METR time horizon / AECI
时钟 B：判断（Judgment）      TasteVal / CRUX 2 / CoBench / 研究品味
时钟 C：资源（Resources）     算力 / 数据 / 实验容量 / 组织 adoption
```

- **时钟 A 走得最快**：执行能力（编码、实验实现）已经接近或达到自动化。
- **时钟 B 走得最慢**：判断、品味、创造性、长周期项目管理仍是人类优势。
- **时钟 C 是约束**：即使 A、B 都到位，算力、数据、监管也会限制加速。

**RSI = A × B × C 同时跨过阈值。** 这解释了为什么“编码自动化”没有立即带来“智能爆炸”：A 的进步很快，但 B 和 C 没有同步。

---

## 2. 概念与测量框架

### 2.1 五个核心概念

| 概念 | 定义 | 关键点 |
|---|---|---|
| **Automated AI R&D** | AI 能以等于人类研究者的水平、在同等成本下自主完成 AI 研发改进 | 可以是“部分自动化” |
| **Recursive Self-Improvement (RSI)** | AI 能完全自主地设计并开发自己的后继系统 | 强调“闭环”和“无人类介入” |
| **Self-sustaining acceleration** | AI 系统足以在没有外生投入增长的情况下加速 AI 能力进步 | 经济学判据的核心 |
| **Superhuman AI Researcher (SAR)** | 研究品味达到顶级人类研究者水平、且能完全自动化编码的 AI | AIFP 的核心里程碑 |
| **Top-Expert-Dominating AI (TED-AI)** | 在几乎所有认知任务上达到或超过顶级人类专家 | 比 SAR 更强 |

### 2.2 “弱递归”与“强递归”

Dean Ball 的区分仍然是理解争论的最好工具：

- **弱递归（weak recursion）**：技术是自身生产的关键投入（铁器、软件）。几乎所有技术都有弱递归。
- **强递归（strong recursion）**：系统能自主规划并执行后继系统的开发。这是“新东西”。

FRI 进一步指出：**自动化 AI R&D 比 RSI 弱**，因为自动化可以是部分的；而 **RSI 比自持加速更强**，因为 RSI 不必然导致加速（可能被算力瓶颈抵消）。

### 2.3 测量栈

| 指标 | 机构 | 测量对象 | 当前值（2026-12） | 主要局限 |
|---|---|---|---|---|
| **ECI** | Epoch AI | 公开模型的通用能力 | 前沿 174 | 聚合指标；只含公开模型；benchmark 饱和 |
| **AECI** | Anthropic / METR | Anthropic 内部模型能力 | 增速 1.9× | 依赖公司数据；多数证据被 redact |
| **METR Time Horizon** | METR | 50% 可靠性下的任务时长 | 约 40 小时（TH1.1+TH2） | 50% 阈值宽松；任务分布偏“干净” |
| **TasteVal** | P-Zero | 实验研究品味（算力效率） | 2.3× 人类专家；3.0 个月翻倍 | 任务不公开；最终性能翻倍仍为 14.6 个月 |
| **AL0–AL5** | Anthropic | AI 在 R&D 任务中的自主等级 | AL4+ 26%；AL5 0% | 自评；定义边界模糊 |
| **CoBench v2** | Anthropic | 内部根因调试能力 | Model 2 62.8%；替代门槛 85% | 内部基准；未公开 |
| **CRUX 2** | 独立 | 开放世界研究项目 | 论文均被拒（2 / 1 分） | 样本小；评分主观 |
| **RSI Bench** | Scale Labs | 45 个 LLM 研发基线改进 | 最佳 29.7/100；预训练 ≤6.2 | 单一 harness；三次尝试；只测一个前提 |

**关键洞察**：这些指标并不一致。ECI 显示线性增长，AECI 显示 1.9×，TasteVal 显示 3 个月翻倍，但 TasteVal 的“最终性能”仍按 14.6 个月翻倍。**“算力效率”在加速，“最终能力”没有同步加速**——这是理解当前争论的关键。

---

## 3. 证据地图（Evidence Map）

### 3.1 按来源类型分级

| 等级 | 来源 | 代表文献 | 可信度 | 主要偏差 |
|---|---|---|---|---|
| **A. 同行评审/公开论文** | 模型与经济学 | Cunningham et al. (2026); Jaffe & Sherburn (2026); Kwa (2026) | 高 | 参数不确定；外推假设强 |
| **B. 独立评估** | METR、RAND、FRI | METR (2026-11-05); RAND (2026-10); FRI (2026-11-24) | 中高 | 依赖公司配合；redaction |
| **C. 公司披露** | OpenAI、Anthropic、DeepMind | 系统卡、S-1、研究加速博客 | 中 | 利益冲突；选择性披露 |
| **D. 预测聚合** | FRI、FutureSearch、市场 | LLM ensemble; Metaculus; Kalshi | 中低 | 低基率问题校准未知；市场薄 |
| **E. 评论/追踪** | 个人、媒体 | Import AI; AI 2027; 行业访谈 | 低（作为证据）/高（作为信号） | 选择偏差；叙事驱动 |

### 3.2 关键事件时间线（2024–2026）

| 时间 | 事件 | 意义 |
|---|---|---|
| 2024-09 | 推理模型（o1）出现 | ECI 增速从 6 点/年升至 14 点/年 |
| 2025-04 | AI 2027 发布 | 给出 SC 2027-03、SAR 2027-08 的具体情景 |
| 2025-08 | Davidson & Houlden SIE 模型 | 量化“自动化后能压缩多少年进步” |
| 2025-12 | AIFM Dec 2025 更新 | 把两阶段模型参数化、可交互 |
| 2026-02 | Kwa 简化模型 | 保守假设下 99% 自动化约 2032 |
| 2026-09 | Elasticity Institute RSI 经济学 | 给出 dk > 1 判据与校准 |
| 2026-10 | TasteVal 发布 | research taste 首次可测；3 个月翻倍 |
| 2026-11-05 | METR Anthropic 评估 | 1.9× AECI、80% AI 归因、1.7× |
| 2026-11-10 | AIFP Q3.5 更新 | SAR 中位提前到 2027 |
| 2026-11-20 | FRI v2 报告 | LLM ensemble：快速年 36% @2027 |
| 2026-12-02 | Scale RSI Bench | 直接测“能否改进研发基线”；结果偏弱 |
| 2026-12-06 | Altman 呼吁 RSI 限制 | 治理讨论升温 |

### 3.3 三角验证：三种“加速”信号

| 信号 | 观察 | 含义 |
|---|---|---|
| **公开能力** | ECI +14/年，最大 12 个月 +23 | 没有明显加速 |
| **内部能力** | AECI 1.9×，AI 归因 1.7× | 有加速，但集中在 Anthropic、且是“well-specified tasks” |
| **发现记录** | 2026 年数学、网络安全漏洞发现加速 | 可能有加速，但难以量化 |

**结论**：三种信号不一致，说明“加速”是**局部、任务特定、可能被内部化**的，而不是全局、公开、均匀的。

---

## 4. 数据层：能力增长到底有多快？

### 4.1 Epoch AI：ECI

- 截至 2026-11-20，ECI 前沿为 **174**（GPT-6.2 Astra）。
- 自 2024-09 推理模型以来，前沿约 **+14 点/年**；此前约 +6 点/年。
- 最大 12 个月涨幅约 **23 点**（当前前沿模型创造）。
- FRI 把“快速年”定义为 **12 个月涨 ≥30 点**，约为历史速度的两倍。
- 趋势模型（local linear trend）给出：2027 年底 80% 区间 **179–204**；2030 年底 **191–303**；快速年概率 **12% @2027、38% @2030**。
- ECI 在固定 benchmark 集下实际有上限：若所有 11 个 benchmark 都 90%，ECI 约 **186**，仅比当前高 12 点（约 0.8 年历史速度）。Epoch 假设会不断加入未饱和 benchmark。

**解读**：ECI 是“公开、可复现”的锚，但它可能**低估**内部进展，也可能**高估**“干净任务”的迁移性。

### 4.2 METR：Time Horizon 与 AECI

**Time horizon：**
- GPT-6 Astra 在 TH1.1+TH2 上的 50% horizon 约 **40 小时**，翻倍时间约 **3.6 个月**。
- 按此速度，174 小时（一个月工作）约在 **2027 年 6 月**达到。
- 但 OpenAI 数据给出的 50% horizon 只有约 **2.2 小时**，翻倍约 3.8 个月；差异说明**任务分布**对结果影响极大。
- METR 自己的 MCI（基于 METR 任务）在公开前沿模型上**没有明显加速**（至 2026-09）。

**AECI / 加速：**
- Anthropic 内部 AECI 增速 **1.9×**（95% CI 1.5–2.8）。
- 约 **80%** 的加速归因于 AI → **1.7× AI 归因加速**。
- 但：部分可能是 Anthropic 追赶前沿；全开发者前沿只有 **1.4×**；测量集中在 well-specified tasks；多数证据被 redact。

**解读**：METR 是当前最强的“内部加速”证据，但它的外推性（从 Anthropic 到全行业、从干净任务到 messy 任务）是最重要的不确定性。

### 4.3 P-Zero：TasteVal

- 定义：固定研究问题，模型设计实验、解释结果，固定编码代理执行；用“达到专家分数所需实验算力”衡量品味。
- Opus 5.5：**2.3×** compute multiplier（95% CI 1.15–4.37），成本约为专家基线的 **1/30**。
- 自 2025-12 起，compute multiplier 约 **3.0 个月翻倍**（95% CI 1.7–5.0）；此前 2023–2025-12 约 **14 个月翻倍**。
- **关键细节**：按“最终归一化性能”衡量，前沿模型仍约 **14.6 个月翻倍**，没有趋势断点。也就是说，**“更省算力”在加速，“最终做得更好”没有同步加速**。

**解读**：TasteVal 支持“research taste 在快速提升”，但不支持“最终研究能力在爆炸”。这是理解 AIFP 与怀疑派分歧的核心。

### 4.4 公开 benchmark 与开放世界评估

| 评估 | 测什么 | 结果 | 含义 |
|---|---|---|---|
| **PostTrainBench v1.2** | 后训练小模型 | Fable 5.2 44.6，人类基线 48.4 | 接近但未超过 |
| **WeirdML v3** | 不寻常 ML 任务 | Fable 5.2 43.1 | 中等 |
| **TasteVal** | 实验品味 | 2.3× 算力效率 | 强，但任务窄 |
| **InnovationEval** | 重新发明 ML 创新 | 仅恢复 2–15% 的增益 | 弱 |
| **CRUX 2** | 开放世界研究项目 | 论文均被拒（2/1 分） | 弱 |
| **RSI Bench** | 改进 45 个研发基线 | 最佳 29.7/100；预训练 ≤6.2 | 弱到中等 |

**综合**：模型在“定义良好、可验证”的任务上很强；在“开放、长周期、需要判断”的任务上仍弱。RSI Bench 的失败模式（早停、测试错误想法、走捷径）正好对应“判断时钟”的滞后。

---

## 5. 模型层：五个模型，五种世界观

### 5.1 AI Futures Model（AIFP）

**结构：**
- Stage 1：自动化编码（AC）。从 METR time horizon 外推，估计何时能完全替代项目编码。
- Stage 2：自动化 research taste（SAR）。在 AC 之后，模型继续提升“选择方向、设计实验、解释结果”的能力，直到达到顶级人类研究者水平（约 +3.09 SD）。

**关键参数：**
- 当前 research taste（中位研究者 = 0 SD；SAR ≈ +3.09 SD）
- taste 斜率（SD / 2025 年速度的 AI 进展）
- 自动化对进度的反馈强度
- 编码劳动的可替代性、实验算力瓶颈等（共 33 个参数）

**Q3.5（2026-11-10）结果：**

| 方法 | SAR 预测 | 备注 |
|---|---|---|
| Research taste 线性外推（基准） | 2027-11 | Model 4 在 -3.5 SD，斜率 5.8 SD/年，缺口 6.59 SD → 1.1 年 |
| 同上，Monte Carlo | 中位 2027-07 | 65% 在 2027 年底前；84% 在 2028 年底前 |
| Labor uplift 指数外推 | 2028-08 | 假设 (uplift-1) 每 3.4 个月翻倍 |
| 外推 Anthropic 自动化等级 | 2027-11 | 假设 AL5 在 AL4 后约 7 个月、95% 任务为 AL5 |
| 外推 software R&D uplift / ECI | 2027-07 或 2027-12 | dk 接近 1 |
| Tom Davidson toy model | 2027 年内 | 软件奇点条件下约 1 年 |
| 过滤后的 AIFM（1.7×） | 中位 2027-02 | 90% 在 2027 年底前 |
| 过滤后的 AIFM（1.7× + 1.2× May） | 中位 2027-03 | 92% 在 2027 年底前 |

**敏感性：**
- 1.7× 加速 → **90%** 的轨迹在 2027 年底前达到 SAR；2× → 96%；≥3× → 接近 100%。
- 若把当前 taste 视为 -1.5 SD（而非模型隐含的 -0.3 到 +0.2），SAR 推迟 **1–4 个月**。
- 离散训练 run 的延迟再推迟 **1–3 个月**。
- 因此，AIFP 的“真实”中位可能更接近 **2027 年中–2028 年初**，而不是 2027-02。

### 5.2 Davidson & Houlden：软件智能爆炸（SIE）模型

**定义 ASARA**：能替代 AI 公司所有人类研究者，相当于 30 个同等能力、30× 思考速度的 AI 系统。

**模型**：固定算力，只模拟软件进步；软件进步由“认知劳动”和“实验算力”驱动；认知劳动与软件水平成正比。

**三个关键参数：**
- 初始 ASARA 加速（2×–32×）
- 加速概率（60% yes / 40% no）
- 效率提升空间（6–16 OOMs）

**结果：**
- **~60%** 概率把 **≥3 年**的 AI 进步压缩到 **≤1 年**。
- **~20%** 概率把 **≥10 年**压缩到 **≤1 年**。
- 除非有重大范式转变，否则**不会**达到 30× 加速。

**2026 年修订（Tillman）**：重新审视 Chinchilla scaling 等论据，认为“≥3 年进 1 年”仍 somewhat likely，但“≥10 年进 1 年”更不确定；整体仍是“显著加速，但不是无限爆炸”。

**解读**：SIE 模型支持“2027–2028 出现 SAR 后，可能有 3–10 年的压缩”，但不支持“瞬间超级智能”。

### 5.3 Thomas Kwa：简化时间线模型

**动机**：AIFM 有 33 个参数，过于复杂且对 time horizon 极度敏感；用一个 8 参数模型做稳健性检验。

**假设：**
- 研发是劳动与算力的 Cobb-Douglas 组合。
- 软件效率遵循 Jones 模型。
- 自动化比例是 log effective compute 的 logistic。
- 无完全自动化、无任务间替代（Amdahl 定律）。

**结果：**
- **99% 的 AI 研发自动化约在 2032 年末**（中位 mid-2032）。
- 到 2035 年，软件效率提升 **1e3–1e8**，研究产出 **300×–3000×**。
- 敏感性：**beta（ diminishing returns）** 和 **1/v（自动化速度）** 影响最大；其他参数影响较小。
- 结论：**任何合理模型都会预测 2036 年前出现超级 AI 研究者，除非进步撞墙或被 deliberate slowdown。**

**解读**：Kwa 提供“保守下界”。它与 AIFP 的差异主要来自：是否建模 research taste、是否允许完全自动化、time horizon 的使用方式。

### 5.4 模型对比

| 模型 | 参数数 | 核心机制 | 中位/代表输出 | 主要优势 | 主要弱点 |
|---|---|---|---|---|---|
| **AIFM** | ~33 | 两阶段：编码 + 研究品味 | SAR 2027–2028 | 结构最完整；可交互 | 复杂；对 time horizon 敏感 |
| **Davidson SIE** | 3 | 固定算力下的软件反馈 | 60% 压缩 ≥3 年进 1 年 | 直观；量化“爆炸大小” | 假设强；不算组织/监管 |
| **Kwa** | 8 | 劳动-算力 + logistic 自动化 | 99% 自动化 ~2032 | 稳健；保守 | 不建模 taste；不算起飞 |
| **Elasticity** | 弹性网络 | 反馈回路 + dk > 1 | 尚未自持，但增强 | 可证伪；给出数据清单 | 校准粗糙；参数难测 |
| **FRI ensemble** | — | LLM 预测聚合 | 快速年 36% @2027 | 可扩展；可重复 | 低基率校准未知 |

---

## 6. 经济学层：RSI 是否自持？

### 6.1 核心判据

Cunningham et al. (2026) 把 RSI 形式化为一个**反馈网络**：

- 研究努力 \(E = U \times X\)，其中 \(U\) 是 AI 软件研发 uplift，\(X\) 是外生投入（算力、人类、数据）。
- 累计研究每翻倍，ECI 提升 \(k\) 点。
- ECI 每提升 1 点，\(U\) 翻倍 \(d\) 次。
- **自持加速条件：\(dk > 1\)。**

### 6.2 校准结果

- 自持阈值：**每 1 点 ECI 带来 ≥15% 的 AI 研发生产率提升**。
- 当前估计：自 coding agents 推出以来约 **9%**。
- 结论：**尚未自持，但回报在上升**。
- 政策/物理约束：算力、能源、资本、监管都可能阻止自持加速。

### 6.3 窄能力 vs 宽能力

论文特别强调：

- **窄加速**：只在 AI R&D 或可验证任务上加速。
- **宽加速**：扩散到大多数科学和經濟活动。
- 两者可以脱钩：AI 可能在 AI R&D benchmark 上很强，但在广泛经济任务上不强。

**解读**：这为“2027–2028 出现 SAR，但 2030 年前没有广泛经济加速”提供了理论空间。

### 6.4 数据 wish list

Elasticity Institute 建议 AI 公司公开：
- 算法效率增长率
- 研发支出中人类、数据、实验算力、推理的占比
- AI 对技术进步的贡献份额
- 推理算力的回报曲线

这些数据的缺失，是当前预测不确定性的主要来源之一。

---

## 7. 预测聚合层

### 7.1 FRI LLM ensemble（截至 2026-11-20）

| 问题 | 预测 |
|---|---|
| 快速年 by 2027 | **35.8%** |
| 快速年 by 2030 | **60.5%** |
| 若快速年发生，AI 自动化导致 | **76%** |
| 内部领先（2027 年底） | 中位 **6.6 ECI 点** |
| 内部领先（2030 年底） | 中位 **10.4 ECI 点** |
| 快速年 → expert AGI by 2050 | **84%**（无快速年 57.3%） |
| 快速年 → AI 灾难 by 2050 | **7.8%**（无快速年 2.6%） |

**模型分歧**：2030 年快速年概率从 Gemini 4 Carbon 的 **48%** 到 GPT-6.2 Astra 的 **~68%**，说明即使同一框架下，模型仍有显著分歧。

### 7.2 预测市场

| 市场/问题 | 概率 | 备注 |
|---|---|---|
| Metaculus：弱通用 AI 宣布 | 中位 **2027-08** | 1,800 人 |
| Metaculus：通用 AI 宣布 | 中位 **2030-06** | 1,900 人 |
| Metaculus：AI 作者论文 at NeurIPS/ICML/ICLR before 2028 | **88%** | 137 人 |
| Kalshi：OpenAI 宣布 AGI by 2026/2028/2030 | **3.7% / 41.2% / 60.2%** | $1.2M |
| Polymarket：RSI 宣布 by 2026 | **11%** | $6.7K，薄 |
| Kalshi：RSI 宣布 by 2026/2027/2028 | **18% / 69% / 62%** | $5K，非单调 |

**注意**：Kalshi 的 2027 > 2028 违反单调性，说明市场流动性低、噪声大；不应单独作为证据。

### 7.3 专家与超级预测者

FRI/METR 试点（2024-11 至 2025-02）：

| 预测 | 专家中位 | 超级预测者中位 |
|---|---|---|
| 3× 加速（2029 年前两年窗口） | **20%** | **8%** |
| 顶级研究者替代（2027-01） | **5.5%** | **20%** |
| 月长项目（AI 击败 5 人团队） | **31.5%** | **45%** |

**AI Impacts 2024 调查**：1,580 名顶级 AI venue 作者，10% 回复率；**AI 完全自动化 AI 研究者工作的中位日期为 2052 年**；49% 认为智能爆炸论证不太可能。

**解读**：专家群体远比 AIFP 保守；这既可能是“领域外推偏差”，也可能是“内部信息偏差”。FRI 明确指出：愿意公开发布定量预测的人，可能偏乐观（选择偏差）。

### 7.4 个人预测（代表性）

| 人物 | 预测 | 日期/概率 |
|---|---|---|
| **AI 2027** | Superhuman coder / SAR | 2027-03 / 2027-08 |
| **Leopold Aschenbrenner** | AGI / AI researcher | 2027 |
| **Jack Clark** | Full RSI | 2027（此前 2028）；60% by 2028 end |
| **Daniel Kokotajlo** | SAR median | 2027-05 |
| **Eli Lifland** | SAR / TED-AI median | 2027-08 / 2028-09 |
| **Dario Amodei** | 自主构建下一代 | 2027–2028 |
| **Dwarkesh Patel** | 自动化研究者达到顶级 | 2028 |
| **Ryan Greenblatt** | Full automation | 2030–2031（2026-08）；2026-11 大幅提前 |
| **Andrej Karpathy** | Agent 像员工 | ~2035 |
| **Ilya Sutskever** | 人类级学习 → 超人类 | 2030–2045 |
| **Toby Ord** | Transformative AI | 中位 2038 |
| **Narayanan / Kapoor** | 渐进自动化 | 无明确日期；反对“单一 RSI 时刻” |

---

## 8. 交叉验证与综合

### 8.1 把预测映射到同一里程碑

| 来源 | 里程碑 | 日期/概率 | 条件假设 |
|---|---|---|---|
| AIFP Q3.5 | SAR | 2027（中位 2027-02 到 2027-11） | 1.7× 加速持续；无 deliberate slowdown |
| AI 2027 | SAR | 2027-08 | 情景假设；强反馈 |
| Kwa | 99% AI R&D 自动化 | ~2032 | 保守；无完全自动化 |
| AI Impacts | 完全自动化 | 2052 | 专家调查；定义宽 |
| FRI ensemble | 快速年 | 36% @2027 | LLM 预测；低基率 |
| Metaculus | 弱通用 AI | 2027-08 | 社区中位 |
| OpenAI | 自动化 AI researcher | 2028-03 | 公司目标 |

**观察**：把“SAR”“快速年”“完全自动化”“AGI”混在一起比较，会制造虚假的矛盾。**同一里程碑下，2027–2028 的收敛是真实的；不同里程碑下，2027 与 2052 的差异是定义造成的。**

### 8.2 一致点

1. **执行自动化已经发生**：代码、实验实现、调试。
2. **判断仍是瓶颈**：research taste、创造性、长周期项目管理。
3. **2027–2028 是趋势外推的自然窗口**：AL5、CoBench、time horizon、OpenAI 目标都指向这里。
4. **严格 RSI 尚未发生**：没有公开系统能自主设定议程、持续数周、设计后继者。
5. **公开指标没有明显加速**：ECI 线性；METR MCI 无加速。

### 8.3 分歧点

| 分歧 | 乐观方 | 怀疑方 | 关键证据 |
|---|---|---|---|
| **Research taste 能否外推** | TasteVal 3 个月翻倍；AIFP 参数 | TasteVal 最终性能仍 14.6 个月；任务窄 | 迁移性未知 |
| **Benchmark → 真实研发** | PostTrainBench 接近人类；CoBench 提升 | CRUX 2 全拒；RSI Bench 29.7 | 开放世界 vs 干净任务 |
| **算力/数据瓶颈** | 算法进步可抵消 | 算力/能源/数据限制 | dk 是否 >1 |
| **窄 vs 宽** | 加速会扩散 | 可能只限于 AI R&D | 经济证据不足 |
| **内部 vs 公开** | 内部领先 1–4 个月，实际更快 | 公开指标才是真实 | redaction / 选择性披露 |
| **定义** | RSI 公告即可 | 严格闭环才算 | 定义差异 |

### 8.4 为什么预测从 2027 到 2052 差这么多？

1. **定义不同**：SAR vs 完全自动化 vs 严格 RSI vs AGI。
2. **样本选择**：愿意公开定量预测的人偏乐观；怀疑者不发布。
3. **模型假设**：是否建模 research taste、是否允许完全自动化、time horizon 的使用。
4. **证据访问**：内部数据 vs 公开数据；redaction。
5. **时间尺度**：外推 1–2 年 vs 外推 10–20 年，误差累积方式不同。

### 8.5 敏感性分析：什么会让中位移动一年？

| 变量 | 变化 | 对 SAR 中位的影响 |
|---|---|---|
| Research taste 当前水平 | -1.5 SD vs -0.3 SD | 推迟 1–4 个月 |
| Taste 斜率 | 2.3 vs 3.0 SD/y2025 | 推迟/提前约 4–6 个月 |
| 1.7× vs 1.2× 加速 | 条件变化 | 中位从 2027-02 到 2027-03；概率从 90% 到 92% |
| 离散训练延迟 | 加入 1–3 个月 | 推迟 1–3 个月 |
| 算力瓶颈 | dk < 1 | 可能推迟数年 |
| Benchmark 迁移失败 | taste 不外推 | 回到 Kwa 的 2032 路径 |

---

## 9. 情景与概率

> 以下概率是本报告作者基于上述证据的**主观综合**，不是单一模型输出。

### 情景 A：2027 快速起飞（概率约 25–35%）

**触发条件：**
- TasteVal / time horizon 继续按当前速度改善；
- Anthropic AL5 在 2027 年内从 0 升至 50%+；
- ECI 出现 30+ 点的快速年；
- 内部领先持续扩大但最终泄露到公开模型。

**结果：**
- SAR 2027 年出现；
- TED-AI 2028 年前后；
- 严格 RSI 2028–2029；
- 治理窗口极窄。

### 情景 B：2028–2030 渐进加速（概率约 40–50%）

**触发条件：**
- 部分任务自动化，但 research taste 迁移不及预期；
- 算力/数据/实验瓶颈拖慢反馈；
- 公开指标继续线性，内部指标温和加速。

**结果：**
- SAR 2028–2029；
- 严格 RSI 2029–2031；
- 广泛加速更晚；
- 这是最接近“趋势延续 + 温和加速”的情景。

### 情景 C：2030 之后 / 无明显 RSI（概率约 20–30%）

**触发条件：**
- TasteVal 提升不能转化为真实研发；
- dk 长期 <1；
- 自动化停留在“强助手”水平；
- 监管/算力/数据限制。

**结果：**
- 严格 RSI 可能永远不会以“单一时刻”出现；
- 更可能是“渐进自动化 + 长期增长”。

### 9.1 条件概率表（主观）

| 事件 | 2027 年底前 | 2028 年底前 | 2030 年底前 |
|---|---|---|---|
| SAR（AIFP 定义） | 35–50% | 55–70% | 75–85% |
| 快速年（ECI +30） | 30–40% | 45–60% | 60–70% |
| 严格 RSI（无人类闭环） | 5–10% | 10–20% | 20–35% |
| TED-AI | 10–20% | 25–40% | 45–60% |

> 这些数字与 FRI ensemble 的 35.8% / 60.5% 快速年概率大体一致；严格 RSI 的概率明显更低，因为我们采用更严格的定义。

---

## 10. 监测与预警 Dashboard

### 10.1 核心指标

| 指标 | 来源 | 当前（2026-12） | 阈值/信号 | 更新频率 |
|---|---|---|---|---|
| **ECI 12 个月涨幅** | Epoch AI | ~21–23 点 | ≥30 = 快速年 | 月度 |
| **METR time horizon 翻倍时间** | METR | ~3.6 个月 | ≤4 个月并持续 | 季度 |
| **TasteVal compute multiplier 翻倍** | P-Zero | ~3.0 个月 | ≤3 个月并持续 | 季度 |
| **TasteVal 最终性能翻倍** | P-Zero | ~14.6 个月 | 出现趋势断点 | 季度 |
| **Anthropic AL5 占比** | Anthropic | 0% | 从 0 开始持续上升 | 季度 |
| **Anthropic AL4+ 占比** | Anthropic | 26%（2026-08） | >50% | 季度 |
| **CoBench v2** | Anthropic | 62.8%（Model 2） | ≥85% = 替代门槛 | 模型发布 |
| **CRUX 2 论文评分** | 独立 | 2 / 1（拒） | ≥4（borderline accept） | 半年 |
| **RSI Bench** | Scale Labs | 29.7/100 | >50 且预训练 >20 | 季度 |
| **AI 归因加速** | METR / 公司 | ~1.7× | ≥2× 并上升 | 半年 |
| **内部-公开 ECI 差** | 公司披露 | 1.4–4.6 点 | 持续扩大 | 不透明 |
| **快速年市场概率** | Kalshi / Polymarket | ~69% @2027（噪声大） | >70% 且流动性上升 | 周度 |

### 10.2 领先 vs 滞后指标

- **领先**：TasteVal、CoBench、AL5、内部 ECI 差、研究品味 benchmark。
- **同步**：METR time horizon、AECI、快速年。
- **滞后**：公开 ECI、经济影响、就业、监管反应。

**建议**：不要等“RSI 被宣布”。领先指标（TasteVal、AL5、CoBench）比滞后指标（公开 ECI）早 6–18 个月。

### 10.3 各情景的“证伪信号”

| 情景 | 证伪信号 |
|---|---|
| **A（2027 快速起飞）** | TasteVal 翻倍时间回到 >6 个月；AL5 仍为 0；CoBench 停滞；ECI 12 个月涨幅 <15 |
| **B（2028–2030 渐进）** | 快速年提前到 2027；SAR 中位 <2027-06；严格 RSI 公告 |
| **C（2030+ / 无 RSI）** | TasteVal 最终性能出现断点；AL5 快速上升；CRUX 2 评分 ≥4 |

---

## 11. 证据质量与偏差

| 偏差 | 表现 | 缓解 |
|---|---|---|
| **自报偏差** | labor uplift、自动化比例来自公司 | 用独立评估（METR）交叉验证 |
| **Redaction** | METR 称 Anthropic 隐去多数关键证据 | 降低对单一公司数据的权重 |
| **Benchmark 过拟合** | 模型可能专门优化 ECI/TasteVal | 看未公开 benchmark、开放世界评估 |
| **选择偏差** | 乐观者更愿意发布定量预测 | 明确标注样本偏差；纳入怀疑派 |
| **市场薄** | Kalshi/Polymarket 流动性低、非单调 | 不单独使用市场数据 |
| **LLM 预测校准** | 低基率、复杂问题校准未知 | 与趋势模型、专家调查三角验证 |
| **叙事偏差** | AI 2027 式情景影响公众预期 | 区分“情景”与“预测” |
| **时间尺度偏差** | 1–2 年外推 vs 10–20 年外推 | 分开报告；不混合 |

**总体评估**：
- **最强证据**：执行自动化（代码、实验实现）已经发生；METR 的内部加速估计。
- **中等证据**：TasteVal 的算力效率提升；趋势外推的 2027–2028 窗口。
- **最弱证据**：严格 RSI 的时间；广泛经济加速；长期（2030+）预测。

---

## 12. 政策与治理含义

2026 年 11–12 月，治理讨论明显升温：

- **Dario Amodei（2026-11-30）** 提出对 full RSI 的“立法速度限制”，包括 60–90 天的前沿模型等待期。
- **Anthropic** 提出五点方案：风险评估、第三方测试、嵌入式评估员、RSI 速度限制、政府暂停权；并自愿承诺 14 天训练间隔。
- **Sam Altman（2026-12-06）** 呼吁行业共同限制 RSI，理由是安全与权力集中。
- **Meta** 则对过度监管表示谨慎。
- **RAND（2026-10）** 建议政策应“在多种发展轨迹下都有效”，并强调内部研究代理的网络安全风险。

**为什么 2027–2028 重要？**
- 如果 SAR 在 2027–2028 出现，治理设计必须在**能力出现之前**到位；
- 内部模型领先公开模型 1–4 个月（可能更多），监管若只看公开模型会滞后；
- “速度限制”需要可验证的测量（训练间隔、算力分配、AI 贡献份额），否则只是象征性。

---

## 13. 结论

1. **SAR 的合理中位窗口是 2027–2028**，但这是条件于“当前加速持续”的判断。
2. **严格 RSI 更可能晚于 SAR**，因为“完全自主闭环”比“达到顶级研究者水平”要求更高。
3. **最大的不确定性不在模型，而在测量**：research taste 的可迁移性、内部数据可信度、算力瓶颈。
4. **执行与判断的分离**是理解当前局面的关键：AI 已经“会做”，但还不太“会选”。
5. **经济学判据（dk > 1）** 是目前最好的“是否自持”试金石；当前约 9%，低于 15% 阈值，但在上升。
6. **公开指标与内部指标不一致**，说明加速可能是局部、任务特定、被内部化的。
7. **预测聚合比最激进模型保守**：FRI ensemble 给快速年 36% @2027，趋势模型只给 12%。
8. **2027 与 2052 的差异，很大程度是定义差异**，不是纯粹的事实分歧。
9. **治理窗口正在收窄**：2026 年底的 RSI 限制讨论，是对 2027–2028 窗口的直接反应。
10. **最稳健的立场**：对“2027–2028 出现 SAR”保持开放，对“严格 RSI / 广泛加速”保持谨慎，并持续监测领先指标。

---

## 14. 参考文献

### 原始模型与论文

1. Eli Lifland, Brendan Halstead, Daniel Kokotajlo, Romeo Dean, et al. *Q3.5 Timelines Update: Looks Like the Intelligence Explosion Will Happen in 2027 After All*. AI Futures Project, 2026-11-10. https://blog.aifutures.org/p/q35-timelines-update-looks-like-the
2. Daniel Kokotajlo, Scott Alexander, Thomas Larsen, Eli Lifland, Romeo Dean. *AI 2027*. 2025-04-03. https://ai-2027.com/
3. Tom Davidson, Tom Houlden. *How quick and big would a software intelligence explosion be?* Forethought, 2025-08. https://www.forethought.org/research/how-quick-and-big-would-a-software-intelligence-explosion-be
4. James Tillman. *Humans Are Not Chinchillas: Revisiting “How Quick and Big Would A Software Intelligence Explosion Be?”* Forethought, 2026-10-05. https://newsletter.forethought.org/p/humans-are-not-chinchillas-revisiting
5. Thomas Kwa. *A simpler AI timelines model predicts 99% AI R&D automation in ~2032*. METR/LessWrong, 2026-02-12. https://metr.org/notes/2026-02-10-simpler-ai-timelines-model/
6. Tom Cunningham, Lukas Althoff, Basil Halperin, Brian Jabarian, Andrew Koh, Arjun Ramani, Phil Trammell, Parker Whitfill, Cheryl Wu. *The Economics of Recursive Self-Improvement*. arXiv:2609.15802, 2026-09-14. https://arxiv.org/abs/2609.15802
7. Oliver Jaffe, Dane Sherburn. *TasteVal: Measuring the Experimental Research Taste of AI Systems Against Human Experts*. arXiv:2610.06824, 2026-10-05. https://arxiv.org/abs/2610.06824
8. Gopal P. Sarma, Rachel Steratore, Michael Jacob, Sunny D. Bhatt. *Recursive Self-Improvement and Automated AI Research and Development*. RAND, 2026-10-12. https://www.rand.org/pubs/perspectives/PEA5068-1.html

### 独立评估与综述

9. Simas Kučinskas, Nick Merrill, Josh Rosenberg. *How Close Is Recursive Self-Improvement? A Review of the Evidence*. Forecasting Research Institute, v2, 2026-11-24. https://forecastingresearch.org/research/recursive-self-improvement
10. METR. *Anthropic AI R&D Acceleration Assessment*. 2026-11-05. https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/
11. METR. *Q4 2026 Capability Update*. 2026-11-20. https://metr.org/blog/2026-11-20-q4-2026-capability-update/
12. Epoch AI. *The ECI frontier has advanced by 14 points per year since the introduction of reasoning models*. 2026-09-01. https://epoch.ai/data-insights/eci-frontier-trend
13. Epoch AI. *ECI*. https://epoch.ai/eci
14. Scale Labs. *Introducing RSI Bench: Measuring Whether AI Agents Can Improve Themselves*. 2026-12-02. https://labs.scale.com/blog/rsi-bench
15. Alan Chan et al. *What if automating AI R&D triggers an intelligence explosion?* GovAI, 2026. https://www.governance.ai/research-paper/what-if-automating-ai-r-d-triggers-an-intelligence-explosion

### 公司披露

16. Anthropic. *Measuring the pace of AI development*. 2026. https://www.anthropic.com/institute/measuring-pace-of-ai-development
17. Anthropic. *Recursive self-improvement*. 2026. https://www.anthropic.com/institute/recursive-self-improvement
18. OpenAI. *Research acceleration: the view inside OpenAI*. 2026-09. https://openai.com/index/research-acceleration-view-inside-openai/
19. OpenAI. *Research acceleration: the jagged frontier*. 2026-11. https://openai.com/index/research-acceleration-jagged-frontier/
20. OpenAI. *GPT-6.2 Astra system card*. 2026. https://deploymentsafety.openai.com/gpt-6-2-astra-sol/gpt-6-2-astra-sol.pdf
21. Anthropic. *Mythos 5.2 system card*. 2026. https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf
22. Anthropic. *S-1/A No. 2*. 2026. https://www.sec.gov/Archives/edgar/data/2130357/000162828026072484/anthropicpbc-sx1ax2.htm

### 预测与追踪

23. FutureSearch. *Recursive Self-Improvement Forecast*. 2026-11-14. https://futuresearch.ai/recursive-self-improvement-forecast/
24. Peter Wildeford. *Takeoff Tracker*. 2026. https://takeoff-tracker.streamlit.app/
25. Metaculus. *Weakly general AI / general AI announced*. https://www.metaculus.com/questions/3479/ ; https://www.metaculus.com/questions/5121/
26. Kalshi. *OpenAI or Anthropic announces RSI*. 2026. https://kalshi.com/markets/kxrsiannounce/ai-recursive-selfimprovement-announcements/kxrsiannounce-29
27. Polymarket. *OpenAI or Anthropic announces RSI by Dec 31, 2026*. 2026. https://polymarket.com/event/openai-or-anthropic-announces-recursive-self-improvement-by
28. AI Impacts. *ESPAI 2024*. 2024. https://aiimpacts.org/wp-content/uploads/2026/09/ESPAI2024.pdf

### 治理与评论

29. Dario Amodei. *We Must Pace the Frontier*. 2026-09. https://darioamodei.com/post/we-must-pace-the-frontier
30. Jack Clark. *Import AI 476 / 477*. 2026-10. https://jack-clark.net/2026/10/12/import-ai-476-creativity-and-rsi-worse-than-china-open-weight-models-ai-goes-to-space/
31. Sam Altman on RSI limits. 2026-12-06. https://cryptobriefing.com/sam-altman-limits-recursive-self-improvement/
32. Arvind Narayanan, Sayash Kapoor. *AI as Normal Technology*. 2025. https://knightcolumbia.org/content/ai-as-normal-technology

---

## 附录 A：术语表

| 术语 | 含义 |
|---|---|
| **AC** | Automated Coder，完全自动化编码 |
| **AECI** | Anthropic 内部版 ECI |
| **AIFM** | AI Futures Model |
| **AL0–AL5** | Anthropic 的 AI 自主等级 |
| **ASARA** | AI Systems for AI R&D Automation |
| **CRUX 2** | 开放世界 AI 研究项目评估 |
| **ECI** | Epoch Capabilities Index |
| **Fast year** | 12 个月内 ECI 前沿涨 ≥30 点 |
| **SAR** | Superhuman AI Researcher |
| **SIE** | Software Intelligence Explosion |
| **TED-AI** | Top-Expert-Dominating AI |

## 附录 B：关键数字速查

| 数字 | 含义 |
|---|---|
| **174** | ECI 前沿（2026-11） |
| **+14/年** | ECI 自 2024-09 的增速 |
| **30 点** | 快速年阈值 |
| **1.9× / 1.7×** | Anthropic AECI 总加速 / AI 归因加速 |
| **40 小时 / 3.6 个月** | METR 50% time horizon 及翻倍时间 |
| **2.3× / 3.0 个月 / 14.6 个月** | TasteVal compute multiplier / 翻倍 / 最终性能翻倍 |
| **29.7/100** | RSI Bench 最佳模型 |
| **26% / 0%** | Anthropic AL4+ / AL5（2026-08） |
| **62.8% / 85%** | CoBench Model 2 / 替代门槛 |
| **9% vs 15%** | 当前 vs 自持所需的 ECI→生产率回报 |
| **35.8% / 60.5%** | FRI ensemble 快速年 @2027 / @2030 |
| **90%** | 1.7× 轨迹在 2027 年底前达到 SAR |
| **2028-03** | OpenAI 自动化 AI researcher 目标 |

## 附录 C：本报告的判断与不确定性

| 判断 | 置信度 | 主要依据 | 可能错在哪 |
|---|---|---|---|
| SAR 中位 2027–2028 | 中 | AIFP、Takeoff Tracker、OpenAI 目标 | Research taste 迁移失败 |
| 严格 RSI 晚于 SAR | 中高 | 定义、RSI Bench、RAND | 内部突破未公开 |
| 2027 快速年概率 30–40% | 中 | FRI ensemble、趋势模型 | 低基率校准 |
| 当前未自持 | 中高 | Elasticity 校准 | 参数测量误差 |
| 广泛加速不确定 | 高 | 窄/宽能力区分 | 经济反馈超预期 |

---

*本报告为独立研究综述，不构成投资、政策或安全建议。所有预测均带有高度不确定性；引用数据以原始来源为准。*