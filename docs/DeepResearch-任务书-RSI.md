# Deep Research 任务书：RSI / AI Researcher 到达时间预测

**任务代号**：RSI-TIMELINE-DR-2026  
**版本**：1.0  
**创建日期**：2026-12-08  
**语言**：中文（关键术语保留英文）  
**交付物**：一份 8,000–15,000 字的深度研究报告（Markdown/PDF）  
**数据截止**：以 2026-12-08 为基准，允许引用更早的数据并标注 cutoff

---

## 0. 任务卡（Task Card）

| 项目 | 内容 |
|---|---|
| **角色** | 你是 AI 进展与风险方向的高级研究分析师，擅长时间线建模、证据评估和预测聚合 |
| **目标** | 系统回答“RSI / 超级 AI 研究者（SAR）何时到来”，并给出可证伪的判断与监测指标 |
| **核心问题** | 2027–2028 年出现 SAR 是否可信？严格 RSI 何时可能？哪些证据支持、哪些反驳？ |
| **方法** | 五层框架（数据 → 测量 → 模型 → 经济学 → 预测聚合）+ 三时钟模型（能力 / 判断 / 资源）+ 证据分级 |
| **交付物** | 深度研究报告，含摘要、证据地图、模型对比、交叉验证、情景概率、监测 Dashboard、参考文献 |
| **受众** | AI 政策研究者、技术战略团队、投资/风险分析师、记者 |
| **质量要求** | 每个数字有来源；区分事实 / 预测 / 观点；标注数据 cutoff；不混淆不同里程碑 |
| **禁区** | 不把“RSI 公告”等同于“RSI 能力”；不把公司自报数据当作中立证据；不给出没有区间的时间点预测 |

---

## 1. 任务背景

2026 年 11 月，AI Futures Project 发布《Q3.5 Timelines Update: Looks Like the Intelligence Explosion Will Happen in 2027 After All》，把 Superhuman AI Researcher（SAR）的中位预测提前到 2027 年。与此同时：

- METR 对 Anthropic 的评估显示，AI 研发能力进步约为历史速度的 **1.9×**，其中约 **80% 归因于 AI**（即 **1.7× AI 归因加速**）。
- Epoch AI 的 ECI 前沿仍在**线性增长**（约 +14 点/年），公开指标没有明显加速。
- P-Zero 的 TasteVal 显示 research taste 的算力效率约 **3 个月翻倍**，但最终性能仍约 **14.6 个月翻倍**。
- Scale Labs 的 RSI Bench（2026-12-02）显示，最强模型只缩小了 **29.7%** 的研发基线差距。
- Elasticity Institute 的校准认为，RSI **尚未自持**：当前回报约 **9%**，低于 **15%** 的自持阈值。
- FRI 的 LLM ensemble 给“快速年” **35.8% @2027、60.5% @2030**。

这些证据相互冲突，需要一个统一的框架来整合。本任务就是生产这个整合。

---

## 2. 核心研究问题

### 2.1 主问题

> **在未来 3–5 年内，AI 系统达到“超级 AI 研究者（SAR）”乃至“递归自我改进（RSI）”的概率有多大？关键证据、模型和分歧是什么？**

### 2.2 子问题（必须全部回答）

| ID | 子问题 | 需要产出的内容 |
|---|---|---|
| **RQ1** | 如何定义 RSI、SAR、TED-AI、Automated AI R&D、自持加速？ | 一张定义对照表；指出常见混淆 |
| **RQ2** | 当前 AI 在 AI 研发中的实际自动化程度如何？ | 代码、实验、调试、研究判断的分项证据 |
| **RQ3** | 公开指标与内部指标是否一致？为什么不一致？ | ECI vs AECI vs METR time horizon vs TasteVal |
| **RQ4** | 主要时间线模型（AIFM、Davidson SIE、Kwa、Elasticity）的机制、参数、输出和敏感性是什么？ | 模型对比表 + 各自假设 |
| **RQ5** | RSI 是否已经“自持”？判据是什么？ | dk > 1 条件；9% vs 15% 校准 |
| **RQ6** | 预测聚合（LLM ensemble、预测市场、专家调查）给出什么概率？ | 快速年、SAR、严格 RSI 的分层概率 |
| **RQ7** | 关键分歧（cruxes）是什么？哪些证据可以解决？ | 3–5 个 crux + 证伪信号 |
| **RQ8** | 如果 SAR 在 2027–2028 出现，治理含义是什么？ | 速度限制、内部模型监管、验证机制 |

---

## 3. 概念与操作性定义

报告中必须使用以下定义，并在首次出现时标注：

| 概念 | 操作性定义 | 备注 |
|---|---|---|
| **Automated AI R&D** | AI 能以等于人类研究者的水平、在同等成本下自主完成 AI 研发改进 | 可部分自动化 |
| **RSI** | AI 能完全自主地设计并开发自己的后继系统 | 严格定义；强调闭环 |
| **Self-sustaining acceleration** | AI 系统足以在没有外生投入增长的情况下加速 AI 能力进步 | 经济学判据核心 |
| **SAR** | 研究品味达到顶级人类研究者水平、且能完全自动化编码的 AI | AIFP 核心里程碑 |
| **TED-AI** | 在几乎所有认知任务上达到或超过顶级人类专家 | 比 SAR 更强 |
| **AC** | 能完全自动化一个 AGI 项目的编码工作 | SAR 的前置 |
| **Fast year** | 任意 12 个月内 ECI 前沿上升 ≥30 点 | 约 2× 历史速度 |

**必须在报告中明确区分**：RSI 公告 ≠ RSI 能力；SAR ≠ 严格 RSI；快速年 ≠ RSI；自动化 ≠ 加速。

---

## 4. 研究范围

### 4.1 In Scope

- AI 研发自动化的**执行层**（编码、实验实现、调试）
- AI 研发自动化的**判断层**（research taste、问题选择、结果解释）
- 时间线/起飞模型（AIFM、SIE、Kwa、Elasticity）
- 能力评测（ECI、AECI、METR time horizon、TasteVal、CRUX 2、CoBench、RSI Bench）
- 预测聚合（FRI、FutureSearch、Metaculus、Kalshi、Polymarket）
- 专家与个人预测（AIFP、Anthropic、OpenAI、DeepMind、独立研究者）
- 2026 年 11–12 月的治理动态（speed limit、pause、监管提案）
- 2027–2030 的情景与监测指标

### 4.2 Out of Scope

- 具体的对齐技术方案（除非直接影响 RSI 时间线）
- 芯片/数据中心的详细工程预测（只作为瓶颈变量）
- 广泛经济影响（除非用于判断“宽加速”）
- 地缘政治情景（除非影响算力/模型部署）
- 2035 年之后的长期预测（可提及，但不做重点）

---

## 5. 分析框架（必须使用）

### 5.1 五层框架

```
第五层  预测聚合      FRI / 预测市场 / 个人预测
          ↑
第四层  经济学        反馈回路、弹性、是否自持（Elasticity Institute）
          ↑
第三层  模型          时间线/起飞模型（AIFP、Davidson、Kwa）
          ↑
第二层  测量          能力评测、加速估计（METR、TasteVal、AECI）
          ↑
第一层  数据          能力指数、算力/算法趋势（Epoch AI ECI、GATE）
```

### 5.2 三时钟模型

| 时钟 | 指标 | 当前状态 | 判断 |
|---|---|---|---|
| **能力（Capability）** | ECI、AECI、METR time horizon | 执行能力快速提升 | 接近自动化 |
| **判断（Judgment）** | TasteVal、CRUX 2、CoBench | 仍显著落后 | 主要瓶颈 |
| **资源（Resources）** | 算力、数据、实验容量、组织 adoption | 约束存在 | 限制加速 |

**核心论点**：RSI = A × B × C 同时跨过阈值；仅 A 提升不足以产生 RSI。

### 5.3 证据分级

| 等级 | 来源类型 | 使用方式 |
|---|---|---|
| **A** | 同行评审/公开论文 | 作为主要依据 |
| **B** | 独立评估（METR、RAND、FRI） | 作为交叉验证 |
| **C** | 公司披露 | 标注利益冲突，不作为唯一依据 |
| **D** | 预测聚合（LLM、市场） | 作为概率参考，注明校准局限 |
| **E** | 评论/追踪 | 作为信号，不作为硬证据 |

---

## 6. 必须覆盖的机构、人物、模型与指标

### 6.1 机构

| 机构 | 关键人物 | 代表工作 | 必须引用 |
|---|---|---|---|
| **AI Futures Project** | Daniel Kokotajlo, Eli Lifland, Thomas Larsen, Romeo Dean, Brendan Halstead | AI 2027, AIFM, Q3.5 | 是 |
| **Forecasting Research Institute** | Simas Kučinskas, Nick Merrill, Josh Rosenberg, Ezra Karger | RSI 综述, LLM ensemble, ForecastBench | 是 |
| **METR** | Beth Barnes, Ajeya Cotra, Tom Cunningham, Parker Whitfill | Time horizon, Anthropic 评估, RSI 经济学 | 是 |
| **Epoch AI** | Jaime Sevilla, Pablo Villalobos, Tamay Besiroglu, Anson Ho, Phil Trammell | ECI, GATE | 是 |
| **Forethought** | Tom Davidson, Tom Houlden, William MacAskill, James Tillman | SIE 模型 | 是 |
| **Elasticity Institute** | Tom Cunningham, Basil Halperin, Cheryl Wu, Arjun Ramani | Economics of RSI | 是 |
| **P-Zero Research** | Oliver Jaffe, Dane Sherburn | TasteVal | 是 |
| **Scale Labs** | Darvin Yi, Advait Gosai | RSI Bench | 是 |
| **RAND** | Gopal P. Sarma 等 | RSI 政策评估 | 是 |
| **GovAI** | Alan Chan 等 | Intelligence explosion 治理 | 建议 |
| **AI Impacts** | Katja Grace 等 | 专家调查（2052 中位） | 是 |
| **FutureSearch** | Eli Lifland, Nikola Jurkovic | RSI 预测 | 建议 |

### 6.2 模型

| 模型 | 作者/机构 | 核心机制 | 必须提取 |
|---|---|---|---|
| **AIFM** | AIFP | 两阶段：编码 + 研究品味 | 参数、SAR 中位、敏感性 |
| **AI 2027** | AIFP | 情景模拟 | SC / SAR / 超智能日期 |
| **Davidson SIE** | Forethought | 固定算力下的软件反馈 | 压缩年份概率 |
| **Kwa 简化模型** | Thomas Kwa / METR | 8 参数、logistic 自动化 | 99% 自动化 ~2032 |
| **Elasticity RSI** | Elasticity Institute | 弹性网络、dk > 1 | 9% vs 15% |
| **FRI ensemble** | FRI | LLM 预测聚合 | 快速年概率 |

### 6.3 指标

| 指标 | 机构 | 当前值 | 阈值/信号 |
|---|---|---|---|
| ECI | Epoch AI | 174 | 快速年 +30 |
| ECI 增速 | Epoch AI | +14/年 | 加速信号 |
| AECI 加速 | METR/Anthropic | 1.9×（1.5–2.8） | ≥2× |
| AI 归因加速 | METR | 1.7× | ≥2× |
| Time horizon | METR | 40h；3.6 个月翻倍 | 174h ~2027-06 |
| TasteVal compute multiplier | P-Zero | 2.3×；3.0 个月翻倍 | 持续 ≤3 个月 |
| TasteVal 最终性能 | P-Zero | 14.6 个月翻倍 | 出现断点 |
| AL4+ | Anthropic | 26% | >50% |
| AL5 | Anthropic | 0% | 从 0 上升 |
| CoBench v2 | Anthropic | 62.8% | 85% 替代门槛 |
| CRUX 2 | 独立 | 2/1（拒） | ≥4 |
| RSI Bench | Scale Labs | 29.7/100 | >50 |
| 快速年概率 | FRI | 35.8% @2027 | >50% |
| 自持回报 | Elasticity | ~9% | ≥15% |

---

## 7. 必须核实的核心数据点

研究过程中必须逐一核实，并在报告中标注来源和 cutoff：

| # | 数据点 | 来源 | 备注 |
|---|---|---|---|
| 1 | ECI 前沿 174，+14/年，最大 12 个月 +23 | Epoch AI | 2026-11-20 |
| 2 | 快速年定义：12 个月 +30 点 | FRI | 约 2× 历史速度 |
| 3 | AECI 1.9×（1.5–2.8），80% AI 归因 → 1.7× | METR | 2026-11-05 |
| 4 | METR time horizon 40h，3.6 个月翻倍 | METR | TH1.1+TH2 |
| 5 | TasteVal 2.3×，3.0 个月翻倍，最终性能 14.6 个月 | P-Zero | 2026-10 |
| 6 | AIFP SAR 中位 2027-02 到 2027-11 | AIFP | 多方法 |
| 7 | 1.7× 条件下 90% 轨迹 2027 年底前达到 SAR | AIFP | 过滤 AIFM |
| 8 | 1.7× + 1.2× May 条件下 92% | AIFP | 同上 |
| 9 | FRI ensemble：35.8% @2027，60.5% @2030 | FRI | LLM |
| 10 | 76% 快速年归因于 AI 自动化 | FRI | 条件概率 |
| 11 | 内部领先 6.6 点 @2027，10.4 点 @2030 | FRI | 中位 |
| 12 | Elasticity：9% vs 15% | Elasticity | 校准 |
| 13 | Scale RSI Bench：29.7 最佳，预训练 ≤6.2 | Scale Labs | 2026-12-02 |
| 14 | Anthropic AL4+ 26%，AL5 0% | Anthropic | 2026-08 |
| 15 | CoBench 62.8% vs 85% | Anthropic | Model 2 |
| 16 | OpenAI 目标：自动化 AI researcher 2028-03 | OpenAI | 公司目标 |
| 17 | AI Impacts 中位 2052 | AI Impacts | 2024 调查 |
| 18 | Kalshi RSI 2026/2027/2028：18%/69%/62% | Kalshi | 非单调 |
| 19 | Metaculus：弱通用 AI 2027-08，通用 AI 2030-06 | Metaculus | 社区 |
| 20 | Davidson SIE：60% 压缩 ≥3 年进 1 年；20% ≥10 年 | Forethought | 2025-08 |

---

## 8. 关键分歧（Cruxes）与证伪信号

| # | Crux | 乐观方论据 | 怀疑方论据 | 证伪信号 |
|---|---|---|---|---|
| 1 | Research taste 能否外推 | TasteVal 3 个月翻倍；AIFP 参数 | TasteVal 最终性能仍 14.6 个月；任务窄 | TasteVal 翻倍回到 >6 个月 |
| 2 | Benchmark → 真实研发 | PostTrainBench 接近人类；CoBench 提升 | CRUX 2 全拒；RSI Bench 29.7 | CRUX 2 ≥4；RSI Bench >50 |
| 3 | 算力/数据瓶颈 | 算法进步可抵消 | 算力/能源/数据限制 | dk 持续 <1 |
| 4 | 窄 vs 宽 | 加速会扩散 | 只限于 AI R&D | 经济/科学证据 |
| 5 | 内部 vs 公开 | 内部领先 1–4 个月 | 公开指标才是真实 | 内部数据披露 |
| 6 | 定义 | RSI 公告即可 | 严格闭环才算 | 定义共识 |

---

## 9. 来源优先级与检索策略

### 9.1 来源优先级

1. **原始论文/模型**：AIFP、Davidson & Houlden、Kwa、Cunningham et al.、Jaffe & Sherburn
2. **独立评估**：METR、RAND、FRI、Epoch AI
3. **公司披露**：OpenAI、Anthropic、Google DeepMind 系统卡 / S-1 / 博客
4. **预测聚合**：FRI ensemble、FutureSearch、Metaculus、Kalshi、Polymarket
5. **评论/追踪**：Import AI、AI 2027、行业访谈、媒体

### 9.2 推荐检索词

**英文：**
- `"recursive self-improvement" forecast 2027`
- `"superhuman AI researcher" timeline`
- `"AI R&D automation" forecast`
- `"TasteVal" research taste benchmark`
- `"METR time horizon" 2026`
- `"Epoch Capabilities Index" frontier`
- `"AI Futures Model" SAR`
- `"Economics of Recursive Self-Improvement"`
- `"RSI Bench" Scale Labs`
- `"fast year" ECI 30 points`
- `"AI 2027" takeoff forecast`
- `"AI Impacts" survey 2024 timelines`
- `Kalshi RSI announcement`
- `Metaculus AGI 2027`
- `Anthropic RSI threshold`
- `OpenAI automated AI researcher 2028`

**中文：**
- `递归自我改进 RSI 预测`
- `超级 AI 研究者 时间线`
- `AI 研发自动化 预测`
- `研究品味 TasteVal`
- `AI 时间线 2027`

### 9.3 纳入/排除标准

**纳入：**
- 2024–2026 年发布
- 有明确方法、数据或可验证预测
- 直接涉及 RSI、SAR、AI R&D 自动化、时间线

**排除：**
- 无来源的二手转述
- 纯营销/炒作内容
- 与 AI 研发自动化无关的 AGI 泛论
- 无法核实日期的匿名帖子

---

## 10. 交付物结构（必须遵循）

```
1. 摘要（Executive Summary）
   - 5–10 条核心发现
   - 一句话结论

2. 研究问题与方法
   - 主问题、子问题
   - 五层框架 + 三时钟模型
   - 证据分级

3. 概念与测量框架
   - 定义对照表
   - 测量栈

4. 证据地图
   - 来源分级表
   - 关键事件时间线
   - 三角验证（公开 / 内部 / 发现记录）

5. 数据层：能力增长
   - ECI
   - AECI / METR
   - TasteVal
   - 公开 benchmark / RSI Bench

6. 模型层
   - AIFM
   - Davidson SIE
   - Kwa
   - 模型对比表
   - 敏感性分析

7. 经济学层
   - dk > 1 判据
   - 9% vs 15% 校准
   - 窄 vs 宽

8. 预测聚合层
   - FRI ensemble
   - 预测市场
   - 专家调查
   - 个人预测

9. 交叉验证与综合
   - 映射到同一里程碑
   - 一致点 / 分歧点
   - 预测差异的来源
   - 敏感性

10. 情景与概率
    - 情景 A/B/C
    - 条件概率表

11. 监测 Dashboard
    - 核心指标
    - 领先/同步/滞后
    - 证伪信号

12. 证据质量与偏差
    - 偏差清单
    - 缓解措施

13. 政策与治理含义
    - speed limit / pause
    - 内部模型监管
    - 验证机制

14. 结论

15. 参考文献

附录：
A. 术语表
B. 关键数字速查
C. 判断与不确定性表
```

---

## 11. 质量与引用标准

1. **每个数字必须有来源**，并标注日期（如 `METR, 2026-11-05`）。
2. **区分三类陈述**：
   - **事实**：有公开数据/文件支持
   - **预测**：来自模型/市场/专家，标注概率与条件
   - **观点**：作者判断，明确标注
3. **标注数据 cutoff**：不同来源 cutoff 不同（Nov 3 / Nov 20 / Dec 6），必须说明。
4. **不混淆里程碑**：SAR、严格 RSI、快速年、TED-AI 分开报告。
5. **给出区间**，不只给点估计。
6. **纳入反方观点**：至少引用 Narayanan/Kapoor、Karpathy、AI Impacts 调查等保守来源。
7. **可证伪**：每个情景配“证伪信号”。
8. **引用格式**：作者/机构，标题，日期，URL。

---

## 12. 约束与风险

| 风险 | 说明 | 缓解 |
|---|---|---|
| **数据过时** | 领域变化快，2026-11 的数据可能已更新 | 标注 cutoff；优先最新来源 |
| **公司自报偏差** | OpenAI/Anthropic 数据有利益冲突 | 用 METR/FRI/RAND 交叉验证 |
| **Redaction** | Anthropic 隐去多数关键证据 | 降低单一来源权重；注明不确定性 |
| **Benchmark 过拟合** | 模型可能专门优化 ECI/TasteVal | 看开放世界评估（CRUX 2、RSI Bench） |
| **选择偏差** | 乐观者更愿意发布预测 | 纳入怀疑派；注明样本偏差 |
| **市场噪声** | Kalshi/Polymarket 流动性低 | 不单独使用市场数据 |
| **LLM 预测校准** | 低基率问题校准未知 | 与趋势模型、专家调查三角验证 |
| **定义漂移** | “RSI”被用于不同强度 | 全文使用统一操作性定义 |

---

## 13. 已有基础（Seed Findings）

以下是前期研究已确认的结论，可作为起点，但仍需在报告中核实：

1. **2027–2028 是 SAR 的合理中位窗口**，由 AIFP、Takeoff Tracker、OpenAI 目标共同指向。
2. **公开指标没有明显加速**：ECI +14/年；METR MCI 无加速。
3. **内部指标有加速**：AECI 1.9×；AI 归因 1.7×。
4. **执行自动化已发生**：Anthropic 90%+ 代码由 AI 写；AL4+ 26%。
5. **判断仍是瓶颈**：AL5 0%；CoBench 62.8% vs 85%；CRUX 2 全拒；RSI Bench 29.7。
6. **RSI 尚未自持**：Elasticity 9% vs 15%。
7. **预测聚合偏保守**：FRI ensemble 快速年 35.8% @2027。
8. **严格 RSI 概率低**：本报告主观估计 5–10% @2027、10–20% @2028、20–35% @2030。
9. **治理窗口收窄**：Amodei speed limit、Anthropic 五点方案、Altman 12-06 呼吁限制。
10. **最大不确定性在测量**：research taste 迁移性、内部数据可信度、算力瓶颈。

---

## 14. 可选扩展

如果时间和预算允许，可增加：

- **访谈**：AI 实验室研究者、METR/FRI 研究员、政策制定者
- **定量建模**：复现 AIFM 或 Kwa 模型，做敏感性分析
- **可视化**：预测时间轴、证据热力图、Dashboard
- **国别比较**：美国/中国/欧洲的 RSI 治理路径
- **历史回测**：过去 5 年时间线预测的准确性
- **替代情景**：AI 2027 的“slowdown”分支、监管暂停情景

---

## 15. 一句话任务描述（可直接粘贴给 Deep Research）

> 请对“RSI / 超级 AI 研究者（SAR）何时到来”做一次深度研究。以 2026 年 12 月为数据截止，系统梳理 AI 研发自动化的执行与判断两层证据，比较 AI Futures Project 的 AIFM、Forethought 的软件智能爆炸模型、Thomas Kwa 的简化模型和 Elasticity Institute 的 RSI 经济学，整合 METR、Epoch AI、P-Zero TasteVal、Scale RSI Bench、FRI LLM ensemble、预测市场和专家调查。重点回答：2027–2028 年出现 SAR 是否可信？严格 RSI 何时可能？RSI 是否已经自持？关键分歧和证伪信号是什么？输出一份 8,000–15,000 字的中文报告，包含摘要、证据地图、模型对比、交叉验证、情景概率、监测 Dashboard 和参考文献。每个数字标注来源和日期，区分事实/预测/观点，不混淆 SAR、严格 RSI、快速年和 TED-AI。

---

*本任务书为 Deep Research 的输入规范；执行者可根据新证据调整，但必须保留核心问题、定义框架和质量标准。*