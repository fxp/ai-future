# RSI 与 AI Researcher 到达时间：研究综述与预测框架

**版本**：v1.0  
**日期**：2026-12-08  
**范围**：递归自我改进（RSI）、AI 研发自动化、Superhuman AI Researcher（SAR）到达时间的预测方法与证据  
**方法**：按“数据 → 测量 → 模型 → 经济学 → 预测聚合”五层框架组织

---

## 0. 摘要

本报告梳理当前预测“RSI / AI researcher 何时到来”的主要研究路径，并把分散的机构、模型和数据放进一个统一框架。核心结论如下：

1. **2027 年是当前最集中的“强预测”年份，但不是共识。** AI Futures Project（AIFP）在 2026 年 11 月把 Superhuman AI Researcher（SAR）的中位预测提前到 2027 年；其多种简单模型给出的区间大致是 2027 年中到 2028 年中。
2. **“测量”比“模型”更关键。** METR 的 time horizon、Anthropic 的 AECI、Epoch AI 的 ECI、P-Zero 的 TasteVal，是决定所有模型输出的底层输入。这些指标本身的可靠性，是最大的不确定性来源。
3. **严格意义上的 RSI 仍未被证实。** 截至 2026 年 12 月，没有实验室声称已实现“无人类介入、端到端自我改进”的系统；争论集中在“部分自动化 + 加速”是否足以在 2027–2028 年跨过阈值。
4. **经济学模型给出一个有用的判据：反馈回路是否自持，取决于弹性乘积是否大于 1（dk > 1）。** Elasticity Institute 的校准认为当前回路“还不够强，但在增强”，这与“2027–2028 到达、但未必瞬间爆炸”的判断相容。
5. **预测聚合层（FRI 的 LLM ensemble、预测市场）给出的概率明显低于最激进的模型。** 例如 FRI 的 LLM ensemble 认为“快速年”（ECI 12 个月涨 30+ 点）在 2027 年底前发生的概率约 36%，2030 年底前约 61%。

**一句话判断**：如果只看“SAR / 大部分 AI 研发自动化”，2027–2028 是一个合理的中位窗口；如果看“严格 RSI / 智能爆炸”，则更可能被推迟到 2028 年之后，且高度依赖 research taste 能否持续外推。

---

## 1. 研究问题与概念界定

### 1.1 五个核心概念

| 概念 | 定义 | 备注 |
|---|---|---|
| **Automated AI R&D** | AI 能以等于人类研究者的水平、在同等成本下自主完成 AI 研发改进 | 可以是“部分自动化” |
| **Recursive Self-Improvement (RSI)** | AI 能完全自主地设计并开发自己的后继系统 | 强调“闭环”和“无人类介入” |
| **Superhuman AI Researcher (SAR)** | 研究品味达到顶级人类研究者水平、且能完全自动化编码的 AI | AIFP 的核心里程碑 |
| **Top-Expert-Dominating AI (TED-AI)** | 在几乎所有认知任务上达到或超过顶级人类专家 | 比 SAR 更强 |
| **Automated Coder (AC)** | 能完全自动化一个 AGI 项目的编码工作 | SAR 的前置条件 |

### 1.2 定义分歧

当前文献的一个主要混乱来自“RSI”一词被用于至少三种不同强度：

- **弱递归（weak recursion）**：技术是自身生产的关键投入（如铁器、软件）。Dean Ball 的区分。
- **强递归（strong recursion）**：系统能自主规划并执行后继系统的开发。
- **智能爆炸（intelligence explosion）**：能力在有限时间内趋于极端增长。

不同机构的预测之所以看起来矛盾，很多时候是因为他们预测的不是同一个东西。阅读任何时间线预测时，第一步都应该是确认：**它预测的是 AC、SAR、TED-AI，还是严格 RSI？**

---

## 2. 方法论：五层分析框架

本报告把该领域拆成五层。越往下越接近“原始事实”，越往上越接近“判断与概率”。

```
第五层  预测聚合      FRI / 预测市场 / 个人预测
          ↑
第四层  经济学        反馈回路、弹性、是否自持（Elasticity Institute）
          ↑
第三层  模型          时间线/起飞模型（AIFP、Davidson、Kwa）
          ↑
第二层  测量          能力评测、加速估计（METR、TasteVal、Anthropic AECI）
          ↑
第一层  数据          能力指数、算力/算法趋势（Epoch AI ECI、GATE）
```

**为什么按这个顺序？** 因为所有模型最终都依赖“能力增长曲线”这一输入；而这条曲线来自测量；测量又依赖数据和指标设计。只比较模型输出、不比较底层输入，很容易得出虚假的分歧或虚假的一致。

---

## 3. 第一层：数据与能力指数

### 3.1 Epoch AI：ECI 与 GATE

- **ECI（Epoch Capabilities Index）** 是当前最常用的“通用能力”标尺，把多个 benchmark 聚合成一个分数。
- 截至 2026 年 11 月，ECI 前沿约为 **174**（GPT-6.2 Astra，2026-11-17）；过去 12 个月上升约 **21 点**。
- FRI 把“快速年”定义为：**任意 12 个月内 ECI 前沿上升 ≥ 30 点**，约为 2024 年 9 月以来速度的两倍。
- Epoch 的 **GATE** 模型则从算力、算法、投资等宏观变量出发，给出增长情景。

**作用**：为“是否在加速”提供一个可公开追踪的、相对中立的标尺。  
**局限**：ECI 是聚合指标，对“AI 研发”这一特定能力未必敏感；且前沿模型的内部版本可能领先公开版本数月。

### 3.2 METR：Time Horizon 与加速评估

- METR 的 **time horizon** 衡量“AI 能以 50% 可靠性完成多长的人类任务”。2026 年更新显示，GPT-6 Astra 的 50% horizon 约为 **40 小时**，翻倍时间约 **3.6 个月**。
- 按此速度，达到 AI 2027 情景所需的 **174 小时**阈值大约在 **2027 年 6 月**。
- METR 对 Anthropic 的评估认为：AI 研发进度相对历史趋势加速约 **2×**，其中约 **80%** 可归因于 AI，即 **1.7× AI 归因加速**。

**作用**：把“能力”转成“能完成多长任务”的可比单位，是 AIFP 模型的关键输入。  
**局限**：50% 可靠性阈值偏宽松；80% 归因估计依赖大量被 redact 的内部证据。

### 3.3 P-Zero：TasteVal

- TasteVal 试图测量“实验研究品味”：在固定编码代理的前提下，AI 需要多少实验算力才能达到人类专家的研究结果。
- 2026 年 10 月报告：自 2025 年 12 月以来，前沿模型的 research taste **每 3.0 个月翻倍**（95% CI 1.7–5.0 个月）；Opus 5.5 的 compute multiplier 约 **2.30×**。

**作用**：把 AIFP 模型中最重要的“research taste”参数变成可测对象。  
**局限**：benchmark 任务与真实 AI 研发的迁移性未知；样本小、区间宽。

### 3.4 数据质量问题

- **自报偏差**：labor uplift、自动化比例等大量数据来自公司自报。
- **Redaction**：METR 指出 Anthropic 隐去了其认为最有信息量的多数证据。
- **选择偏差**：愿意公开发布定量预测的，往往是最乐观的一批人。
- **非单调市场**：2026 年 11 月 Kalshi 上“2027 年 RSI”概率一度高于“2028 年”，说明市场数据本身有噪声。

---

## 4. 第三层：时间线与起飞模型

### 4.1 AI Futures Model（AIFP）

AIFP 的模型分两阶段：

1. **Stage 1：自动化编码（AC）**  
   从 METR time horizon 外推，估计何时能完全替代项目编码工作。
2. **Stage 2：自动化 research taste（SAR）**  
   在 AC 之后，模型继续提升“选择研究方向、设计实验、解释结果”的能力，直到达到顶级人类研究者水平。

核心参数：
- 当前 research taste（以“AI 公司研究者能力标准差”为单位，中位研究者 = 0 SD，SAR ≈ +3.09 SD）
- 每一年“2025 年速度的 AI 进展”带来的 taste 提升（SD/y2025）
- 自动化对进度的反馈强度

**2026 年 11 月更新（Q3.5）的关键结果：**

| 方法 | SAR 预测 |
|---|---|
| Research taste 线性外推（基准） | 2027 年 11 月 |
| 同上，Monte Carlo | 中位 2027 年 7 月；65% 在 2027 年底前；84% 在 2028 年底前 |
| Labor uplift 指数外推 | 约 2028 年 8 月 |
| 外推 Anthropic 自动化等级 | 2027 年 11 月 |
| 外推 software R&D uplift / ECI | 2027 年 7 月或 12 月 |
| Tom Davidson toy model | 2027 年（软件奇点条件下约 1 年） |
| 过滤后的 AIFM（条件于 1.7× 加速） | 中位 2027 年 2 月 |

**结论**：所有作者都认为 SAR 大概率在 2027 年到来，TED-AI 在 2028 年前到来的概率为 35–65%。

### 4.2 Tom Davidson 的 toy model

核心直觉：如果第一次“进度翻倍”用了 12 个月，而现在速度是 2×，那么下一次翻倍可能只需 6 个月；再下一次 3 个月、1.5 个月……在“纯软件奇点”条件下，约 1 年内达到极高水平。

这个 toy model 的价值不在于精确，而在于展示：**只要反馈足够强，时间线对“当前加速度”极其敏感**。它也是 AIFP 文章中“toy model”这一说法的来源之一。

### 4.3 Thomas Kwa 的简化模型

Kwa 的模型刻意保守：
- 假设 AI 永远不会 100% 自动化 AI 研发，只无限接近；
- 自动化遵循 Amdahl 定律，不考虑完全替代；
- 结果：**99% 的 AI 研发自动化约在 2032 年**。

它的意义是提供一个“下界”参照：即使没有 fast takeoff，趋势外推也能在 2030 年代初达到很高自动化。

### 4.4 模型对比

| 模型 | 类型 | 中位/代表预测 | 主要假设 |
|---|---|---|---|
| AI 2027 情景 | 叙事 + 模拟 | SC 2027-03，SAR 2027-08 | 强 feedback，快速起飞 |
| AIFM（AIFP） | 蒙特卡洛 | SAR 2027–2028 | research taste 外推 + 自动化 |
| Davidson toy model | 解析 toy | 奇点约 1 年 | 纯软件、反馈强 |
| Kwa 简化模型 | 保守外推 | 99% 自动化 ~2032 | 无完全自动化、Amdahl |
| FRI LLM ensemble | 概率聚合 | 快速年 36% @2027，61% @2030 | 多模型独立研究 |

---

## 5. 第四层：经济学与“是否自持”

Elasticity Institute 的 *The Economics of Recursive Self-Improvement* 提供了目前最清晰的形式化判据。

**核心反馈回路：**

- 研究努力 \(E = U \times X\)，其中 \(U\) 是 AI 软件研发 uplift，\(X\) 是外生投入（算力、人类、数据）。
- 累计研究每翻倍，ECI 提升 \(k\) 点。
- ECI 每提升 1 点，\(U\) 翻倍 \(d\) 次。
- **自持加速条件：\(dk > 1\)。**

**校准结论：**
- 当前 \(dk\) 可能略小于 1，但 \(d\) 在上升（因为 AI 对 AI 研发越来越重要），回路在增强。
- 因此“RSI 尚未自持，但不能排除未来几年内跨过阈值”是较稳健的判断。

**意义**：它把“会不会爆炸”从叙事争论变成参数估计问题，并给出 AI 公司应该公开哪些数据的“wish list”。

---

## 6. 第五层：预测聚合

### 6.1 FRI 的 LLM ensemble

- 18 个预测问题，覆盖 fast year、AL5、CRUX 2 论文评分等。
- 四个前沿模型（Claude Opus 5.5、Sonnet 5.5、Fable 5.1、GPT-6 Astra），每个问题重复 5 次，集成取中位。
- 截至 2026-11-20：
  - **快速年在 2027 年底前：约 36%**
  - **快速年在 2030 年底前：约 61%**
  - 若发生快速年，**约 76%** 归因于 AI 研发自动化

### 6.2 预测市场

| 市场/问题 | 概率 |
|---|---|
| Kalshi：OpenAI/Anthropic 2026 年底前宣布 RSI | 约 18% |
| Kalshi：2027 年底前 | 约 69% |
| Kalshi：2028 年底前 | 约 62%（非单调，说明噪声） |
| Polymarket：2026 年底前宣布 RSI | 约 9–11% |
| Metaculus：弱通用 AI 宣布 | 中位 2027-08 |
| Metaculus：通用 AI 宣布 | 中位 2030-09 |

### 6.3 个人预测（代表性）

| 人物 | 预测 |
|---|---|
| Dario Amodei | 2027–2028 年可能实现“当前一代 AI 自主构建下一代” |
| Jack Clark | 2027 年更可能实现 full RSI（此前为 2028）；60% 概率 2028 年底前自动化 AI R&D |
| AI 2027 作者 | SAR 大概率 2027 |
| Shane Legg | 50% “minimal AGI” 在 2028 年前 |
| Demis Hassabis | 约 2030 年 ±1 年 |
| Ray Kurzweil | 2029 |
| Arvind Narayanan / Sayash Kapoor | 渐进自动化，而非单一 RSI 时刻 |

---

## 7. 预测汇总与情景分析

### 7.1 汇总表

| 机构/来源 | 预测对象 | 中位/代表值 | 方法 |
|---|---|---|---|
| AIFP Q3.5 | SAR | 2027（Feb–Nov 区间） | 多模型 + AIFM |
| AI 2027 | SC / SAR | 2027-03 / 2027-08 | 情景模拟 |
| Kwa | 99% AI R&D 自动化 | ~2032 | 保守外推 |
| FRI | 快速年 | 36% @2027，61% @2030 | LLM ensemble |
| OpenAI | 自动化 AI researcher | 2028-03 | 公司目标 |
| Metaculus | 弱通用 AI | 2027-08 | 社区 |
| Metaculus | 通用 AI | 2030-09 | 社区 |

### 7.2 三种情景

**情景 A：2027 快速起飞（概率约 20–35%）**
- TasteVal / time horizon 继续按当前速度改善；
- Anthropic AL4 → AL5 在 2027 年内完成；
- ECI 出现 30+ 点的“快速年”；
- SAR 在 2027 年出现，TED-AI 2028 年前后出现。

**情景 B：2028–2030 渐进加速（概率约 35–50%）**
- 部分任务自动化，但 research taste 迁移不及预期；
- 算力/数据/实验瓶颈拖慢反馈；
- SAR 在 2028–2029 年，严格 RSI 更晚；
- 这是最接近“趋势延续 + 温和加速”的情景。

**情景 C：2030 之后 / 无明显 RSI（概率约 20–35%）**
- Research taste 的 benchmark 提升不能转化为真实研发；
- 反馈回路 \(dk\) 长期 < 1；
- 自动化停留在“强助手”水平；
- 严格 RSI 可能永远不会以“单一时刻”出现。

> 注：以上概率是对各来源的综合主观区间，不是单一模型的输出。

---

## 8. 关键分歧（Cruxes）

1. **Research taste 能否外推？**  
   TasteVal 的 3 个月翻倍若持续，几乎必然导向 2027–2028；但 benchmark 与真实研发的迁移性是最大问号。

2. **Benchmark 到真实研发的迁移。**  
   “在 TasteVal 上更省算力”是否等于“在真实项目中做出更好的研究判断”？目前证据不足。

3. **算力与数据瓶颈。**  
   即使软件研发加速，训练算力、数据、实验资源是否会同比例跟上？这决定 \(dk\) 能否 > 1。

4. **窄能力 vs 宽能力。**  
   AI 可能只在 AI R&D benchmark 上变强，而不在广泛经济任务上变强。Elasticity 论文特别强调这一区分。

5. **内部 vs 公开。**  
   最强的模型可能只在实验室内部部署，公开指标会低估真实进展；反之，内部数据也可能被选择性披露。

6. **定义与测量。**  
   “RSI 是否发生”高度依赖定义；不同定义的预测不可直接比较。

---

## 9. 证据质量评估

| 证据类型 | 优势 | 风险 |
|---|---|---|
| 公司自报（uplift、自动化比例） | 最接近真实内部进展 | 利益冲突、选择性披露 |
| 公开 benchmark（ECI、TasteVal） | 可复现、可追踪 | 可能不具代表性、易被优化 |
| METR 评估 | 独立、方法透明 | 依赖公司配合，常被 redact |
| 预测市场 | 聚合信息、激励真实 | 流动性低、非单调、易受噪声影响 |
| LLM ensemble | 可扩展、可重复 | 对低基率问题校准未知 |
| 专家调查 | 覆盖广 | 选择偏差、更新慢 |

**总体判断**：当前最强的证据是“AI 正在加速 AI 研发”这一方向性事实；最弱的环节是“这种加速能否持续并跨过自持阈值”的定量估计。

---

## 10. 监测指标与预警 Dashboard

建议持续跟踪以下指标（按重要性排序）：

| 指标 | 来源 | 阈值/信号 | 当前（2026-12） |
|---|---|---|---|
| ECI 12 个月涨幅 | Epoch AI | ≥ 30 点 = 快速年 | 约 21 点 |
| METR time horizon 翻倍时间 | METR | 持续 ≤ 4 个月 | 约 3.6 个月 |
| TasteVal 翻倍时间 | P-Zero | 持续 ≤ 3 个月 | 3.0 个月 |
| Anthropic AL5 任务占比 | Anthropic | 从 0% 开始上升 | 0%（AL4 约 26%） |
| AI 归因加速 | METR / 公司 | ≥ 1.7× 并上升 | 约 1.7× |
| 快速年市场概率 | Kalshi / Polymarket | 2027 概率 > 50% | 约 69%（Kalshi，噪声大） |
| 内部-公开 ECI 差 | 公司披露 | 持续扩大 | 不透明 |

**使用方式**：不要看单一指标；当“ECI 快速年 + time horizon 加速 + TasteVal 持续 + AL5 上升”同时出现时，情景 A 的概率应显著上调。

---

## 11. 结论与建议

### 11.1 结论

- **SAR 的合理中位窗口是 2027–2028 年**，但这是条件于“当前加速持续”的判断，不是无条件预测。
- **严格 RSI 更可能晚于 SAR**，因为“完全自主闭环”比“达到顶级研究者水平”要求更高。
- **最大的不确定性不在模型，而在测量**：research taste 的可迁移性、内部数据的可信度、以及算力瓶颈。
- **经济学判据（dk > 1）是目前最好的“是否自持”试金石**，应成为跟踪重点。

### 11.2 对不同读者的建议

- **研究者**：优先做“测量”而非“再建一个模型”。TasteVal 类 benchmark 的迁移性、AL5 的判定标准、以及公司数据披露，是最高杠杆的研究方向。
- **政策制定者**：不要等“RSI 被宣布”才行动；2027–2028 的 SAR 窗口意味着治理设计需要提前。
- **投资者/企业**：把“AI 研发自动化”当作一个可观测的连续变量，而非二元事件；用 dashboard 而非单点预测。
- **普通读者**：看到“2027 年 RSI”时，先问三个问题：定义是什么？依据哪个指标？如果指标不延续，结论会怎样？

---

## 12. 主要来源

- AI Futures Project, *Q3.5 Timelines Update: Looks Like the Intelligence Explosion Will Happen in 2027 After All*, 2026-11-10.  
  https://blog.aifutures.org/p/q35-timelines-update-looks-like-the
- AI Futures Project, *AI Futures Model*.  
  https://www.aifuturesmodel.com/
- Forecasting Research Institute, *How Close Is Recursive Self-Improvement? A Review of the Evidence*, v2, 2026-11-24.  
  https://forecastingresearch.org/research/recursive-self-improvement
- METR, *Anthropic AI R&D Acceleration Assessment*, 2026-11-05.  
  https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/
- Epoch AI, *ECI*.  
  https://epoch.ai/eci
- P-Zero Research, *TasteVal*.  
  https://pzeroresearch.com/work/tasteval/
- Cunningham et al., *The Economics of Recursive Self-Improvement*, arXiv:2609.15802, 2026.  
  https://arxiv.org/abs/2609.15802
- Elasticity Institute.  
  https://elasticity.institute/
- Forethought, *Will AI R&D Automation Cause a Software Intelligence Explosion?*  
  https://forethought.org/research/will-ai-r-and-d-automation-cause-a-software-intelligence-explosion
- AI 2027.  
  https://ai-2027.com/
- Thomas Kwa, *A simpler AI timelines model predicts 99% AI R&D automation in ~2032*, LessWrong, 2026-02-12.  
  https://www.lesswrong.com/posts/uy6B5rEPvcwi55cBK/research-note-a-simpler-ai-timelines-model-predicts-99-ai-r

---

*本报告为研究综述，不构成投资或政策建议。所有预测均带有高度不确定性；引用数据以原始来源为准。*