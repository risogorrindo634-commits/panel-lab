# panel-lab 前沿算法调研与全局算法科研地图（v1.1）

> **编制日期**：2026-12-23 ｜ **契约基准**：契约集 1.9（`00`–`05`）、经验库 1.0（`06`） ｜ **范围**：纯调研与战略规划（无代码修改、无实验启动）
> **交叉参考**：融合 [risogorrindo634-commits/AIResearch](https://github.com/risogorrindo634-commits/AIResearch) 既有十家大厂调研、电信用户行为预测专题、Scaling Law 与世界模型笔记
> **定位**：面向 RSI 自主算法创新与内网 LUM 生产迁移的可持续更新战略地图
> **交互版**：研究站点「算法地图」页按本报告整理节点，实验状态以页面读到的已核验记录为准。维护方法见 [算法地图维护说明](../research/algorithm-map.md)。

---

## 执行摘要与核心战略判断

`panel-lab` 的长期科研主线是在严格时间因果、无测试泄漏与强树双对照的契约体系下，探索**基于 Transformer 及现代神经网络的多周期用户行为时序预训练与表示学习**，实现**纯单网（04§2）**在跨期与独立锁定评测中持续超越强 GBDT，并将可验证的通用算法能力迁移至内网目标引擎 **LUM**（05§1–4）。

> [!IMPORTANT]
> **三项全局战略判断（基于 2023–2026 跨领域实证、`AIResearch` 十家大厂共识与 panel-lab 29 轮真实实验交叉印证）**
> 1. **突破 G0（预训练稳定优于随机初始化）的第一瓶颈不在算力，而在「目标错位 + 配方欠拟合 + 零无标签规模红利」**：W19 与 W11 的拆解显示，`NX − NJ` 的 ~78%–84% 表面差距来自微调配方本身（`NR − NJ` = −0.0257 / −0.0217）；剔除配方后仍存在 **−0.0062 至 −0.0078 的纯权重负迁移（`NI − NR`，6/6 种子全负）**，根源于单步全表分布重建（346 列等权 HL-Gauss）诱发了**目标尺度错位、同周冗余列捷径与表征可塑性丧失**，且当前同窗协议未引入额外无标签用户与跨窗语料。这与 `AIResearch` 十家大厂共识高度一致：**真正拉开差距的首先是表示、未来窗口目标与数据治理，而非盲目堆叠模型层数**。
> 2. **在现有 12×346 聚合周表上，超越强 GBDT 面临「表格结构壁垒」与「聚合信息上界」双重约束**：近两年表格 DL（TabM、RealMLP）、事件序列评测（`arXiv:2611.18914`）以及 Meta LLaTTE / 蚂蚁 Densing Law 均证实，缺少高密度语义特征时单纯堆深 Transformer 层数会极早饱和甚至退化；**要在同输入下稳过 G2（+0.004）并冲击 G3（+0.010），必须引入符合纯单网契约的表格-时序专用归纳偏置（如参数高效隐式集成 TabM、零膨胀分叉数值编码、长度/样本年龄条件化）**。
> 3. **冲击 G4（+0.020）、G5（+0.050）乃至长期挑战（> +0.200）无法仅靠微调聚合宽表架构完成**：工业界实现 +0.03~+0.04 AUC 跃迁的真实案例（如 Nubank NuFormer 2.0、Alibaba LUM+FAT、Meta HSTU）无一例外依赖于**两大非对称杠杆**——（a）向**双流分治（稠密周期用量流 + 稀疏关键突变事件流）**演进，打破人工周聚合的信息瓶颈；（b）利用**海量无标签人群与跨时间窗预训练 + 任务对齐/未来窗口潜空间动力学预测**（JEPA / TAPES / PinnerFormer 范式）。

### 全局算法科研地图总览

```mermaid
flowchart LR
    subgraph S["六大跨领域前沿知识源 (2023-2026 & AIResearch)"]
        S1["时序基础模型 TSFM<br/>Chronos-2/3 · Toto 2.0 · Moirai<br/>TimesFM · TiRex · iTransformer"]
        S2["表格学习与 TFM<br/>TabM · RealMLP · ModernNCA<br/>TabPFN v2/3 · TabICL · TabReD"]
        S3["工业用户行为与 LUM 生态<br/>NuFormer 2.0 · HSTU · Alibaba LUM<br/>Huawei GTS-LUM · PinnerFormer · TAPES"]
        S4["自监督与潜空间表征<br/>LeJEPA/SIGReg · T-JEPA · MTS-JEPA<br/>TimeMAE · TimeDART · CoLES"]
        S5["世界模型与分布学习<br/>LeWorldModel · TD-MPC2 · DreamerV3<br/>HL-Gauss · DeepHit Survival"]
        S6["优化理论、Scaling 与漂移<br/>Plasticity Loss · Local Redundancy<br/>LAIN · Sample Age · LLaTTE · SAN"]
    end

    subgraph M["panel-lab 八大核心算法维度"]
        D1["1. 数据表示与粒度"]
        D2["2. 数值编码与归一化"]
        D3["3. Tokenization 与分组"]
        D4["4. 网络架构与特征交互"]
        D5["5. 时序与动力学建模"]
        D6["6. 预训练范式与目标"]
        D7["7. 微调与可塑性保持"]
        D8["8. 泛化与 LUM 迁移"]
    end

    subgraph G["分层目标与迁移终点"]
        G0["G0: 预训练稳定 > 随机初始化"]
        G2["G2/G3: 同输入单网胜强树 +0.004/+0.010"]
        G4["G4/G5: 范式跃迁 +0.020/+0.050"]
        LUM["LUM 生产回网 & 长期挑战 +0.200"]
    end

    S1 --> D3 & D5 & D6
    S2 --> D2 & D4
    S3 --> D1 & D4 & D6 & D8
    S4 --> D6 & D7
    S5 --> D5 & D6
    S6 --> D2 & D5 & D7 & D8

    D2 & D4 & D5 --> G2
    D6 & D7 --> G0
    G0 & G2 --> G4
    D1 & D8 & G4 --> LUM
```

---

## 一、近四年（2023–2026）跨领域前沿调研全景

本节系统梳理六个与用户行为周期面板高度相关的前沿领域，并交叉整合 [`AIResearch`](https://github.com/risogorrindo634-commits/AIResearch) 中十家大厂案例与电信行为预测专题的实证结论。所有论文与开源项目均经过核实并附可追溯来源。

### 1.1 时序基础模型（TSFM）与多变量时序建模

| 代表工作 | 年份/会议 | 核心机制与创新 | 开源/出处 | 对 panel-lab 的关键启示 |
| --- | --- | --- | --- | --- |
| **PatchTST** (Nie et al.) | ICLR 2023 | 子序列 Patching + 通道独立（CI）编码 + 掩码 Patch 重建 | [arXiv:2211.14730](https://arxiv.org/abs/2211.14730) | 通道独立可抑制宽表高噪声变量串扰，但用户行为面板跨列强语义耦合，适合与分组交互结合 |
| **iTransformer** (Liu et al.) | ICLR 2024 | 倒置维度：将每个变量的完整历史编码为单个 Token，注意力在变量轴而非时间轴计算 | [arXiv:2310.06625](https://arxiv.org/abs/2310.06625) | 启发「先逐列压时序轨迹、再跨列/跨组做注意力」的倒置结构，可规避宽表 `T×S` 二次注意力爆炸 |
| **TimeMixer / TimeMixer++** (Wang et al.) | ICLR 2024 / 2025 | 多尺度分解（趋势/季节）+ 自底向上与自顶向下多尺度混合（PDM/FMM） | [Time-Series-Library](https://github.com/thuml/Time-Series-Library) | 对标周/月面板的多尺度行为演化（1 周突降 vs 4 周慢性衰退） |
| **Moirai / Moirai-MoE / 2.0** (Woo et al.) | ICML 2024 / 2025 | Any-variate Attention（任意变量数展平 + 二维位置/变量偏置）+ 混合分布似然 / MoE 稀疏专业化 | [arXiv:2402.02592](https://arxiv.org/abs/2402.02592) | 其 Any-variate 机制与 panel-lab 跨表/变列宽通用迁移（05§2）天然契合 |
| **TimesFM 1.0 → 2.5 / 3.0** (Das et al.) | ICML 2024 – 2026 | Decoder-only Patch 自回归；输出 Patch 大于输入 Patch（单步预测多期），支持分位数输出 | [github.com/google-research/timesfm](https://github.com/google-research/timesfm) | **输出 Patch > 输入 Patch** 直接对应「给定过去单期状态、一次预测未来 4 期聚合/轨迹」，避免单步自回归漂移 |
| **Chronos / Chronos-2 / Chronos-3** (Ansari et al.) | TMLR 2024 / 2025 / Dec 2026 | Chronos-2 引入 **Group Attention** 统一支持多变量、协变量与跨序列上下文学习，输出多步分位数；Chronos-3 扩展长上下文与多模态条件 | [github.com/amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) · [arXiv:2610.41956](https://arxiv.org/html/2610.41956v1) | Chronos-2 的 Group Attention 提供了在多变量+协变量（历史标签/静态画像）间的统一交互范式 |
| **Toto 1.0 / Toto 2.0** (Cohen / Khwaja et al., Datadog) | 2025 / May 2026 | 面向高维可观测性指标（类比宽表行为指标）；2.0 放弃不稳定的混合参数分布，改用 **连续块掩码（Contiguous Patch Masking, CPM）+ 分位数头（Quantile Head）+ $\mu$P 超参迁移 + 合成非平稳先验** | [arXiv:2605.20119](https://arxiv.org/html/2605.20119v1) | **极高参考价值**：(1) 连续块掩码一次预测整段未来，消除自回归误差累积；(2) 分位数损失在零值密集与大尺度激活下比混合分布/高斯更稳定 |
| **TiRex** (Auer et al., NX-AI) | NeurIPS 2025 | 基于 **xLSTM** 的首个循环结构时序基础模型，将未来 Patch 视作缺失值而非自回归回填 | [Time-Series-Library](https://github.com/thuml/Time-Series-Library) | 证明现代门控循环架构（xLSTM/SSM）在短长混合跨度预测上具备极佳的状态跟踪与低显存优势 |
| **TTM (Tiny Time Mixers)** (Ekambaram et al.) | NeurIPS 2024 | 1M–36M 轻量化 MLP-Mixer 骨干 + 自适应分块 + 外生变量微调混合器 | [arXiv:2401.03955](https://arxiv.org/abs/2401.03955) | 证明轻量紧凑结构（非盲目堆深）在中等规模时序迁移上可反超百兆级 Transformer |
| **TimeXer** (Wang et al.) | NeurIPS 2024 | 内生序列 Patch 自注意力 + 外生协变量跨变量交叉注意力 | [Time-Series-Library](https://github.com/thuml/Time-Series-Library) | 启发将「核心行为总量列（内生主指标）」与「辅助画像/反馈列（外生协变量）」解耦建模 |

### 1.2 表格深度学习与表格基础模型（Breaking GBDT 的核心突破）

| 代表工作 | 年份/会议 | 核心机制与创新 | 开源/出处 | 对 panel-lab 的关键启示 |
| --- | --- | --- | --- | --- |
| **PLE & Periodic Embeddings** (Gorishniy et al.) | NeurIPS 2022 | 分段线性编码（PLE）与周期性傅里叶嵌入（PLR），赋予 MLP/Transformer 捕捉阈值突变与高频非平滑函数的能力 | [arXiv:2203.05556](https://arxiv.org/abs/2203.05556) | panel-lab 已采用 PLE，但**尚未验证 PLR（Periodic + Linear + ReLU）与 PLE 的混合**，且未解耦稀疏零值尖峰 |
| **TabM** (Gorishniy et al., Yandex) | ICLR 2025 | 基于 BatchEnsemble 思想的**参数高效隐式集成**：单网共享主干权重 $W$，通过 $k$ 组秩-1 乘性适配器 $r_i \odot (W(s_i \odot x))$ 在一次前向内产出 $k$ 个子预测并联合训练、推理取均值 | [arXiv:2410.24210](https://arxiv.org/abs/2410.24210) | **突破强树的最直接纯单网武器！** 严格满足 `04§2` 纯单网口径（单权重文件、端到端单次训练），直接补齐单网相对 GBDT 缺失的「多树隐式方差缩减与多梯度集成」 |
| **RealMLP** (Holzmüller et al.) | NeurIPS 2024 | 融合可学习特征缩放、数值嵌入、参数化激活、鲁棒预处理与特定初始化/调度的现代强 MLP 套件 | [arXiv:2407.04491](https://arxiv.org/abs/2407.04491) | 证明在表格任务中，数值预处理、缩放层与优化细节的组合收益远大于盲目加深注意力层 |
| **ModernNCA** (Ye et al.) | ICLR 2025 | 深度邻域成分分析：在学习到的潜空间中基于可微 $k$-NN 聚合邻域标签与嵌入，单模超越传统深度表格模型并逼近 GBDT | [arXiv:2407.03257](https://arxiv.org/abs/2407.03257) | 启示「训练库相似用户/相似历史片段的可微原型检索」（与 `doc/pwm/analog.md` 思路呼应，但需严格满足无泄漏和 LUM 推理内存约束） |
| **TabPFN v2 / 2.5 / 3** (Hollmann et al.) | *Nature* 2025 – 2026 | 在合成结构因果模型（SCM）先验上预训练双轴（行×列）注意力 Transformer，以 In-Context Learning（ICL）免梯度推理；2.5/3 扩展至更大规模与更宽特征 | [TabPFN-2.5](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_2_5_tech_report.pdf) · [TabPFN-3](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_3_model_report.pdf) | 揭示了**跨用户行间注意力（Row-wise / Cross-user Attention）**与**合成先验预训练**的巨大潜力；但 `AIResearch` 与 TabReD 同样指出 TFM 在时间切分大表上优势收窄，需改造成轻量原型交叉注意力 |
| **TabICL / TabICLv2** (Qu et al.) | ICML 2025 / Feb 2026 | 两阶段解耦架构：列-值交互先将每行压成固定维表征，再做行间 ICL 注意力，扩展到 50 万+ 样本 | [arXiv:2502.05564](https://arxiv.org/abs/2502.05564) | 其「先列交互压行表征、再跨样本上下文对比」可启发**批次内/记忆库群体参照校准**（抵抗跨期群体分布漂移） |
| **TabReD & TabArena** (Rubachev / Erickson et al.) | ICLR 2025 / NeurIPS 2025 | 工业级时间切分表格基准（TabReD）与持续更新排行榜（TabArena）：证实时间外切分下 GBDT、TabM、RealMLP 与 TabPFN/TabICL 构成第一梯队，而传统 FT-Transformer 普遍落后 | [arXiv:2506.16791](https://arxiv.org/abs/2506.16791) | 警示 panel-lab：**标准 Token-level Attention 在工业时间切分宽表上并非天然优于现代 MLP/Mixer+隐式集成** |

### 1.3 工业界大规模用户行为建模、事件序列与 LUM 生态（含 `AIResearch` 交叉实证）

| 代表工作 | 年份/机构 | 核心机制与创新 | 开源/出处 | 对 panel-lab 的关键启示 |
| --- | --- | --- | --- | --- |
| **NuFormer 1.0 → 2.0 / 2.1** (Braithwaite et al., Nubank) | 2025 – Dec 2026 | 面向亿级金融用户的行为序列基础模型；**1.0** 联合微调因果 Transformer + DCNv2（`AIResearch` 记录其关键反例：**加入低价值数据源挤占上下文反而掉分**）；**2.0** 升级为 **3:1 交替 Gated DeltaNet 线性注意力 + Full Attention**，任务 Prompt 联合训练 $\alpha\mathcal{L}_{\text{token}}+\beta\mathcal{L}_{\text{task}}$ + 后期融合 + 硬件感知蒸馏，相对强表格基线取得 **+0.65 至 +4.36 AUC 百分点（+0.0065 ~ +0.0436）** 累计增益 | [arXiv:2507.23267](https://arxiv.org/html/2507.23267v3) · [arXiv:2612.30145](https://arxiv.org/html/2612.30145v1) | **与 panel-lab 最接近的工业标杆！** 验证了：(1) 混合线性+全注意力兼顾状态跟踪与长程召回；(2) 低信噪比输入会稀释注意力上下文；(3) 真实超越强树需依靠高信息密度序列与长期上下文 |
| **Huawei GTS-LUM** (`AIResearch` 电信专题重点) | Apr 2025 (华为 GTS) | 电信领域唯一公开量化指标的「大用户模型」，运行于 **200×Ascend 910B2 (64GB)**：Node2Vec 行为共现图 + TableGPT2 + 15 分钟时间片/周期语义标签 + Q-Former 映射至 TinyLlama-1.1B；OTT 推荐 R@5 达 4.94%（HLLM-1B 3.89%、HSTU-1B 2.09%），**去掉时间戳 R@5 腰斩至 2.02%**（但缺流失/降档与强 GBDT 对照） | [arXiv:2504.06511](https://arxiv.org/html/2504.06511v1) | 极强验证了**精细时间片与周期语义位置**在运营商/周期用户行为中的核心价值；同时凸显 `panel-lab` 在严格强树双对照与流失/衰减通用评测上的独特空白价值 |
| **TAPES** | Nov 2026 | 针对交易/行为事件序列的**任务对齐联合预测预训练**：Stage 1 在「字段 × 算子（未来值域、相邻变化、偏离历史基准）」结构化目标空间中筛选与下游效用对齐的目标集；Stage 2 通过**共享潜变量联合预测**建模目标共现依赖 | [arXiv:2611.04747](https://arxiv.org/html/2611.04747v1) | **直击 NEXT 负迁移命门！** 指出盲目预测所有原始字段的边际分布无法对齐下游分类任务，必须显式引入「变化量、偏离基准」算子并建模多目标联合相关性 |
| **How Much Do FMs Add to GBDT on Event Sequences?** | Nov 2026 | 严格配对、控制标签预算的基准研究：对比历史聚合 LightGBM 与预训练序列模型。发现**冻结 SSL 嵌入极少胜过强树**，端到端微调单网仅在 10/21 场景胜过强树，且**当表格统计丰富且标签充足时，序列模型增益显著收窄至 +0.007~+0.008** | [arXiv:2611.18914](https://arxiv.org/abs/2611.18914) | 为 panel-lab 提供了极为清醒的定量参照系：在富表格聚合+高标签量下，纯架构微调的天花板就是千分位至百分位，需从数据规模、事件粒度与任务对齐预训练破局 |
| **PinnerFormer** (`AIResearch` 未来窗口共识) | KDD 2022 (Pinterest) | 放弃预测下一动作，改为 **Dense All-Action Loss 预测未来 28 天全部正向行为**；从实时推理退到「每窗口批推理一次」时，召回仅降 8.3%（而 SASRec 式单步预测暴降 13.9%） | [PinnerFormer PDF](https://ai.stanford.edu/~jure/pubs/pinnerformer-kdd22.pdf) | **深刻解释为何单步预测（V1/V2）难以迁移到 4 周衰减任务**：未来多期窗口目标产出的表征天然具备**跨期抗过时性（Staleness Robustness）** |
| **LAIN / LLaTTE / 蚂蚁 Densing Law / Meta SUM** (`AIResearch` 失败模式与 Scaling 边界) | 2024 – 2026 | **LAIN** (`arXiv:2601.19142`)：长序列伤害短序列用户（占 57% 人群、仅占 14.3% 样本），加入**长度条件化**后短序列 AUC +1.08%；**LLaTTE** (`arXiv:2601.20083`) 与 **蚂蚁 Densing Law** (`arXiv:2608.23392`)：缺少语义特征时 1→4 层无收益、60 天/3000 万用户/2 亿参数后迅速饱和；**Meta SUM** (`arXiv:2311.09544`)：两次重训快照余弦相似度仅 0.87，嵌入平均恢复至 0.97 | [arXiv:2601.19142](https://arxiv.org/abs/2601.19142) · [arXiv:2601.20083](https://arxiv.org/abs/2601.20083) · [arXiv:2608.23392](https://arxiv.org/abs/2608.23392) · [arXiv:2311.09544](https://arxiv.org/abs/2311.09544) | 1）直接指导 panel-lab 为缺席周多的短历史用户加入**有效历史长度条件化**；2）印证「缺语义/信息密度时堆深必然饱和」；3）警示跨窗重训时的表征漂移 |
| **Alibaba LUM & FAT** | WSDM 2026 / Nov 2025 | **LUM** 采用「Pre-train（自回归行为推理）→ Post-train → Downstream」三阶段范式，以高信息量目标打破 1-bit 标签的 Scaling 瓶颈（生产 0.3B 参数线上 CTR +2.9%）；**FAT** 设计硬件友好、结构化表达的稠密表格-序列 Transformer（MFU > 20%） | [arXiv:2502.08309](https://arxiv.org/abs/2502.08309) · [arXiv:2511.12081](https://arxiv.org/abs/2511.12081) | 启示预训练目标的**信息密度**（bits per sample）决定模型能否 Scale Deep；同时强调面向 NPU/GPU 的算术强度与规整张量设计 |
| **Meta HSTU & ULTRA-HSTU** (Zhai et al.) | ICML 2024 / Feb 2026 | 重构推荐为生成式序列转导；用逐点门控 SiLU 聚合替代 Softmax 注意力，把慢变属性压缩为「变化事件 Token」；2026 年 ULTRA-HSTU 通过软硬件协同将训练效率提 5× | [arXiv:2402.17152](https://arxiv.org/abs/2402.17152) · [arXiv:2602.16986](https://arxiv.org/abs/2602.16986) | **无 Softmax 逐点门控注意力（SiLU Pointwise Attention）** 保留「行为强度绝对量级」；慢变属性转「变化 Token」适合双流事件建模 |
| **ByteDance RankMixer & OneTrans** | Jul / Oct 2025 | **RankMixer**：语义分组 Tokenizer + 多头硬件友好 Token-Mixing + Token-Specific FFN（MFU 从 4.5% 提至 45%）；**OneTrans**：用单一统一因果 Transformer 同时完成特征交叉与行为序列建模 | [arXiv:2507.15551](https://arxiv.org/abs/2507.15551) · [arXiv:2510.26104](https://arxiv.org/abs/2510.26104) | **Token-Specific FFN** 直接解决宽表异质字段组互相干扰的问题，且对昇腾矩阵运算极其友好 |
| **Netflix RecFM / Pinterest PinRec / Kuaishou OneRec / 腾讯时间衰减** | 2025 – 2026 | Netflix 推进跨表面基础模型与多 token 预测（按交互重要性加权）；PinRec 提出 **Outcome-Conditioned Generation**；OneRec/V2 实现 94% 算力节省；腾讯 (`arXiv:2510.21714`) 证明**时间衰减在真实时间间隔 $\Delta t$ 上比相对位置更强**（线上 pCVR +0.79%） | [Netflix TechBlog](https://netflixtechblog.com/foundation-model-for-personalized-recommendation-1a0bd8e02d39) · [arXiv:2504.10507](https://arxiv.org/abs/2504.10507) · [arXiv:2502.18965](https://arxiv.org/abs/2502.18965) · [arXiv:2510.21714](https://arxiv.org/abs/2510.21714) | `AIResearch` 十家大厂收敛规律：**「生成式学表示、判别式做决策」**；时间间隔优先于位置索引 |
| **CoLES / MLEM / EBES** (Babaev / Moskvoretskii / Osin et al.) | SIGMOD 2022 – 2025 | **CoLES**：同一用户不同子序列构成正样本对比学习；**MLEM**：融合生成与对比表征；**EBES**（2025）基准揭示 CoLES 强于静态画像（$R^2>0.8$），但弱于时序动态演变（$R^2\approx 0.33$） | [arXiv:2603.15713](https://arxiv.org/html/2603.15713v1) · [arXiv:2611.04747](https://arxiv.org/html/2611.04747v1) | 警示纯对比学习（用户身份不变性）会丢弃「近期行为衰减趋势」，因此用户衰减预测必须融合**时间敏感的预测性目标** |

### 1.4 自监督学习（SSL）与非坍塌潜空间表征

| 代表工作 | 年份/会议 | 核心机制与创新 | 开源/出处 | 对 panel-lab 的关键启示 |
| --- | --- | --- | --- | --- |
| **LeJEPA & SIGReg** (Balestriero & LeCun) | Nov 2025 | 提出 **Sketched Isotropic Gaussian Regularization（SIGReg）**，通过随机一维投影匹配各向同性高斯边际分布，无需 EMA、Stop-Gradient 或负样本即可理论保证 JEPA 不坍塌；后续研究证明各向同性高斯表征在**非平稳漂移目标**下具有有界跟踪误差 | [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) · [arXiv:2602.19373](https://arxiv.org/html/2602.19373v1) | **颠覆性的潜空间防坍塌工具！** 实现极简（仅随机投影+特征函数/矩匹配损失，完全纯张量、昇腾友好），让 panel-lab 可以低风险落地**潜空间多期世界模型**，彻底告别 5.69M 维的观测空间重建头 |
| **T-JEPA（Tabular）** (Thimonier et al.) | ICLR 2025 | 面向表格数据的无增强 JEPA：在同一行内从一组特征的潜表征预测另一组被遮蔽特征的潜表征，引入 Regularization Tokens，帮助深度网络追平/超越 GBDT | [arXiv:2410.05016](https://arxiv.org/abs/2410.05016) | 避免设计脆弱的表格数据增强，同时迫使编码器自动识别对全局结构最核心的特征组（解决 346 列噪声稀释） |
| **TS-JEPA / MTS-JEPA / Temporal T-JEPA** | 2025 – Oct 2026 | 在潜空间预测未来多分辨率（MTS-JEPA）或**连续时间间隔条件化（$\Delta t$-conditioned）**的状态转移；将稀疏不规则采样间隔本身转化为显式监督 | [arXiv:2602.04643](https://arxiv.org/html/2602.04643v1) · [arXiv:2610.05731](https://arxiv.org/html/2610.05731v1) | 与 panel-lab 存在缺席周的物理时间轴高度契合：可构造「给定当前状态 $S_t$ 与物理间隔 $\Delta t$，在潜空间预测 $S_{t+\Delta t}$ 及未来 4 期汇总潜态」 |
| **When Does SSL Transfer to Time-Series Tasks?** (Major et al.) | May / Sep 2026 | 等参数/等数据预算下系统评测 5 大 SSL 范式（重建、NTP/扩散、蒸馏、对比、JEPA/LeJEPA）。核心发现：(1) 异常检测与分类微调显著受益，**预测类任务常零收益或负迁移**；(2) **LeJEPA 在线性探针下表现最优**；(3) 线性探针不完全预测全量微调排名；(4) 堆叠深度降低预测精度 | [arXiv:2605.19462](https://arxiv.org/abs/2605.19462) | 解释了为什么 NEXT 的 NTP+MAE 预训练难以迁移到未来预测类二分类，同时指出 **LeJEPA + 浅中层强表征骨干** 才是时序 SSL 正迁移的高概率路线 |
| **TimeMAE / TimeDART** | 2024 – 2026 | **TimeMAE**：解耦可见与掩码编码器，消除主编码器中的人工 `[MASK]` 分布偏移；**TimeDART**：因果 Transformer 捕捉全局趋势 + 去噪扩散捕捉局部细粒度变化 | [arXiv:2303.00320](https://arxiv.org/html/2303.00320v4) · [arXiv:2410.05711](https://arxiv.org/pdf/2410.05711) | TimeMAE 的**解耦编码器（主干不输入 `[MASK]` token，由轻量预测器在潜空间还原被遮蔽期）**可直接消除 NEXT 预训练与微调的输入分布鸿沟 |

### 1.5 世界模型与分布/价值学习

| 代表工作 | 年份/会议 | 核心机制与创新 | 开源/出处 | 对 panel-lab 的关键启示 |
| --- | --- | --- | --- | --- |
| **LeWorldModel (LeWM)** (Maes et al.) | Mar 2026 | 端到端联合嵌入预测世界模型（JEPA + SIGReg），用紧凑自回归潜预测器稳定学习物理动力学，无需像素/原始观测解码器 | [arXiv:2603.19312](https://arxiv.org/html/2603.19312v2) | 为 `panel-lab` 的 PWM（Panel World Model）路线提供了完整的现代蓝图：**Decoder-free 潜态动力学 + SIGReg** |
| **TD-MPC2 / DreamerV3** (Hansen / Hafner et al.) | ICLR 2024 / *Nature* 2025 | **TD-MPC2**：无解码器隐式世界模型，结合潜态转移预测与任务价值预测；**DreamerV3**：使用 **Symlog 变换 + Two-hot 分布损失** 解决跨数量级目标尺度难题 | [arXiv:2310.16828](https://arxiv.org/abs/2310.16828) · [arXiv:2301.04104](https://arxiv.org/abs/2301.04104) | **Symlog + Two-hot / Quantile 损失** 对跨量级用户计数（0 次 vs 5,000 次）具有天然尺度不变性，且输出头远轻于 346×32 分类表 |
| **HL-Gauss ("Stop Regressing")** (Farebrother et al.) | ICML 2024 | 证明用高斯平滑直方图交叉熵（HL-Gauss）替代 MSE 回归可显著改善深层网络的可扩展性与梯度平滑度；但依赖**静态支撑区间**与合适的 $\sigma$ | [arXiv:2403.03950](https://arxiv.org/abs/2403.03950) | NEXT 已引入 HL-Gauss，但将其施加于 346 列等权单步秩预测导致梯度被低价值列淹没；**应改用于少量高价值多尺度聚合目标（如未来 4 周总活跃比、未来留存/回访天数分布）** |

### 1.6 非平稳建模、生存分析与迁移优化理论

| 代表工作 | 年份/会议 | 核心机制与创新 | 开源/出处 | 对 panel-lab 的关键启示 |
| --- | --- | --- | --- | --- |
| **Loss of Plasticity** (Dohare et al. / Lyle et al.) | *Nature* 2024 / 2025 | 持续或两阶段训练会导致**可塑性丧失**（表征有效秩坍塌、死神经元增加、权重范数膨胀、梯度变小），使得预训练模型在新任务上反而不如从零初始化；**Shrink-and-Perturb**、**L2-Init**、**持续反向传播/权重衰减**可有效缓解 | [PMC11338828](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/) · [arXiv:2402.18762](https://arxiv.org/html/2402.18762v1) | 为 NEXT 的 `NI < NR` 负迁移提供了直接的优化动力学解释，并导出极低成本的干预手段（微调前 **Shrink-and-Perturb** 或 **L2-Init 正则**） |
| **Local Redundancy** (Cheng et al.) | ICML 2026 | 基于通用压缩理论提出「局部冗余度」作为可塑性信息论度量，证明合成记忆任务的期望梯度平方范数是其高效下界，可在预训练验证损失平台期精准筛选**最具下游迁移潜力的 Checkpoint** | [arXiv:2607.13432](https://arxiv.org/html/2607.13432) | 可作为无标签预训练阶段的**在线诊断探针**（替代不可靠的预训练重建损失），在不看下游标签的前提下检测预训练是否已发生表征锁死 |
| **LP-FT** (Kumar et al.) | ICLR 2022 | 理论证明直接全量微调会因随机分类头的大梯度破坏预训练特征（Feature Distortion），而先线性探测（LP）再全量微调（FT）能显著改善分布外（OOD）泛化 | [arXiv:2202.10054](https://arxiv.org/abs/2202.10054) | NEXT 虽然设置了 1 轮冻结（类 LP），但随后解冻仍沿用极低 `lr=1e-4`，既没给足随机头收敛步数，又限制了解冻后的有效重塑 |
| **RevIN / SAN / Dish-TS** | ICLR 2022 / NeurIPS 2023 | 实例级可逆归一化（RevIN）与切片级自适应归一化（SAN），将序列局部统计量（均值/标准差）从动态形状中剥离，分别预测统计量演变与归一化波形 | [IEEE TKDE Survey 2026](https://www.computer.org/csdl/journal/tk/2026/12/11732182/2krXwOkagDu) | 对用户面板极有启发：将每个用户 12 周历史的**「绝对水平（个人均值/近期水平）」与「相对轨迹（去均值归一化曲线）」显式分轨编码**，既保留绝对阈值信息（解决 Non-stationary 抹平风险），又让 Transformer 专注学衰减形态 |
| **DeepHit / 离散时间生存分析** | AAAI 2018 – ETH 2026 | 将用户回访/流失/静默建模为离散时间风险率（Hazard PMF）与右删失生存概率，搭配排序一致性惩罚 | [ETH Digital Health 2026](https://www.research-collection.ethz.ch/server/api/core/bitstreams/2b004b1f-7a7c-4604-ad32-647805bdfb4d/content) | 将「何时回访 / 未来四周逐周存活与活跃衰减曲线」作为自监督/辅助动力学目标，比二值标签提供密集得多的梯度信号 |

---

## 二、全局算法科研地图（八大核心维度全景矩阵）

以下按用户行为时序预训练的全链路拆解为八大维度，列出所有主要技术路线、优缺点、创新空间以及与 `panel-lab` 契约（纯单网 `04§2`、通用迁移 `05§1–2`、昇腾友好）的兼容度。

### 维度 1：数据表示与输入范式

| 技术路线 | 代表工作 | 核心思想 | 优势 | 缺点/局限 | 创新空间 | LUM 通用性 |
| --- | --- | --- | --- | --- | --- | --- |
| **A. 固定周期聚合宽表**（当前主线） | M4 / PWM / NEXT | 将用户历史整理为 `[B, T, F]` 周期面板（如 12 周×346 列，目标域 26 周×700 列） | 协议统一、脱敏友好、推理极快、跨周月易对齐 | 人工聚合损失事件级时序顺序与会话爆发结构；给同输入 GBDT 制造天然主场 | 引入**内生/外生特征语义分层**与**个人基准+相对轨迹双轨表示** | ★★★★★（原生支持） |
| **B. 周期状态 + 原始/稀疏事件双流分治** | NuFormer 2.0, Alibaba LUM, HSTU, TransAct V2, `AIResearch` 电信双流 | 借鉴 `AIResearch` 分流原则：**一条稠密周期用量流 + 一条稀疏关键突变/账户事件流**（慢变属性压缩为变化事件 Token），防止稀有关键事件被海量高频记录淹没 | 打破聚合信息上界；避免低价值高频事件挤占上下文（nuFormer 反例）；构建对 GBDT 的结构非对称优势 | 数据管道与显存开销大；需严格核验事件时间因果边界与同输入树口径 | **最值得探索的长期跃迁方向**：用「周期用量流 + 稀疏关键事件/突变流」双轨补足周表盲区 | ★★★☆☆（条件可迁移，需事件视图协议） |
| **C. 连续时间/不规则事件点过程** | ContiFormer, Temporal T-JEPA, Neural Hawkes | 将缺席与间隔 $\Delta t$ 作为连续时间核函数输入，而非离散补零网格 | 精确刻画沉睡、回流、爆发间隔的连续动力学 | 算子实现复杂（ODE/连续核在昇腾上效率低）；纯周面板时间步短（12–26 步）收益有限 | 离散物理期距上融入**连续化衰减核 / 间隔调制门控**，兼顾表达力与 NPU 效率 | ★★★★☆（仅需时间戳/缺席位） |
| **D. 跨用户/群体上下文检索增强** | TabPFN v2, TabICL, ModernNCA, External Context (2026) | 推理时参考同锚点/训练库中的相似用户原型或群体分布统计向量 | 强抗跨期日历偏移与分布漂移（06§6#4）；提升小样本泛化 | 原始全表交叉注意力成本高；需严防训练/验证/跨期人群泄漏 | **轻量可学习原型银行（Prototype Bank）或锚点内无标签群体上下文 Token**（训练期仅用合法历史特征计算） | ★★★★☆（需登记拟合状态） |

### 维度 2：数值编码与非平稳归一化

| 技术路线 | 代表工作 | 核心思想 | 优势 | 缺点/局限 | 创新空间 | LUM 通用性 |
| --- | --- | --- | --- | --- | --- | --- |
| **A. 位置 Z-score + 分位点 PLE**（当前主线） | Gorishniy (2022), M4 / NEXT | 按训练人群分位点构造 $K$ 段线性斜坡，再按列线性投影 | 保留标签阈值附近的局部非线性分辨率；离群值天然截断 | 1）零膨胀列（如 98% 为零）导致分位箱大量塌缩浪费；2）跨期/人群偏移时冻结统计量掉分（06§4#1） | 见下述 B/C/D 融合路线 | ★★★★★ |
| **B. PLR 周期性嵌入 + PLE 混合** | Gorishniy (2022), RealMLP (2024), TabM (2025) | $\text{PLR}(x)=\text{ReLU}(W[\sin(2\pi c x), \cos(2\pi c x)])$ 可学习频率正弦编码，擅长平滑+高频局部响应 | 在 TabArena/TabReD 上屡次成为单模超越 GBDT 的关键标配，无需离散分位边界 | 极端离群值敏感，需先经过鲁棒缩放（如 Symlog 或 Quantile-Normal） | **Symlog + PLR 与 PLE 双支路融合**，兼具平滑高频表达与分位单调性 | ★★★★★ |
| **C. 零膨胀解耦编码（Zero-Inflated / Hurdle Gate）** | DreamerV3 Symlog, Customer LTV Hurdle (2019), `agenda.md` | 将每个数值格显式拆分为「是否非零指示位 $I(x>0)$ + 非零条件下的分位/Symlog 值」，并与「整期缺席位」严格三态分离 | 彻底解决 98% 零值列分箱塌缩问题；区分「合法零行为」与「微弱非零行为」与「缺席」 | 略增输入张量宽度，需验证在密集列上的边际收益 | **非零条件分位箱（Conditional Quantile PLE）+ 显式非零门控**：只在 $x>0$ 的观测上划 16/32 箱！ | ★★★★★ |
| **D. 个人基准-相对轨迹双轨自适应归一化** | RevIN, SAN (NeurIPS 2023), Non-stationary Transformer | 对每个用户沿可见历史前缀动态计算因果均值 $\mu_{u,t}$ 与尺度 $\sigma_{u,t}$，将原始绝对值通道与去平稳相对变化通道并轨送入网络 | 既避免人群/锚点日历偏移导致统计量失效，又不丢失绝对活跃水平（如 $H \ge 20$ 阈值） | `yambda-19` 的简单缩放 R 曾失败，说明仅做手工缩放会扭曲幅度信息 | **因果 SAN + 残差门控**：保留原始绝对编码主路，让网络自主门控融合「相对个人历史前缀的 Z-score/比值」 | ★★★★★ |

### 维度 3：Tokenization 与特征组织

| 技术路线 | 代表工作 | 核心思想 | 优势 | 缺点/局限 | 创新空间 | LUM 通用性 |
| --- | --- | --- | --- | --- | --- | --- |
| **A. 语义分组线性压缩**（当前 PWM/NEXT） | NEXT, RankMixer | 346 列按语义组切分为 $\le 24$ 组，每组内部线性投影为 1 个 $D$ 维 Token + 1 个 `STATE` Token | 序列长度从 $T \cdot F$ 降至 $T \cdot (G+1)$，控显存且保留语义结构 | 最大组仍含几十至上百列，单一线性层易稀释关键核心列（06§2#3）；组划分强依赖人工元数据 | 引入**组内特征显著性门控**或**自动相关性聚类分组**，减少对人工语义组标注的依赖 | ★★★★★ |
| **B. 逐列独立 Token + 低秩/稀疏交互** | FT-Transformer, TabPFN v2, `yambda-21` ZL | 每列独立嵌入保留方向；用线性复杂度/分组交叉注意力聚合 | 信息零提前压缩，保留每列细微阈值信号（`yambda-21` ZL 已在九窗上 3/3 种子胜 E/J！） | 700 列 × 26 周 = 18,200 格，全注意力内存爆炸 | **逐列直投残差 + 动态 Top-K / Latent Query 瓶颈注意力（Perceiver-style）**：让少量可学习 Latent Tokens 跨 700 列读取，复杂度线性于 $F$！ | ★★★★★ |
| **C. 多尺度 Temporal Patching** | PatchTST, TimesFM, Toto 2.0, TimeMAE | 将相邻 2 周、4 周拼为 Patch Token，显式表征「近期 4 周 vs 前 4 周」块级语义 | 直接对齐下游 4 周窗口任务尺度；减少时间步数、压制单周噪声 | 短序列（12 周）切大 Patch 后步数过少（仅 3 步） | **重叠滑动多尺度 Patch（1 周 + 2 周 + 4 周并行 Token）**，严格左对齐因果掩码 | ★★★★★ |
| **D. 倒置变量轴 Tokenization** | iTransformer (ICLR 2024) | 将每一列（或语义组）的整个 12 周轨迹先压缩为一个变量 Token，再做跨变量注意力 | 天然捕获「每列自身完整时间演变曲线（斜率、断崖、周期）」后再跨列融合 | 若用于逐期自回归预训练需做因果前缀倒置改造 | **因果前缀倒置编码**：在每个锚点/子窗口上，先对每列做多尺度时间卷积/SSM 提取轨迹特征，再做变量间交互 | ★★★★★ |

### 维度 4：网络架构与特征交互

| 技术路线 | 代表工作 | 核心思想 | 优势 | 缺点/局限 | 创新空间 | LUM 通用性 |
| --- | --- | --- | --- | --- | --- | --- |
| **A. 块因果 / 分解式标准 Transformer**（当前 NEXT） | NEXT (`block`/`factored`), Moirai | 6 层 8 头 RMSNorm + SwiGLU + 相对期距偏置 | 通用表达强、易扩展预训练 | 6 层在单窗监督下过拟合/欠优化并存（`NJ < E/J`）；Softmax 注意力归一掉活跃频次绝对幅度 | 升级为下述混合/门控/隐式集成架构 | ★★★★★ |
| **B. 参数高效隐式集成单网（TabM-Panel）** | **TabM** (ICLR 2025), BatchEnsemble | 在单一端到端网络中，对线性层/FFN/预测头施加 $K$ 组（如 $K=8$–$32$）秩-1 乘性缩放向量，一次前向输出 $K$ 个子预测、训练独立算损失、推理取均值 | **极强抗过拟合与方差缩减能力**，在工业时间切分宽表上是目前最稳击败 GBDT 的单网结构；完全符合 `04§2` 纯单网契约 | 激活显存随 $K$ 线性增长，但仅施加在顶层 MLP/交互层或共享前段骨干时开销极低 | **将 TabM 范式嫁接到时序 Transformer 顶层与交互层（Panel-TabM）**：底层共享时序特征，中上层与读出头做 $K$-way BatchEnsemble，直攻 G2/G3！ | ★★★★★ |
| **C. 无 Softmax 逐点门控注意力（HSTU 范式）** | **HSTU** (Meta, ICML 2024) | 用 $\text{SiLU}(QK^\top + B_{\Delta t}) V / N$ 替代 Softmax，搭配输出门控 $U \odot \text{LN}(\text{Attn})$ | **保留行为频次与激活强度绝对信息**（不像 Softmax 强制和为 1）；在非平稳行为序列上显著优于标准注意力 | 需谨慎控制归一化尺度防止深层梯度爆炸 | 在周期面板中验证 **SiLU 门控注意力 vs Softmax 注意力**，尤其适合区分「高活跃平稳」与「低活跃衰减」 | ★★★★★ |
| **D. 混合线性注意力 + 全注意力（Hybrid SSM/DeltaNet）** | **NuFormer 2.0** (Dec 2026), Gated DeltaNet, TiRex (xLSTM) | 交替堆叠门控增量状态更新层（Gated DeltaNet / xLSTM）与全局全注意力层（如 3:1 或 2:1） | 线性层天然维护**递归衰减/累积状态**（非常适合行为惯性与衰减动力学），全注意力层负责精准跨期跳查 | 12 周短序列的吞吐优势不如长序列显著，但**状态归纳偏置优势在 12–64 期同样成立** | 在周/月面板与未来长事件流上构建 **DeltaNet-Transformer 混合用户状态骨干** | ★★★★☆（纯张量可实现，需测昇腾算子） |
| **E. 语义异质 Token-Specific FFN / OneTrans 统一交互** | **RankMixer** (2025), **OneTrans** (2025), **FAT** (2025) | 不同语义组 Token 使用各自的 FFN（或低秩分组专家）而非全共享 FFN；在统一 Transformer 内同步完成跨特征交叉与跨期时序交互 | 避免异质语义组（如活跃量 vs 间隔 vs 反馈）在共享 FFN 中互相挤压；极高 NPU/GPU 矩阵利用率（MFU） | 参数量随组数线性增加，需配适度正则 | **Group-Specific SwiGLU / LoRA-FFN**：共享主干 FFN + 每语义组独立低秩增量，在参数可控下解决异质字段干扰 | ★★★★★ |

### 维度 5：时序建模与行为动力学

| 技术路线 | 代表工作 | 核心思想 | 优势 | 缺点/局限 | 创新空间 | LUM 通用性 |
| --- | --- | --- | --- | --- | --- | --- |
| **A. 相对期距偏置 + 因果自注意力**（当前 NEXT） | NEXT, Transformer-XL, 腾讯 (`arXiv:2510.21714`) | 为物理期距 $\Delta t \in [0, 63]$ 学习可训练注意力偏置（腾讯实证时间衰减在 $\Delta t$ 上强于相对位置） | 简单、严格保持物理时间、缺席不压缩 | 缺乏显式多尺度衰减先验与连续时间变化率建模 | 结合多尺度指数衰减偏置（如 ALiBi 多头差异化遗忘率） | ★★★★★ |
| **B. 多尺度趋势-残差显式分解与对比** | TimeMixer (2024), Differential Transformer (2024) | 显式分离长期基线（如 8–12 周慢态）与近期突变（1–4 周快态），在潜空间或注意力层做结构化差分 | 直接匹配用户活跃衰退的物理机制（基线 vs 近期跌落） | `yambda-07/13` 早期手工双速/差分未稳定胜出，说明**硬编码固定切分不如可学习多尺度核** | **多头可学习衰减率门控（Learned Multi-Scale Exponential Decay）**：不同头自动学习 1 周、4 周、12 周半衰期 | ★★★★★ |
| **C. 离散生存风险（Hazard）与等待时间动力学** | DeepHit, SurvFormer, ETH 2026 | 将行为中断、沉默、回访建模为逐期条件风险率 $h(t|S)$ 与右删失似然 | 物理语义最贴近用户流失/衰减本质；统一处理「完全沉默」与「活跃减半」两类混杂机制（呼应 `agenda.md`） | 需要明确的可观测在场/回访覆盖证明 | 作为**通用自监督/辅助动力学头**（预测未来 1..H 期逐期在场风险与活跃档位迁移概率） | ★★★★☆（需确认周覆盖完整性） |
| **D. 周期日历节律 + 有效历史长度条件化** | `06§6#4`, **LAIN** (`arXiv:2601.19142`), **GTS-LUM** (`arXiv:2504.06511`) | 1）用合法周期相位（月初/月末）调制基线；2）借鉴 **LAIN** 显式注入用户「有效在场周数 / 缺失密度」条件调制（FiLM/Scale-Shift） | 缓解跨期日历波动；**防止长历史高活用户主导梯度而伤害缺席周多的短历史/低活用户**（LAIN 离线 +1.08% AUC） | 绝对日期对抗训练曾暴跌（`domain5` −0.060），必须用条件化而非对抗抹除 | **有效历史长度 FiLM 条件化 + 可逆周期相位调制**：极低成本、完全通用 | ★★★★★ |

### 维度 6：预训练范式与自监督目标（突破 G0 的核心战场）

| 技术路线 | 代表工作 | 核心思想 | 优势 | 缺点/局限 | 创新空间 | LUM 通用性 |
| --- | --- | --- | --- | --- | --- | --- |
| **A. 单步全表分布预测 + 单元掩码重建**（当前 NEXT） | NEXT (`V1+0.5V2+0.5C`), TabBERT | 用 HL-Gauss 预测未来 1–2 期全部 346 列分位分布 + 15% 随机单元重建 | 监督信号密集、通用无需任务先验 | **已被实证引发稳定负迁移（`NI < NR`）**：尺度错位、宽组噪声主导、同周衍生列捷径、5.69M 重建头锁死表征 | 须进行根本性重构，而非小修小补 | ★★★★★ |
| **B. 潜空间世界模型（JEPA + SIGReg）** | **LeJEPA** (Nov 2025), **LeWorldModel** (Mar 2026), **T-JEPA** (2025), **MTS-JEPA** (Feb 2026) | 彻底抛弃观测空间逐列解码！用轻量预测器在潜空间预测未来多尺度目标状态 $z_{t+1..t+4}$ 及跨组遮蔽潜态，配合 **SIGReg（随机投影各向同性高斯正则）** 防坍塌 | 1）过滤观测噪声与冗余列细节，迫使模型学习**高层状态转移动力学**；2）无需笨重解码头与 EMA 启发式；3）在非平稳分布漂移下具备理论稳定性；4）TimeMAE 式解耦避免 `[MASK]` 分布偏移 | 需验证 SIGReg 权重 $\lambda$ 与潜态预测跨度对下游分类可分性的敏感度 | **★ 极高创新空间 ★：Panel-LeJEPA（跨时间多尺度 + 跨语义组双轴潜空间预测 + SIGReg）**，完全纯张量、无额外解码显存瓶颈！ | ★★★★★ |
| **C. 任务对齐未来窗口联合预测（TAPES + PinnerFormer 范式）** | **TAPES** (Nov 2026), **Toto 2.0** (CPM + Quantile), **PinnerFormer** (KDD 2022) | 转向**多期连续块掩码（CPM）+ 未来多期窗口聚合/变化算子空间**：预测未来 $h=2,4$ 期窗口相对历史 $4$ 期窗口的**变化率、分位偏离、活跃维持度、在场率及组摘要的联合分布** | 直接消除预训练与 4 周下游任务的时间尺度与语义鸿沟；PinnerFormer 证实**未来窗口目标抗过时性远优于单步预测**；Pinball/Quantile 头参数降 95%+ | 需谨慎定义通用聚合算子（不能依赖 Yambda 特有列号 `c_002`，应作用于各语义组摘要或全部数值列的归一化汇总） | **★ 高胜率破局方向 ★：通用多尺度窗口变化预训练（General TAPES-CPM）**，将 `multiscale` + `change` + `period_mask` + `balanced` 升级为通用组级未来窗口变化联合预测 | ★★★★★ |
| **D. 混合对比 + 预测（Identity + Dynamics）** | CoLES (2022), MLEM (2024), SimMTM (2023) | 用子序列对比保留用户长期稳定画像，用因果动力学预测捕捉短期衰减突变 | 弥补纯对比丢动态（EBES 发现）、纯预测缺全局身份的短板 | 对比损失需大 Batch 负样本，同窗下容易学成「区分人而非区分状态变化」 | 将对比对象从「跨用户」改为**「同用户不同时间段的状态转移对比（Temporal Regime Contrast）」** | ★★★★★ |
| **E. 跨窗/全量无标签人群 + 合成先验预训练** | NuFormer 2.0, Toto 2.0 (TempoPFN), TabPFN v2 | 打破「只用主任务 75% 有标签用户单窗预训练」的桎梏：纳入**全量活跃/低活用户 + 历史多滚动窗**，甚至混合合成非平稳突变轨迹 | 真正释放预训练的**数据规模红利（Data Scaling）**，从根源上使预训练拥有随机初始化看不到的信息量 | 需在独立执行协议下登记合法的全量历史特征投影（严格不越锚点、不碰测试标签） | **无标签数据杠杆验证**：对比「同人群单窗预训练」vs「全量历史多窗无标签预训练」对 G0 的决定性影响 | ★★★★★（内网 LUM 天然拥有海量全量无标签用户！） |

### 维度 7：微调策略与可塑性保持

| 技术路线 | 代表工作 | 核心思想 | 优势 | 缺点/局限 | 创新空间 | LUM 通用性 |
| --- | --- | --- | --- | --- | --- | --- |
| **A. 单一低学习率全量微调**（当前 NEXT） | NEXT (`lr=1e-4`, freeze 1ep) | 首轮冻结骨干训练头，后 9 轮统一极低学习率全量微调 | 实现简单 | 既限制特征适应（欠拟合），又未解决预训练造成的表征僵化 | 亟需替换为现代迁移优化策略 | ★★★★★ |
| **B. 校准 LP-FT + 分层学习率衰减（LLRD）** | Kumar et al. (ICLR 2022), `next_steps.py` | 充分预热任务头（如 2 轮大 `lr` 线性/浅头探测）再解冻，同时采用**顶层高 `lr`、底层低 `lr`（LLRD）** 并用 **Warmup + Cosine** | 避免随机初始化头在解冻瞬间炸毁预训练特征，同时释放顶层充分适配能力 | 需避免预热轮数过长占用总微调步数（在固定 10 轮预算下需精配比例） | 结合 `next_steps.py` 已有 `layerwise` 与合理峰值学习率（`5e-4` ~ `2e-3`）验证完整 LP-FT + LLRD | ★★★★★ |
| **C. 可塑性恢复微调（Shrink-and-Perturb / L2-Init）** | Ash & Adams (2020), Dohare et al. (*Nature* 2024), Lyle et al. (2025) | 微调起点对预训练权重做轻度收缩并注入微量新鲜初始化噪声：$\theta_{\text{ft}}^{(0)} = \lambda \theta_{\text{pre}} + (1-\lambda)\theta_{\text{init}}$（如 $\lambda=0.8$），或对微调施加指向 $\theta_{\text{pre}}$ 的 L2 锚定正则 | **直击预训练可塑性丧失与死神经元/范数膨胀**，在持续学习与预训练迁移中已被反复证明能逆转负迁移 | 若预训练表征本身高度有效，过大扰动会损失先验，需消融 $\lambda$ | **极低验证成本的 G0 诊断+修复利器**：若 Shrink-and-Perturb 显著缩小 `NI−NR` 负差，即直接证实 NEXT 存在严重可塑性丧失 | ★★★★★ |
| **D. 冻结/半冻结主干 + 强非线性适配头（TabM/Adapter Head）** | NuFormer 2.0 (Late Fusion), TTM, Chronos-2 Adapter (2026) | 预训练骨干冻结或以极低 `lr` / LoRA 微调，下游接入高表达力适配头（如 **TabM 隐式集成头 + 原始近期统计直连 Wide 分支**） | 彻底避免微调破坏预训练表征、防止小样本/多任务过拟合、单份骨干低成本服务 N 个下游任务（LUM 理想形态！） | 若骨干表征与下游对齐差，纯冻结上限受限（见 `arXiv:2611.18914`） | **「预训练时序动力学表征 + 原始近期统计直连」的 Wide & Deep-TabM 统一单网微调头** | ★★★★★ |
| **E. 预训练-微调联合正则与任务提示（Joint / Task-Prompted）** | NuFormer 2.0 ($\alpha\mathcal{L}_{\text{token}}+\beta\mathcal{L}_{\text{task}}$), PinRec | 微调阶段持续保留轻量自监督/动力学正则（且目标与下游对齐），或多任务通过可学习 Task Token 条件化共享骨干 | `yambda-24/29` 已观测到 `NX > NI`（解冻辅助呈正向线索！） | 需避免无对齐的稠密重建辅助反而拖累主任务 | 将 `NX` 中的 346 列重建辅助替换为**轻量潜态 JEPA/SIGReg 或多尺度窗口变化正则** | ★★★★★ |

### 维度 8：泛化迁移与领域适配（OOT / 跨人群 / 跨周期 / 回网 LUM）

| 技术路线 | 代表工作 | 核心思想 | 优势 | 缺点/局限 | 创新空间 | LUM 通用性 |
| --- | --- | --- | --- | --- | --- | --- |
| **A. 任务人群统计重拟合与收缩** | `06§4#1`, `model/norm.py` | 微调时按当前任务训练人群重新拟合归一化统计量，或按位置收缩 | 直接挽回 ~80% 人群偏移损失（06§4#1 实证 −0.010 挽回） | 当前 NEXT 预训练与微调共用一次分位拟合；一旦扩展到全量无标签预训练→子人群微调，**分位边界偏移将重现！** | **双层适配归一化**：预训练用全量分位点，微调进入子人群时在编码器入口插入可学习/重拟合仿射校准层（Feature-wise Affine Calibration） | ★★★★★ |
| **B. 密集多窗训练 + Sample-Age 时间年龄条件化** | `yambda-16/17/18`, **Google Sample Age** (`AIResearch` C4) | 混合多个历史滚动锚点训练，并**向网络输入「该样本锚点距训练截止期的相对时间差（Sample Age）」、推理时置 0** | 兼得密集多窗样本量红利（9 窗 24/24 全胜）与对最新分布的精准外推；完美避开 `domain5` 对抗去日期暴跌（−0.060）的陷阱！ | 需严格在时间外多锚点上验证外推稳定性 | **多窗滑动预训练/微调 + Sample-Age 归零外推**：极低成本且直击 `06§1#1` 跨期漂移痛点 | ★★★★★ |
| **C. 跨周期粒度通用化（周 ↔ 月）与快照稳定** | Moirai, TTM Resolution Prefix, **Meta SUM** (`AIResearch`), `05§2` | 显式接收周期长度与分辨率嵌入；生产重训时关注跨版本嵌入漂移（Meta SUM 证实快照平均可将余弦相似度从 0.87 提至 0.97） | 满足 `05§4` 回网须同时覆盖周/月局点及线上稳定性的硬要求 | 周数据（12–26 期）与月数据（6–24 期）噪声比与节律截然不同 | 通用架构**严禁写死 12 周或 4 周硬编码**（将视野泛化为可配置相对跨度 $h \in \{1, 2, H\}$） | ★★★★★ |
| **D. 跨框架可移植纯张量内核与天花板预估** | `doc/algorithms/transfer.md`, **Netflix 带上限幂律拟合** (`AIResearch` F5) | 核心算子解耦为无平台依赖纯张量模块（黄金向量 1e-5 对账）；在 2–3 个规模点拟合饱和上限再决定是否扩卡 | 零阻力回网 LUM 与昇腾 NPU 部署；避免在饱和任务上浪费百卡时 | 禁止引入动态稀疏索引或昇腾不确定算子 | 所有新假设立项即核对**纯 PyTorch 静态形状 + 昇腾反向确定性 + 小规模代理拟合天花板** | ★★★★★ |

---

## 三、panel-lab 现状盘点与算法地图映射

结合仓库代码（[`model/`](../../model/)、[`rsi/`](../../rsi/)、[`gbdt/`](../../gbdt/)）、经验库（[`06_lessons.md`](../../contracts/06_lessons.md)）、早期研发总结（[`2026-12-17阶段总结.md`](../2026-12-17阶段总结.md)）、PWM 29 轮实验（[`doc/pwm/`](../pwm/README.md)）及 RSI 反馈回放（[`feedback-validation.md`](feedback-validation.md)），将当前仓库的全部资产与空白映射到八大维度。

### 3.1 现状覆盖热力与空白映射表

| 算法维度 | 已有代码与资产 | 已验证正向结论（保留基石） | 已证伪/低价值方向（避坑红线） | 已编译待验/局部线索 | 核心研究空白（战略蓝海） |
| --- | --- | --- | --- | --- | --- |
| **1. 数据表示** | Yambda 5B (346 列)、VK-LSVD、合成面板、多窗视图 | 密集多窗训练收益显著（单→三窗 `+0.0061`；9 窗 24/24 全胜 3/4 窗）；30 列播放间隔（`+0.0025`）；曲目表示（`+0.0011`）；未知历史标签与负例显式分离（`06§5#3`） | 他人/大盘特征（去重转负）；个人复听时距/会话深度旧实现（`−0.0001`）；VK 时长边界待核查前不可用于跨期结论 | 多任务迁移提案（`new_like_4w`, `new_pair_1w`, 回流、`organic_start_1w`）已建卡未执行 | **全量无标签用户与跨窗预训练语料**；**事件流+周期面板双粒度表示**；**原型/群体上下文增强** |
| **2. 数值编码与归一化** | [`embed.py`](../../model/embed.py) (8 箱 PLE)、[`next_fields.py`](../../model/next_fields.py) (32 箱 PLE / `threshold` / `sqrt`)、[`norm.py`](../../model/norm.py) | 按任务人群重拟合统计量挽回 ~80% 偏移掉分（`06§4#1`）；PLE 保留阈值附近分辨率 | 重复 `log1p` 损分辨率（`06§4#3`）；按列简单回退无稳定收益（`yambda-05`）；简单个人波动缩放 R 掉分（`yambda-19` −0.00083） | `sqrt` vs `threshold` vs `piecewise` 单因素待复验 | **零膨胀条件分位 PLE + 显式非零门控**；**PLR 周期嵌入 + Symlog**；**因果 SAN 绝对+相对双轨门控** |
| **3. Tokenization 与分组** | `field_groups`（$\le 24$ 语义组，超 32 列切分）、`yambda-21` 逐列直投增量 ZL | 语义多组优于单组（`yambda-03`）；**逐列直投增量 ZL 在 9 窗上 3/3 种子 AUC/AP 双胜 E/J**（0.739206 vs 0.738966） | 均分打散不如语义组（`yambda-03`）；组内简单动态加权（`yambda-09`）；双层旧逐列堆叠（`−0.00076`） | 字段组查询 `pwm_query_groups`（`yambda-28` 中断未结） | **Perceiver/Latent Bottleneck 逐列无损读取**；**多尺度因果 Temporal Patching**；**倒置变量轴编码（iTransformer-style）** |
| **4. 网络架构与交互** | E（1 层 64 维+4 专家）/ J（关专家）、PWM 单层分解、NEXT 6 层 256 维 (`block`/`factored`, 4/6/8 层) | 单层轻量 E/J 与 VQ 在监督下极稳（0.7385–0.7548）；总量专用读出 AV 让状态网追平/小胜单窗强树（`yambda-11` +0.00083） | 显式旧特征交叉（`−0.0042`）；简单读出/池化/BN 微调（`06§3#4`）；无预训练直接堆 6 层（`NJ < E/J`）；二次字段交互 RR（`yambda-14` −0.00086）；分组跨周注意力（`yambda-10`） | `block4/6/8` vs `factored4/6/8` 容量/注意力消融；第 44 批 `drop_75` 主干线索待换种复验 | **Panel-TabM 参数高效隐式集成单网**；**HSTU 无 Softmax 逐点门控注意力**；**Gated DeltaNet + Full Attn 混合骨干**；**语义组专属 FFN（RankMixer/OneTrans）** |
| **5. 时序与动力学** | 因果卷积、相对期距偏置、`next_dynamics.py`、`yambda-04/07/08/12/13/20/22/23` | 单周差分 D1 与总量读出 AV 各自有效（`yambda-16`）；物理时间缺席不压缩 | 四周手工差分 D4（`yambda-04`）；简单快慢双态（`yambda-07`）；相似周加权（`yambda-08`）；段内学习差分注意力 TD（`yambda-13`）；简单日级间隔/周位对齐/减半边界（`yambda-20/22/23` AUC 降） | `pwm_analog_follow`、`pwm_wait_empirical`；日级间隔/周位对齐中 **AP 一致升高 (+0.001~+0.0024) 但 AUC 降**的机制分歧尚未查明 | **可学习多头衰减率（半衰期）注意力**；**离散时间生存分析（Hazard PMF）动力学**；**可逆日历相位调制** |
| **6. 预训练范式与目标** | [`next_history.py`](../../model/next_history.py) (`distribution`, `huber`, `change`, `window`, `balanced`, `period_mask`, `no_reconstruction`), [`next_dynamics.py`](../../model/next_dynamics.py) (`occurrence`, `volume4`), [`multiscale_core.py`](../../model/multiscale_core.py) | 唯一局部正线索：解冻后弱辅助正则 `NX − NI` 在 W19（3/3 种子 +0.00135）与 W11（2/3 种子 +0.00178）呈正向 | 单周期数值回归预训练（`06§3#3`, `06§7`）；周遮挡重建全微调（`recall5` −0.0139）；日级 SSL/曲目质量预训练（`clock5`/`grain5` 负）；**NEXT 2 轮 `V1+V2+C` 在 W19/W11 6/6 种子全负（`NI < NR`）** | `occurrence`、`volume4`、`period_mask`、`no_reconstruction`、`balanced`、`multiscale (h=4)` 已写代码未真实执行 | **潜空间世界模型 Panel-LeJEPA（JEPA + SIGReg，无 346 列解码头）**；**TAPES 式任务对齐字段-算子联合预测**；**连续块掩码 + 分位数头（Toto 2.0 范式）**；**解耦编码器（TimeMAE 范式）** |
| **7. 微调与可塑性** | [`next_steps.py`](../../model/next_steps.py) (`freeze_epochs`, `layerwise`, `progressive`, `body_lr_scale`, `history_aux`), [`transfer_flow.py`](../../rsi/transfer_flow.py) (`full`/`linear`/`adapter`) | 大批量 2048+余弦衰减（`sizing5` +0.0012）；EMA（`+0.00027`）；调高微调 `lr`（1e-4→3e-4）在第 35 批现局部正线索 | 延长峰值 `lr` 过拟合（`06§3#1`）；对抗去日期（`domain5` −0.060）；成对排序损失（`−0.00026`）；单靠拉长预训练轮数（2→5 轮未过 G0） | 当前 `runs/research/study.json` 待提交 `finetune.lr`（1e-4 vs 3e-4）三任务复验；首轮解冻 vs 冻结 1 轮、`layerwise`/`progressive` 待实测 | **可塑性恢复微调（Shrink-and-Perturb / L2-Init）**；**Local Redundancy 预训练可塑性诊断探针**；**Wide & Deep-TabM 冻结/低秩适配微调头**；**校准 LP-FT（充分头预热）** |
| **8. 泛化与 LUM 迁移** | [`transfer.md`](transfer.md)、[`portable.py`](../../experiments/algorithms/portable.py)、L0–L5 分级协议、700 列分块单测 | 纯张量核心 7 模块可脱离平台复算（误差 < 1e-5）；修复昇腾 `last_valid` 与期距偏置反向偏差 | 内部指标虚高在 OOT 消失（`06§1#2`）；仅单窗单域选优不可外推 | 真实 VK-LSVD 干净任务（`new_pair_1w`）、跨窗 L4 复验、真实昇腾 700 列验收、真实 LUM 原生接入均尚未闭环 | **跨人群预训练→微调双层分布校准**；**跨周/月多分辨率通用架构**；**全量特征视图同步强树基准自动化** |

### 3.2 当前核心成绩坐标与目标差距

| 参照维度 | 当前已核验最佳表现 | 对应阶段目标 | 差距与状态 |
| --- | --- | --- | --- |
| **G0：预训练 vs 随机初始化** | NEXT `NI − NR` = **−0.0062**（W19）/ **−0.0078**（W11）；第 35 批 `lr=3e-4` 仍未稳定超过同学习率随机对照 | `random_init` ΔAUC > 0（稳定复验） | **尚未突破 G0（当前为负迁移）**，是整个预训练路线的首要死结 |
| **G1 / G2：单网 vs 同输入强树** | 历史 A02 VQ 对增强树 `+0.00425`（含多任务+曲目，旧契约）；新契约单窗 W19 下 AV 对强树 `+0.00083`（训练内），九窗 E/J ≈ `0.7390`、ZL ≈ `0.7392`（待补同范围跨期双树） | G1: ≥ 0.000 ｜ **G2 (当前焦点): ≥ +0.004** | **局部逼近 G1–G2，尚未在契约 1.9 跨期严格双树口径下稳定达标** |
| **G3 / G4 / G5** | 尚无通用纯单网候选触及 | +0.010 / +0.020 / +0.050 | 需结构性范式革新（Panel-TabM + 潜空间/任务对齐预训练 + 全量数据/事件流） |
| **Final 长期挑战** | A02 距 +0.200 挑战线尚差 ~0.195 | 逐期对冻结树 & 同输入树严格 **> +0.200** | 仅靠 12 周聚合面板物理不可达，须与信息源/粒度升级及问题边界统筹考量 |

---

## 四、深度专题诊断：NEXT 负迁移与超越强 GBDT 根因

### 4.1 专题一：NEXT 预训练负迁移的五层归因分解

以 W19（[`yambda-24.md`](../pwm/yambda-24.md)）和 W11（[`yambda-29.md`](../pwm/yambda-29.md)）的 18 项完整配对实验为解剖标本，结合 [`next-recipe.md`](../pwm/next-recipe.md) 与代码源码，我们将 NEXT 落后主力单网 E 约 `−0.033 AUC` 的现象拆解为**五层叠加根因**：

```mermaid
flowchart TD
    T["NEXT 总体落后主力单网 E<br/>ΔAUC ≈ -0.033 (W19: -0.0339 / W11: -0.0328)"]
    L1["第 1 层：架构过深与单窗监督容量错配<br/>NJ (6层256d, 6.79M) - E (1层64d, 0.14M) ≈ -0.0033 ~ -0.0051"]
    L2["第 2 层：微调配方严重欠优化 (占总差距 ~78%-84%)<br/>NR (lr=1e-4, 冻结1轮) - NJ (lr=2e-3) = -0.0257 (W19) / -0.0217 (W11)"]
    L3["第 3 层：纯预训练权重负迁移 (核心科学问题！)<br/>NI - NR = -0.0062 (W19) / -0.0078 (W11), 6/6 种子全负"]
    L4["第 4 层：解冻辅助的微弱正向反衬<br/>NX - NI = +0.0014 (W19, 3/3+) / +0.0018 (W11, 2/3+)"]
    L5["第 5 层：昇腾底层反向确定性混杂 (已修复待重验)<br/>last_valid gather 149/432 反向不符 + 期距表散加偏差"]

    T --> L1 & L2 & L3 & L4 & L5

    L3 --> R1["根因 3a：目标尺度与语义双重错位<br/>预测 1-2 周 346 列等权绝对秩 vs 下游 4 周总量减半比值"]
    L3 --> R2["根因 3b：稠密重建头 (5.69M) 诱发可塑性丧失<br/>256d 状态被噪声填满，低 lr 无法重写固化子空间"]
    L3 --> R3["根因 3c：单格 15% 掩码捷径与分布偏移<br/>同周衍生列可复制填空；微调时 mask_embed 突降为 0%"]
    L3 --> R4["根因 3d：零无标签数据增量<br/>预训练与微调用完全相同单窗 75% 人群，无额外信息来源"]
```

> [!WARNING]
> **对 4 个核心负迁移机制的源码级证据核验（与 `AIResearch` 工业反例互证）**
> 1. **宽组噪声淹没（`model/next_history.py`）**：默认 `distribution` 对 346 列逐格等权求均值。Yambda 中 196 列日级复听统计占全表 **56.6%**，而核心有效播放量仅占极少数列——超过一半的预训练梯度被耗在拟合稀疏日级复听波动上（呼应 `AIResearch` 记录的 **nuFormer 反例**：低价值数据源挤占上下文反而拉低效果）。
> 2. **输出头头重脚轻导致表征扭曲（`model/next_history.py`）**：`HistoryHeads` 参数高达 **5,691,776**（占整网 45.6%），要求 256 维的单一 `STATE` 向量同时线性解码 `346 × 32 = 11,072` 维未来分布 logits！这迫使骨干把全部 256 个维度都变成「高维线性压缩编解码器」，丧失了对非线性衰减风险的判别几何结构与微调可塑性（符合 Dohare et al. *Nature* 2024、Cheng et al. 2026 的可塑性丧失机制，以及 `AIResearch` 记录的 **LLaTTE / 蚂蚁 Densing Law** 规律：缺乏高密度语义监督时加深 6 层只会饱和退化）。
> 3. **同周衍生列捷径与掩码偏移（`model/next_core.py`）**：`period_mask=False` 时只随机遮住 15% 的单元格，但 346 列内包含「周总计 + 7 天明细 + 4 周滚动统计」，模型只需在同周列间做简单算术插值就能轻松压低重建损失 `C`，完全无需学习跨周行为转移！
> 4. **缺席周被静态忽略（`model/next_history.py` 第 188 行）**：`allowed = valid[:, :-h] & valid[:, h:]` 只在两端均在场时才算损失——**恰好把「从活跃跌入沉默/缺席」这一与流失/衰减最核心的行为转变从预训练损失中剔除了！**（仓库新实现的 `occurrence` 试图补这一洞，但尚未与潜空间/多尺度目标结合验证。）

### 4.2 专题二：为何强 GBDT 如此难超越？突破 G1–G5 与 +0.200 挑战的阶梯机制

综合 [`06_lessons.md`](../../contracts/06_lessons.md)（内网残差堆叠仅差 `+0.001`，融合稳拿 `+0.004`）、[`TabReD` / `TabArena`](https://arxiv.org/abs/2506.16791)、[`TabM`](https://arxiv.org/abs/2410.24210)、[`arXiv:2611.18914`](https://arxiv.org/abs/2611.18914) 以及 [`AIResearch` 十家大厂共识](https://github.com/risogorrindo634-commits/AIResearch/blob/main/recsys/applications/telecom-lessons-from-ten-companies.md) 的共同实证，强树之所以在 `panel-lab` 周期面板上形成厚重护城河，源于**三大硬优势**：

1. **隐式集成与方差抑制优势**：900 轮 LightGBM/CatBoost 是数百棵弱学习器的加性集成，而单网只有一个预测头，在行为标签高噪声下极易在 ~4 epoch 过拟合（`06§3#1`）。
2. **轴对齐尖锐边界与零膨胀鲁棒性**：`drop_50` 由硬阈值 $2F < H$（且 $H \ge 20$）定义，决策边界在少数关键特征（近期 4 周总量、末周骤降比）附近呈阶跃状且含大量零值尖峰；树天然做轴对齐切分，而标准线性投影+Softmax 注意力天然平滑模糊边界。
3. **人工聚合把序列问题压成了表格问题**：当 346 列输入已经预计算了 4 周滚动统计、逐日分布、5 档间隔、复听统计后，强树几乎吃尽了周期表内的一阶与二阶统计信息。

因此，**超越强 GBDT 必须按阶梯分治，绝不能用同一套武器幻想一举跨越所有台阶**：

| 目标台阶 | 相对同输入强树 ΔAUC | 核心突破机制（解决什么壁垒） | 能否在现有 12×346 聚合表实现？ |
| --- | --- | --- | --- |
| **G0** | 预训练 > 随机初始化 (> 0) | 消除 NEXT 五层负迁移：修复配方瓶颈 + 潜空间/未来窗口任务对齐预训练 + 可塑性保持微调 + 引入无标签/多窗预训练数据 | **可以（首要必过关）** |
| **G1 → G2** | `0.000` → `+0.004` | 攻克树的**隐式集成与数值边界优势**：**Panel-TabM（纯单网参数高效隐式集成）** + **零膨胀解耦 PLR/PLE** + **逐列直投残差（ZL 升级版）** + **密集多窗 + Sample-Age/LAIN 条件化** | **可以（高把握实现）** |
| **G3** | `+0.010` | 攻克树的**跨特征高阶时序交互与无标签先验优势**：**Panel-LeJEPA（全量无标签多窗潜空间世界模型）+ HSTU/DeltaNet 混合状态骨干 + TabM 微调头 + 双层人群校准** | **有条件实现**（需全量无标签人群与多窗预训练支持） |
| **G4 → G5** | `+0.020` → `+0.050` | 攻克**聚合信息瓶颈**：从 12 周粗聚合升级为**双流分治（稠密周期用量流 + 稀疏关键突变事件流）基础模型**（对标 Nubank NuFormer 2.0 实证 +0.034~+0.0436 AUC），利用树无法端到端建模长不规则行为序列的非对称优势 | **现有聚合表极难达到，须扩展输入粒度** |
| **Final 挑战** | 严格 **> +0.200** | 需结合 04§1 诚实评估：当强树 AUC 达 0.73–0.76 时，+0.200 意味着单网需达 0.93–0.96。若当前观测窗口下的 Bayes 最优上界低于 0.93，则**唯一可能路径是引入全新高信息量合法行为模态（如关系图/长程双流事件流）并重构任务信息界**；否则应在契约框架内先按 Netflix 带上限幂律法拟合天花板并如实登记边界（04§1 第 13 行精神） | **纯聚合周表物理不可达** |

---

## 五、优先研究路线与原创可证伪算法假设

### 5.1 排序评估维度与优先级矩阵

按**科研价值（V）**、**创新潜力（I）**、**验证成本（C，分越高表示越低成本越易快速证伪）**、**LUM 迁移价值（L）** 四个维度（1–5 分制），将最值得优先投入的 **8 个原创可证伪假设** 分为四大梯队：

| 优先级 | 假设编号与名称 | 对应地图维度 | 目标突破 | 科研价值 V | 创新潜力 I | 验证成本友好 C | LUM 迁移 L | 综合推荐度 |
| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **P0-1** | **H-A1：可塑性恢复与校准 LP-FT 诊断修复（Shrink-and-Perturb + LLRD）** | 维度 7 | **破冰 G0** | 5 | 4 | 5 | 5 | ★★★★★ |
| **P0-2** | **H-A2：Panel-LeJEPA（解耦无解码器多尺度潜空间世界模型 + SIGReg）** | 维度 6 + 5 | **破冰 G0 → G3** | 5 | 5 | 4 | 5 | ★★★★★ |
| **P1-1** | **H-B1：Panel-TabM（纯单网参数高效隐式集成 + 逐列直投残差）** | 维度 4 + 3 | **直击 G2/G3** | 5 | 5 | 5 | 5 | ★★★★★ |
| **P1-2** | **H-B2：通用未来窗口变化联合预测（General TAPES-CPM + PinnerFormer 范式）** | 维度 6 | **破冰 G0 → G2** | 5 | 4 | 4 | 5 | ★★★★☆ |
| **P1-3** | **H-B3：零膨胀条件分位 + PLR 混合数值编码（ZI-PLE+PLR）** | 维度 2 | **稳固 G2** | 4 | 4 | 5 | 5 | ★★★★☆ |
| **P2-1** | **H-C1：无 Softmax 强度保持注意力 + Gated DeltaNet 混合用户状态骨干** | 维度 4 + 5 | **冲击 G3** | 4 | 5 | 3 | 4 | ★★★★☆ |
| **P2-2** | **H-C2：全量无标签多窗 + Sample-Age / LAIN 长度与人群双层校准** | 维度 6 + 5 + 8 | **冲击 G3/G4** | 5 | 4 | 3 | 5 | ★★★★★ |
| **P3-1** | **H-D1：双流分治基础模型（稠密周期用量流 + 稀疏关键突变事件流）** | 维度 1 + 4 | **冲击 G4/G5** | 5 | 5 | 2 | 3 | ★★★★☆（长期主攻） |

### 5.2 分阶段演进路线图

```mermaid
flowchart LR
    P0["第一阶段 P0：止血与破冰 G0<br/>(聚焦 W11/W19 3任务, 验证成本最低)"]
    P1["第二阶段 P1：纯单网硬刚强树 G2/G3<br/>(聚焦密集多窗 + 同输入强树双对照)"]
    P2["第三阶段 P2：规模化正迁移与抗漂移 G3/G4<br/>(全量无标签多窗 + Sample-Age/LAIN + 双域)"]
    P3["第四阶段 P3：双流范式跃迁与 LUM 回网<br/>(稠密周期+稀疏突变事件流 + 700列周月原生验收)"]

    P0 -->|"产出: 首次稳定达成 G0<br/>(NI > NR 跨多任务多种子)"| P1
    P1 -->|"产出: 纯单网跨期稳过 G2 (+0.004)<br/>并向 G3 (+0.010) 推进"| P2
    P2 -->|"产出: 通用预训练单网双域复现<br/>L4 跨窗/跨任务/跨域达标"| P3

    P0_H["H-A1 可塑性恢复微调<br/>H-A2 Panel-LeJEPA (SIGReg)<br/>+ 修复后 lr 基准重核"] -.-> P0
    P1_H["H-B1 Panel-TabM 隐式集成<br/>H-B2 通用 TAPES-CPM 未来窗<br/>H-B3 零膨胀 ZI-PLE+PLR"] -.-> P1
    P2_H["H-C1 HSTU/DeltaNet 混合骨干<br/>H-C2 全量多窗+Sample-Age+LAIN"] -.-> P2
    P3_H["H-D1 稠密+稀疏事件双流 FM<br/>05§4 700列昇腾与 LUM 原生验收"] -.-> P3
```

---

### 5.3 八项原创可证伪算法假设详述

> [!TIP]
> 以下每项假设均按 `04§4` 科研规范定义：**核心机制 → 理论出处 → 最小消融与匹配对照 → 明确证伪/停止条件 → LUM 迁移路径**，可直接转化为 `panel-research-v1` 研究计划草案。

#### 假设 H-A1（P0）：预训练可塑性丧失的诊断与 Shrink-and-Perturb + 校准 LP-FT 恢复
- **核心机制**：在修复昇腾 `last_valid` 与期距偏置偏差的干净版本上，针对 NEXT 预训练权重微调引入两项极轻干预：(1) **微调入口 Shrink-and-Perturb**：$\theta_{\text{body}}^{(0)} = \lambda \theta_{\text{pre}} + (1-\lambda)\theta_{\text{init}}$（$\lambda \in \{0.7, 0.85\}$），打破 346 列重建头留下的僵化特征盆地、恢复梯度活力；(2) **校准 LP-FT + LLRD**：前 2 轮用高 `lr`（`2e-3`）只训读出与任务头，随后解冻主干并采用分层学习率衰减（顶层 `1e-3`，每向下 1 层 ×0.8）。同步计算 **Local Redundancy（合成记忆梯度平方范数）** 作为无标签可塑性诊断探针。
- **跨领域依据**：Dohare et al. (*Nature* 2024)、Ash & Adams (2020)、Kumar et al. (LP-FT, ICLR 2022)、Cheng et al. (*Local Redundancy*, 2026 `arXiv:2607.13432`)。
- **最小消融与对照**：在 Yambda W11 三任务（`drop_50`, `drop_75`, `drop_days_50`）与 3 个独立种子上，固定同一预训练快照，配对比较「原始 `NI`（`lr=1e-4`）」vs「仅调高 `lr` + LLRD」vs「LP-FT + Shrink-and-Perturb」，两侧均配同微调配方的随机初始化对照 `NR'`。
- **证伪与停止条件**：若 Shrink-and-Perturb 未能显著缩小 `NI − NR` 负差距（且 Local Redundancy 探针显示预训练后可塑性未下降），则**否决「可塑性丧失是主因」假说**，立即将全部精力切向预训练目标重构（H-A2 / H-B2）。
- **LUM 迁移价值**：★★★★★（仅几行初始化与优化器逻辑，零额外推理参数，100% 通用）。

#### 假设 H-A2（P0，高原创）：Panel-LeJEPA —— 无解码器、解耦掩码、多尺度潜空间用户世界模型
- **核心机制**：彻底抛弃 NEXT 中 5.69M 参数的 346 列观测空间分布解码头，设计面向周期面板的 **Panel-LeJEPA**：
  1. **输入解耦（TimeMAE 范式）**：主编码器 `body` 在预训练与微调期**永不接收 `[MASK]` token**，仅编码真实可见的上下文槽位，彻底消除预训练与微调的输入分布偏移；
  2. **双轴潜空间预测器（Lightweight Predictor）**：给定上下文潜态 $S_{\le t}$ 及目标物理期距 $\Delta t \in \{1, 2, 4\}$（含对未来连续 4 期目标潜态均值的预测，且对缺席期显式用可学习 `ABSENT_LATENT` 锚定而非跳过！），用极轻 2 层交叉注意力预测器在 256 维潜空间预测目标状态潜表征（时间轴预测）及被遮蔽语义组的潜表征（同周跨组预测，类似 T-JEPA）；
  3. **SIGReg 理论防坍塌**：对编码器输出的 `STATE` 潜表征施加 **Sketched Isotropic Gaussian Regularization（SIGReg）**（$M=64$ 条随机单位方向投影的一维特征函数匹配标准正态），无需 EMA 动量编码器、无需 Stop-Gradient 脆弱调参、无需大 Batch 负样本；
  4. **微调轻正则延续**：微调阶段可保留极小权重 SIGReg（保持表征满秩与跨期非平稳鲁棒性，见 `arXiv:2602.19373`）。
- **跨领域依据**：LeJEPA / SIGReg（Balestriero & LeCun, `arXiv:2511.08544`）、LeWorldModel（Maes et al., `arXiv:2603.19312`）、T-JEPA（ICLR 2025 `arXiv:2410.05016`）、MTS-JEPA（`arXiv:2602.04643`）、Major et al.（`arXiv:2605.19462` 发现 LeJEPA 领先时序 SSL）。
- **最小消融与对照**：固定相同骨干深度（先在轻量 2–4 层与 6 层分别验证）、相同预训练数据与相同微调配方，单因素对照：Panel-LeJEPA vs 原 NEXT (`V1+V2+C`) vs 匹配随机初始化（`NR`）；另做消融：去掉 SIGReg（验证坍塌监控）、去掉跨期只留同周跨组 T-JEPA、去掉缺席期目标。
- **证伪与停止条件**：若在三任务、三个独立种子上，Panel-LeJEPA 既未显著优于原 NEXT，也未在至少 2/3 任务上稳定超过匹配随机初始化（G0），则停止潜空间纯无监督路线并复核潜态有效秩与任务相关性。
- **LUM 迁移价值**：★★★★★（纯张量矩阵运算、训练峰值显存预计比 NEXT 降低 30%–45%、零域专属列依赖、周/月通用、极适合昇腾 NPU）。

#### 假设 H-B1（P1，突破 G2/G3 首选）：Panel-TabM —— 纯单网参数高效隐式集成 + 逐列直投残差架构
- **核心机制**：针对强 GBDT 靠多树集成与尖锐边界压制单网的本质差距，结合 `yambda-21` 中逐列直投 ZL（3/3 种子胜 E/J）的阳性证据，构建严格满足 `04§2` 的**纯单网隐式集成架构 Panel-TabM**：
  1. **无损输入旁路（Residual Column-to-Group Path）**：保留语义组时序主干（1–2 层轻量高效骨干，规避 6 层过拟合），同时将每列标准化与非线性编码经逐列直投残差注入对应语义组与末期宽表读出；
  2. **参数高效隐式集成（BatchEnsemble / TabM Head & Mixer）**：在交互层（MLP-Mixer / FFN）与最终读出头中引入 $K=16$（或 $32$）个共享主干权重矩阵的秩-1 乘性适配器 $(r_k, s_k)$：单次前向为每个用户并行产出 $K$ 个有差异的子 logits $z_{u,1..K}$；
  3. **集体差异梯度训练（Collective Training）**：训练损失对 $K$ 个子预测**分别计算 BCE 再求均值**（$\frac{1}{K}\sum_k \text{BCE}(z_{u,k}, y_u)$，而非先平均 logit 再算损失——这是 TabM 迫使子网络保持多样性与隐式方差缩减的关键！）；推理时严格用单一发布权重文件输出 $\sigma(\frac{1}{K}\sum_k z_{u,k})$（或概率均值），单次前向给出唯一主任务分数。
- **跨领域依据**：TabM（Gorishniy et al., ICLR 2025 `arXiv:2410.24210`）、TabArena（NeurIPS 2025 `arXiv:2506.16791`）、`yambda-21` ZL 实证（[`doc/pwm/yambda-21.md`](../pwm/yambda-21.md)）。
- **合规核验（04§2）**：单一端到端可训练神经网络、一份发布参数、无树产物、无多种子预测集成，完全属于「多分支/共享主干单网」合法范畴（立项登记时在 manifest 明确声明）。
- **最小消融与对照**：在 Yambda 密集 9 窗上，固定同输入 346 列与同训练步数，配对对比：Panel-TabM ($K=16$) vs 同参数量单头版本 ($K=1$ 扩宽) vs 仅平均 logit 训练消融 vs 主力单网 E/J vs 同输入强树。
- **证伪与停止条件**：若 $K=16$ 独立子损失训练未能稳定超过等参数量 $K=1$ 对照与主力单网 E/J（3/3 种子 AUC/AP 双升），或跨期对同输入强树未能显著拉开差距（向 G2 `+0.004` 推进），则停止扩展 $K$ 值。
- **LUM 迁移价值**：★★★★★（结构极简紧凑、推理延迟几乎与 E/J 同量级、700 列宽表显存友好、纯 GEMM 算子天然契合昇腾）。

#### 假设 H-B2（P1）：General TAPES-CPM —— 任务对齐的「连续块掩码 + 未来窗口组级变化分位数」预训练
- **核心机制**：把 `TAPES`（Nov 2026）的「字段-算子目标空间」、`Toto 2.0`（May 2026）的「连续块掩码 + 分位数损失」与 `PinnerFormer`（`AIResearch` 重点总结）的「**未来多期全窗口目标抗过时理论**」融合为**完全通用、无列号硬编码**的面板预训练目标：
  1. **连续尾块掩码（Contiguous Block Masking）**：不再随机遮 15% 单个格子（堵死同周衍生列捷径），而是随机遮蔽连续 $c \in \{2, 4\}$ 个完整未来物理周期，由因果前缀一次性并行预测被遮蔽块，消除自回归误差累积；
  2. **通用组级未来窗口算子目标**：不写死 `c_002`，而是对**每个语义组**自动计算跨列标准化聚合信号（组活跃强度、组非零列占比、该期是否在场、消费/行为广度熵），构造三类对齐用户行为演化的算子目标：（a）未来 $h \in \{1, 4\}$ 期在场率/回访分布（含缺席周！）；（b）未来 $h$ 期组均值相对历史 $4$ 期组均值的**相对变化量（Delta / Regime Shift）**；（c）使用 **9 档分位数 Pinball 损失**（替代 346×32 稠密分类头，输出头参数从 5.69M 骤降至 < 0.15M！）。
- **跨领域依据**：TAPES（`arXiv:2611.04747`）、Toto 2.0（`arXiv:2605.20119`）、PinnerFormer（KDD 2022，证明未来窗口目标对批处理滞后与跨期过时远稳于单步目标）、Spotify 行为广度信号（`AIResearch` E6）。
- **最小消融与对照**：同骨干、同数据、同微调配方下，对比：General TAPES-CPM vs 原 NEXT (`V1+V2+C`) vs `multiscale`（全表 4 期均值）vs 匹配随机初始化（`NR`）；并消融「仅绝对水平 vs 相对变化算子」「含缺席在场目标 vs 跳过缺席」。
- **证伪与停止条件**：若在三任务（`drop_50`, `drop_75`, `drop_days_50`）以及后续异构任务（`new_like_4w` / 回流）上仍无法突破 G0，说明仅在观测空间定义手工算子仍存在与下游任务的错位，应优先聚焦潜空间 H-A2。
- **LUM 迁移价值**：★★★★★（仅依赖匿名语义组与在场位，周/月通用，输出头极轻，与现行两阶段训练入口高度兼容）。

#### 假设 H-B3（P1）：ZI-PLE + PLR —— 零膨胀解耦与周期性混合数值编码
- **核心机制**：针对 [`doc/pwm/agenda.md`](../pwm/agenda.md#人工检查能回答什么) 揭露的「98% 零值稀疏列导致 8 箱中 7 箱塌缩」与宽表阈值分辨率痛点：
  1. **三态显式分离**：对每个数值单元严格区分「缺席（`present=0`）」「合法观测零（`present=1, x=0`）」「合法非零（`present=1, x>0`）」，为「合法零」与「非零指示」提供显式门控嵌入；
  2. **非零条件分位箱（Conditional Quantile PLE）**：分位边界仅在训练人群中**非零且在场的观测值**上拟合，把全部 $K$ 个分位箱的分辨率集中用于刻画活跃行为的真实梯度，不再被 98% 零值撑爆；
  3. **Symlog + PLR 周期性嵌入旁路**：将 $\text{symlog}(x)=\text{sign}(x)\ln(1+|x|)$ 送入可学习频率周期编码 $\text{ReLU}(W[\sin(2\pi c \cdot \text{symlog}(x)), \cos(2\pi c \cdot \text{symlog}(x))])$，与条件 PLE 拼接投影。
- **跨领域依据**：Gorishniy et al. (NeurIPS 2022 `arXiv:2203.05556`)、RealMLP (NeurIPS 2024)、DreamerV3 Symlog、Hurdle 零膨胀模型。
- **最小消融与对照**：固定同一监督骨干（如 E/J 或 Panel-TabM）与训练预算，逐项消融：原 PLE vs 非零条件 PLE vs Symlog-PLR vs 二者混合（控制输入投影参数量一致）。
- **证伪与停止条件**：若在稀疏列丰富的 Yambda 346 列（及高稀疏合成/VK 面板）上，ZI-PLE+PLR 不能在 3/3 种子同时提升 AUC 与 AP 超过原 PLE 与等参标量投影，则保留简洁原 PLE。
- **LUM 迁移价值**：★★★★★（内网 700 列宽表普遍高度稀疏与长尾，此类输入层升级收益可零成本惠及全部下游周/月局点）。

#### 假设 H-C1（P2）：HSTU 无 Softmax 门控 + Gated DeltaNet 混合用户状态骨干（+ Token-Specific FFN）
- **核心机制**：面向中深层用户行为序列建模，融合 2024–2026 工业界验证有效的三项骨干革新：
  1. **HSTU 逐点门控注意力**：将跨期/同期注意力中的 Softmax 替换为 $\text{SiLU}(QK^\top + B_{\Delta t}) / L_{\text{valid}}$ 搭配逐通道门控，保留用户行为活跃频次与特征组激活强度的**绝对幅值信息**；
  2. **混合递归状态与全注意力（DeltaNet + Full Attn）**：借鉴 NuFormer 2.0（3:1 交替），在浅层使用门控增量状态更新（天然追踪行为累积量与惯性衰减，自带可学习遗忘率），在顶层使用全注意力进行跨期精准对比；
  3. **低秩组专属 FFN（Group-Specific LoRA-FFN）**：借鉴 RankMixer，共享一个主干 FFN 并为每个语义组配备极小秩（$r=8$）的专属残差适配器，防止「活跃次数」「间隔」「曲目/内容」等异质组在共享 FFN 中互相干扰。
- **跨领域依据**：Meta HSTU（ICML 2024 `arXiv:2402.17152`）、Nubank NuFormer 2.0（Dec 2026 `arXiv:2612.30145`）、ByteDance RankMixer & OneTrans（`arXiv:2507.15551`, `arXiv:2510.26104`）。
- **最小消融与对照**：在等参数、等步数条件下分别独立消融三项改造（先单因素逐项过关，再组合），对照标准 Softmax `factored` / `block` 骨干与主力单网 E/J，重点检验**在 4 层以上深度下是否消除「越深越差」现象**。
- **证伪与停止条件**：任一子机制在单因素消融中未能超过标准 Softmax-SwiGLU 骨干（或显存/吞吐恶化超过 1.5× 而 AUC 增益 < 0.0005），即单独剔除，不打包强推。
- **LUM 迁移价值**：★★★★☆（HSTU 与低秩组专属 FFN 纯 GEMM 极易移植；DeltaNet 需在 12–64 步区间用纯张量并行块实现并验证昇腾反向确定性）。

#### 假设 H-C2（P2）：全量无标签多窗语料 + Sample-Age / LAIN 长度与人群三层校准（解锁 Data Scaling 与跨期稳健性）
- **核心机制**：直面当前 NEXT 预训练**「零无标签数据增量」**与多窗 OOT 漂移、短历史人群受损的结构性局限，在严格遵守 `01§8` 与 `02§6` 时间截止的前提下，设计三合一数据-分布杠杆实验：
  1. **全量无标签多窗预训练语料**：预训练阶段纳入锚点之前全部合法可见用户（包括不满足 $H \ge 20$ 的海量中低活与沉睡用户）以及多个历史滚动观测窗，令预训练样本量扩大 5–20 倍；
  2. **双层人群校准 + LAIN 有效历史长度条件化**：(a) 进入子人群微调时在编码器最前端挂载按任务训练人群初始化的仿射校准层（克服 `06§4#1` 的 $0.8\sigma$ 偏移）；(b) 借鉴 **LAIN**（`arXiv:2601.19142`），显式以用户「有效在场周数 / 缺失率」做 FiLM 条件调制，防止长历史高活样本主导梯度而伤害缺席周多的短历史用户；
  3. **Google Sample-Age 时间年龄条件化（替代对抗去日期）**：多窗混合训练时显式输入「该样本锚点距训练截止期的相对周距（Sample Age）」，并在推理/跨期评测时将 Sample Age 置 0，让网络显式学习近期趋势外推而非像 `domain5`（−0.060）那样粗暴对抗抹除时间信息。
- **跨领域依据**：`06§4#1`、`06§5#2`、Nubank NuFormer 2.0（`arXiv:2612.30145`）、`arXiv:2611.18914`、LAIN（`arXiv:2601.19142`）、Google Sample-Age 范式（[`AIResearch` C4](https://github.com/risogorrindo634-commits/AIResearch/blob/main/recsys/applications/telecom-lessons-from-ten-companies.md)）。
- **最小消融与对照**：固定最优预训练目标（H-A2 或 H-B2），分别独立消融「全量多窗语料」「双层人群校准」「LAIN 长度条件化」「Sample-Age 归零外推」，并在 10% / 25% / 100% 标签比例与异构任务（`drop_50`, `new_like_4w`, 回流、`new_pair_1w`）及多锚点 OOT 上完整评测。
- **证伪与停止条件**：若 Sample-Age 或 LAIN 条件化在多锚点 OOT 上未优于普通九窗基线，单独剔除；若扩大 5–10× 合法无标签多窗语料并校准后仍不能在全量与少样本下稳定跑赢随机初始化，则重审周期聚合态下无监督预训练的边际投入上限。
- **LUM 迁移价值**：★★★★★（**内网 LUM 生产环境的真实杀手锏**——电信/大平台天然存在全量亿级无标签用户、大量低活副卡/短历史用户与跨月概念漂移，三项机制全部通用无域依赖）。

#### 假设 H-D1（P3，长期范式跃迁）：双流分治统一用户基础模型（稠密周期用量流 + 稀疏关键突变事件流）
- **核心机制**：结合 `AIResearch` 电信专题的分流架构结论与 Nubank NuFormer 2.0 / Huawei GTS-LUM 的工业突破，打破 12 周粗聚合表的信息论天花板（通往 G4/G5 `+0.020~+0.050` 乃至探索长期挑战的必经之路）：
  1. **双流隔离建模（Dual-Stream Separation）**：借鉴 HSTU（将慢变属性转为「变化事件 Token」）、TransAct V2 与 `AIResearch` 电信分流建议，显式拆分为**两条互补输入流**——(a) **稠密周期用量流**（现有周期聚合面板 `[B, T, F]`）；(b) **稀疏关键事件/突变流**（锚点前合法原始交互事件中筛选出的高价值稀疏动作、会话边界、异常/投诉/显式反馈与属性变更事件，附真实时间戳 $\Delta t$ 与周期/时段语义标签——华为 GTS-LUM 证实去掉精细时间戳效果腰斩）；避免低价值高频流水挤占上下文（nuFormer 反例）；
  2. **宏观-微观统一交互（OneTrans 范式）**：用因果混合骨干（DeltaNet + Full Attn）编码稀疏关键事件流后，与周期用量流 Token 拼接在统一因果 Transformer 中交互，同时联合预训练「稀疏事件下一动作/间隔预测 + 周期潜空间世界模型（Panel-LeJEPA）」；
  3. **严格同口径归因（04§3 & 05§3）**：同步为强树提供对应事件流可提取的统计摘要作为「同输入强树」对照，严格区分「新信息源收益」与「神经网络序列建模的非对称结构收益」。
- **跨领域依据**：NuFormer 2.0（`arXiv:2612.30145`，+0.034~+0.0436 AUC）、Alibaba LUM（`arXiv:2502.08309`）、Huawei GTS-LUM（`arXiv:2504.06511`, 200×Ascend 910B2）、Meta HSTU（`arXiv:2402.17152`）、OneTrans（`arXiv:2510.26104`）、[`AIResearch` 电信分流建议](https://github.com/risogorrindo634-commits/AIResearch/blob/main/recsys/applications/telecom-user-behavior-prediction.md)。
- **最小消融与对照**：三臂严格配对——「仅周期面板单网 vs 双流单网 vs 同信息源增强强树（含事件统计聚合）」，并在 Yambda 5B 与 VK-LSVD（核清时间边界后）双域独立验证。
- **证伪与停止条件**：若双流单网相对「同信息源增强强树」的增益低于 `+0.010 AUC`（说明新增收益主要来自信息增量而非序列结构优势，强树靠简单统计即可追平），则将其定性为特征工程方向而非序列基础模型突破。
- **LUM 迁移价值**：★★★☆☆（属于 `05§1` **条件可迁移能力**，需在 LUM 侧具备原始/稀疏事件流接入接口，适合作为中长期二代架构预研）。

---

## 六、科研地图与 RSI 自主工作流的持续联动机制

为使本科研地图成为**可持续演化、而非一次性静态文档**的战略指南，建议后续 RSI 研究轮次按以下闭环维护地图状态：

1. **状态标签驱动更新**：每当一个假设完成 L2/L3/L4 独立回传后，在第三节映射表与第五节假设清单中更新其状态标签：
   - `[未验证]` → `[L1 算子通过]` → `[L3 初步观察]` → `[L4 稳定复验]` → `[已证伪/归档]`（保留原始回执摘要与反例条件，不删历史，遵守 `06§0` 原则）。
2. **与 `rsi/workspace.py` 和 `rsi/priors.py` 的分工边界**：
   - 本地图负责**跨领域开放视野、范式级新轴设计、失败根因理论归因与假设优先级排序**；
   - `rsi/workspace.py` 与 `runs/research/memory/` 负责**已立项题目的签名回执追踪、单因素配对投票与转向纪律**；
   - 当 `rsi/workspace` 报告 `needs_hypothesis`（现有搜索空间耗尽）或连续 `pivot` 时，直接按本图 P0 → P1 → P2 → P3 顺序提取下一个未验证原创假设，按 [`doc/algorithms/research.md`](research.md#算法开发模板) 的算法开发模板注册进 `model/catalog.py`。
3. **三条不可退让的科学纪律检查清单**（每立项一个新假设前逐项核对）：
   - **因果与泄漏检查**：篡改未来期不改变历史潜态；所有分位点/归一化/原型/非零阈值仅在训练人群合法前缀拟合；缺席期与合法零值永不混同。
   - **纯单网与双树口径检查**：不碰树产物、不平均多种子预测、不靠改任务/缩人群追认达标；任何新输入视图同步重建同输入强树。
   - **LUM 与昇腾可移植检查**：纯张量静态形状、无隐式稀疏梯度或 NPU 不确定散加索引、先做 CPU/NPU 黄金向量 1e-5 复算再上大规模训练。

---

## 七、可追溯文献与开源项目索引

### 1. 时序基础模型与多变量时序
- **PatchTST** (Nie et al., ICLR 2023): *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* — [arXiv:2211.14730](https://arxiv.org/abs/2211.14730)
- **iTransformer** (Liu et al., ICLR 2024): *Inverted Transformers Are Effective for Time Series Forecasting* — [arXiv:2310.06625](https://arxiv.org/abs/2310.06625)
- **Moirai** (Woo et al., ICML 2024): *Unified Training of Universal Time Series Forecasting Transformers* — [arXiv:2402.02592](https://arxiv.org/abs/2402.02592)
- **TimesFM** (Das et al., ICML 2024 – 2026 v3.0): *A Decoder-Only Foundation Model for Time-Series Forecasting* — [GitHub](https://github.com/google-research/timesfm)
- **Chronos / Chronos-2 / Chronos-3** (Ansari et al., TMLR 2024 – Dec 2026): *Chronos-2: A Foundation Model for Multivariate Time Series Forecasting* — [GitHub](https://github.com/amazon-science/chronos-forecasting) · [arXiv:2610.41956](https://arxiv.org/html/2610.41956v1)
- **Toto 2.0** (Khwaja et al., Datadog, May 2026): *Toto 2.0: Time Series Forecasting Enters the Scaling Era* — [arXiv:2605.20119](https://arxiv.org/html/2605.20119v1)
- **Sundial** (Liu et al., ICML 2025): *Sundial: A Family of Highly Capable Time Series Foundation Models* — [arXiv:2502.00816](https://arxiv.org/abs/2502.00816)
- **Time-MoE** (Shi et al., ICLR 2025): *Billion-Scale Time Series Foundation Models with Mixture of Experts* — [OpenReview](https://openreview.net/forum?id=e1wDDFmlVu)
- **TTM (Tiny Time Mixers)** (Ekambaram et al., NeurIPS 2024): *Fast Pre-trained Models for Enhanced Zero/Few-Shot Forecasting* — [arXiv:2401.03955](https://arxiv.org/abs/2401.03955)
- **TiRex** (Auer et al., NeurIPS 2025) & **TimeMixer / TimeXer**: [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library)

### 2. 表格深度学习与表格基础模型
- **PLE / Periodic Embeddings** (Gorishniy et al., NeurIPS 2022): *On Embeddings for Numerical Features in Tabular Deep Learning* — [arXiv:2203.05556](https://arxiv.org/abs/2203.05556)
- **RealMLP** (Holzmüller et al., NeurIPS 2024): *Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data* — [arXiv:2407.04491](https://arxiv.org/abs/2407.04491)
- **ModernNCA** (Ye et al., ICLR 2025): *Revisiting Nearest Neighbor for Tabular Data: A Deep Tabular Baseline Two Decades Later* — [arXiv:2407.03257](https://arxiv.org/abs/2407.03257)
- **TabM** (Gorishniy et al., ICLR 2025): *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling* — [arXiv:2410.24210](https://arxiv.org/abs/2410.24210)
- **TabPFN v2 / 2.5 / 3** (Hollmann et al., *Nature* 2025 – May 2026): [TabPFN-2.5 Tech Report](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_2_5_tech_report.pdf) · [TabPFN-3 Model Report](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_3_model_report.pdf)
- **TabICL / TabICLv2** (Qu et al., ICML 2025 / Feb 2026): *TabICL: A Tabular Foundation Model for In-Context Learning on Large Data* — [arXiv:2502.05564](https://arxiv.org/abs/2502.05564)
- **TabArena** (Erickson et al., NeurIPS 2025): *TabArena: A Living Benchmark for Machine Learning on Tabular Data* — [arXiv:2506.16791](https://arxiv.org/abs/2506.16791)

### 3. 工业界用户行为建模、电信/事件序列与 LUM 生态
- **NuFormer 1.0 & 2.0** (Braithwaite et al., Nubank, 2025 / Dec 2026): *Modeling Financial Habits with Transformers* & *NuFormer 2.0* — [arXiv:2507.23267](https://arxiv.org/html/2507.23267v3) · [arXiv:2612.30145](https://arxiv.org/html/2612.30145v1)
- **Huawei GTS-LUM** (Shi, Zhou et al., Apr 2025): *Telecom Large User Model on 200×Ascend 910B2* — [arXiv:2504.06511](https://arxiv.org/html/2504.06511v1)
- **TAPES** (Nov 2026): *Task-Aligned Joint Predictive Pretraining for Transaction Event Sequences* — [arXiv:2611.04747](https://arxiv.org/html/2611.04747v1)
- **Foundation Models vs GBDT on Event Sequences** (Nov 2026): *How Much Do Foundation Models Add to Gradient Boosting on Financial Event Sequences?* — [arXiv:2611.18914](https://arxiv.org/abs/2611.18914)
- **PinnerFormer** (Pancha et al., Pinterest, KDD 2022): *Sequence Modeling for User Representation at Pinterest* — [PDF](https://ai.stanford.edu/~jure/pubs/pinnerformer-kdd22.pdf)
- **LAIN / LLaTTE / Densing Law / Meta SUM / 腾讯时间衰减**: [LAIN `arXiv:2601.19142`](https://arxiv.org/abs/2601.19142) · [LLaTTE `arXiv:2601.20083`](https://arxiv.org/abs/2601.20083) · [Ant Densing Law `arXiv:2608.23392`](https://arxiv.org/abs/2608.23392) · [Meta SUM `arXiv:2311.09544`](https://arxiv.org/abs/2311.09544) · [Tencent Time-Decay `arXiv:2510.21714`](https://arxiv.org/abs/2510.21714)
- **HSTU & ULTRA-HSTU** (Zhai et al., Meta, ICML 2024 / Feb 2026): [arXiv:2402.17152](https://arxiv.org/abs/2402.17152) · [arXiv:2602.16986](https://arxiv.org/abs/2602.16986) · [GitHub](https://github.com/meta-recsys/generative-recommenders)
- **Alibaba LUM & FAT** (Alimama, 2025 / WSDM 2026): *LUM* ([arXiv:2502.08309](https://arxiv.org/abs/2502.08309)) & *FAT* ([arXiv:2511.12081](https://arxiv.org/abs/2511.12081))
- **RankMixer & OneTrans** (ByteDance, 2025): *RankMixer* ([arXiv:2507.15551](https://arxiv.org/abs/2507.15551)) & *OneTrans* ([arXiv:2510.26104](https://arxiv.org/abs/2510.26104))
- **Netflix RecFM / PinRec / OneRec**: [Netflix TechBlog](https://netflixtechblog.com/foundation-model-for-personalized-recommendation-1a0bd8e02d39) · [PinRec `arXiv:2504.10507`](https://arxiv.org/abs/2504.10507) · [OneRec `arXiv:2502.18965`](https://arxiv.org/abs/2502.18965)

### 4. 自监督学习、JEPA、世界模型与迁移优化
- **LeJEPA & SIGReg** (Balestriero & LeCun, Nov 2025): *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics* — [arXiv:2511.08544](https://arxiv.org/abs/2511.08544)
- **LeWorldModel** (Maes et al., Mar 2026): *Stable End-to-End Joint-Embedding Predictive World Models* — [arXiv:2603.19312](https://arxiv.org/html/2603.19312v2)
- **T-JEPA (Tabular)** (Thimonier et al., ICLR 2025): *Augmentation-Free Self-Supervised Learning for Tabular Data* — [arXiv:2410.05016](https://arxiv.org/abs/2410.05016)
- **MTS-JEPA & Temporal T-JEPA** (Feb / Oct 2026): [arXiv:2602.04643](https://arxiv.org/html/2602.04643v1) · [arXiv:2610.05731](https://arxiv.org/html/2610.05731v1)
- **When Does SSL Transfer to Time-Series Tasks?** (Major et al., May/Sep 2026): [arXiv:2605.19462](https://arxiv.org/abs/2605.19462)
- **TimeMAE & TimeDART**: [arXiv:2303.00320](https://arxiv.org/html/2303.00320v4) · [arXiv:2410.05711](https://arxiv.org/pdf/2410.05711)
- **HL-Gauss ("Stop Regressing")** (Farebrother et al., ICML 2024): *Training Value Functions via Classification for Scalable Deep RL* — [arXiv:2403.03950](https://arxiv.org/abs/2403.03950)
- **Loss of Plasticity** (Dohare et al., *Nature* 2024; Lyle et al., 2024): [PMC11338828](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/) · [arXiv:2402.18762](https://arxiv.org/html/2402.18762v1)
- **Local Redundancy** (Cheng et al., ICML 2026): *An Information-Theoretic Measure of Plasticity* — [arXiv:2607.13432](https://arxiv.org/html/2607.13432)
- **LP-FT** (Kumar et al., ICLR 2022): *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution* — [arXiv:2202.10054](https://arxiv.org/abs/2202.10054)

### 5. 既有调研库（AIResearch）与 panel-lab 仓库依据
- **AIResearch 调研仓**：[十家大厂电信启示](https://github.com/risogorrindo634-commits/AIResearch/blob/main/recsys/applications/telecom-lessons-from-ten-companies.md) · [电信用户行为预测专题](https://github.com/risogorrindo634-commits/AIResearch/blob/main/recsys/applications/telecom-user-behavior-prediction.md) · [序列-表格融合笔记](https://github.com/risogorrindo634-commits/AIResearch/blob/main/recsys/applications/telecom-research-notes/04_sequence_tabular_fusion.md) · [电信文献案例](https://github.com/risogorrindo634-commits/AIResearch/blob/main/recsys/applications/telecom-research-notes/05_telecom_literature_cases.md) · [Scaling Law 综述](https://github.com/risogorrindo634-commits/AIResearch/blob/main/recsys/09-scaling-laws/README.md) · [世界模型跟踪](https://github.com/risogorrindo634-commits/AIResearch/blob/main/questions/world-models.md)
- **panel-lab 契约与目标体系**：[04_research_contract.md](../../contracts/04_research_contract.md) · [05_transfer_contract.md](../../contracts/05_transfer_contract.md) · [06_lessons.md](../../contracts/06_lessons.md) · [goals.py](../../rsi/goals.py)
- **panel-lab 历史实验与负迁移复盘**：[2026-12-17阶段总结.md](../2026-12-17阶段总结.md) · [yambda-21.md](../pwm/yambda-21.md) · [yambda-24.md](../pwm/yambda-24.md) · [yambda-29.md](../pwm/yambda-29.md) · [next-recipe.md](../pwm/next-recipe.md) · [next_state_gradient.md](../pwm/next_state_gradient.md)
- **panel-lab 核心模型与移植规范**：[catalog.py](../../model/catalog.py) · [next_core.py](../../model/next_core.py) · [next_history.py](../../model/next_history.py) · [next_fields.py](../../model/next_fields.py) · [transfer.md](transfer.md)
