# `WM-Contract v1`：统一用户行为世界模型数据、交付包与架构合流契约

- **版本**：`1.0`
- **适用对象**：独立数据工厂（Data Factory）、多行业公开/私有行为数据集接入方、统一行为世界模型（WM）预训练与下游微调训练仓。
- **独立性保证**：本目录（`world_contract/`）仅依赖 Python 标准库、PyTorch 与 `safetensors`，包内全部使用相对导入，**零外部仓库依赖**。任何新项目只需将本目录整体复制过去、遵循本规范开发，即可从零跑通完整路线，并在未来与其他遵循 `WM-Contract v1` 的项目实现**数据包互读、共享主干权重无损互插合流**。

---

## 0. 项目愿景与第一性原理

### 0.1 我们为什么建统一行为世界模型（WM）？

传统面向单一业务或单一表格的建模方式存在两个结构性天花板：
1. **单域样本与信号天花板**：仅依赖单域宽表或几百万用户的手工汇总特征，模型看不到细粒度时序脉冲与高基数实体交互，难以学到可迁移的用户动态规律；
2. **交付与复用天花板**：每个场景各自写一套特征宽表、一套临时旁路和一套任务入口，不同团队训出的模型无法共享主干、无法跨任务和跨行业迁移。

**WM 项目的终极愿景**，是训练一套**统一的多模态用户行为世界模型（共享主干 `WorldModelCore`）**，学习的不是某个数据集上的表层动作映射，而是**「用户在历史行为与外部环境共同作用下形成决策的通用规律」**：

> **`历史行为 + 可观测环境 -> 用户内在状态 ->（自然环境 / 施加的新刺激）-> 用户决策`**

具体覆盖两类核心决策形态：
- **自然环境下的自主决策（`autonomous`）**：流失/留存、转化/购买、活跃/消费强度变化、状态跃迁、违约等（二分类、多分类、连续未来轨迹分布）；
- **给定新刺激下的条件决策（`conditioned`）**：给定推荐曝光、营销触达或候选实体集合，用户的接受、点击、忽略、拒绝与排序偏好（候选实体推荐排序）。

### 0.2 核心设计原则（避开两种「假统一」陷阱）

> **让独立数据工厂与训练主仓仅通过一份唯一契约对接，使同一套世界模型主干（`WorldModelCore`）、预训练四件套（`pretext`）与下游任务协议（`TaskSpec`），无需改动主干代码，就能无损吃进从“纯周期宽表”到“步内多粒度序列”再到“千万级离散实体事件流”的全部用户行为数据。**

必须坚决避开两种「假统一」反模式：
1. **禁止暴力事件化**：不把百余列规整连续状态强行拆成上万个稀疏事件 token（会打爆显存，且破坏连续数值分箱编码在数值敏感任务上的强表达力）。
2. **禁止暴力宽表化**：不把细粒度步内序列拍扁成 `7×F` 静态宽表列，也不把高基数离散实体事件（商品、视频、曲目、套餐、商户、渠道）压成静态计数列或离线冻结的日均值向量塞回宽表。

---

## 1. 五层总体架构

```mermaid
flowchart TB
    subgraph L0["第 0 层：独立数据工厂与只读成品包交付契约 BundleManifest（数据工厂 -> 训练仓唯一磁盘边界）"]
        DF["独立数据工厂（中间治理层 Parquet/Arrow）<br/>清洗 / 主键对齐 / 多期切窗 / 回填与 k-core 体检 / 许可台账"]
        PKG["不可变只读成品包（safetensors_v1）<br/>domain_spec.json + bundle_manifest.json (全文件 SHA256)<br/>features/&lt;split&gt;/shard_*.safetensors ｜ label_vault/&lt;split&gt;/&lt;task&gt;/shard_*.safetensors ｜ entity_tables/?"]
        DF --> PKG
    end

    subgraph L1["第 1 层：三轨内存批契约 EventStateBatch（严格无目标标签，支持逐样本多锚点 anchor_step [B]）"]
        S["Track S · 连续状态轨<br/>[B, T, L_sub, F_num] + 显式缺失 mask + 可选枚举 + 可选历史标签"]
        E["Track E · 离散实体事件轨<br/>[B, T, M, ...]：event_type, offset, entity_ids, attrs, is_passive, passive_observed?, ext_emb?"]
        C["Track C · 慢变/环境上下文轨<br/>严格因果静态/慢变属性、慢变实体、日历节律"]
    end

    subgraph L2["第 2 层：域适配层 DomainFrontEnd（数据域相关，隔离列数/实体/粒度/曝光可见度差异）"]
        ENC["连续值 PLE / 枚举编码 + 三模式 EntityEncoder (id | hash_rq | ext_emb) + 步级环境可见度编码"]
        AGG["步内局部聚合器 IntraStepAggregator<br/>将步内任意长度 S + E + C 压缩为定长 K 个步态摘要槽"]
    end

    SEAM["════════════ 硬契约边界（The Seam）：SeamTensor [B, T, K, d]，末槽 K-1 固定为 [STATE_t] ════════════"]

    subgraph L3["第 3 层：共享世界模型主干 WorldModelCore & 跨项目合流包 CoreArtifact（100% 领域无关）"]
        CORE["严格因果跨期主干（输入输出同形 [B, T, K, d] -> [B, T, K, d]，零跨用户算子）<br/>导出 core.safetensors + core_manifest.json + golden_seam.safetensors 跨仓数值对账"]
    end

    subgraph L4["第 4 层：统一预训练与任务接口（独立 SupervisionBundle，与输入批物理隔离）"]
        PT["四件套预训练目标（按轨自动开关）<br/>① state_dist (S)  ② future_entity (E)  ③ latent_jepa (通用)  ④ cross_track_recon (多轨)"]
        DS["相对视野 TaskSpec 协议（22->220 正交网格 + native/derived 分账 + autonomous/conditioned 解耦）<br/>binary / multiclass / continuous_dist ｜ entity_ranking"]
    end

    PKG --> S
    PKG --> E
    PKG --> C
    S --> ENC
    E --> ENC
    C --> ENC
    ENC --> AGG
    AGG --> SEAM
    SEAM --> CORE
    CORE --> PT
    CORE --> DS
```

---

## 2. 数据集体系与数据质量门禁

### 2.1 「宽进严出」双池数据集体系

为兼顾**大规模预训练多样性**与**科研评测严谨性**，数据集建设遵循双池结构：

1. **核心验收池（严出，首批 8 个，覆盖多行业、多粒度与多决策形态）**：
   - **4 个主力综合集**：
     - **`Yambda`**：5 秒精度、均值 ~4,800 条/人、区分用户自主行为与推荐驱动；用于**同一数据上严格验证 Tier-0 → Tier-1 → Tier-2 逐阶升级**及主/被动解耦。
     - **`T-ECD`**：5 个业务域、1,300+ 天、多表结构（存在时间戳抖动）；用于周/月双轨、多期严格时间外（OOT）验证、跨业务域建模与 **22→220 多任务正交扩展**。
     - **`Sber MBD`**：真实日期精确时间戳、多模态、自带按月多产品购买原生标签；用于真实商业转化、日历节律与 22+ 原生多任务验证。
     - **`VK-LSVD`**：含未点击曝光与 7 种正负反馈、周粒度高密事件流；用于被动曝光去重配额裁剪、正负反馈与候选排序验证。
   - **2 个纯宽表基石**：
     - **`AmEx`**：188 匿名数值列 × 13 期月账单、缺失丰富；用于验证宽表无损压缩与纯单网挑战强 GBDT 上限。
     - **`Freddie Mac`**：20+ 年干净逐月逾期状态序列；用于超长程状态转移与跨宏观周期漂移验证（窄特征，不作超越强树主战场）。
   - **2 个专项集**：
     - **`KKBox`**：订阅/续费/到期/流失全过程；**必须剔除近泄漏强开关**（如自动续费标志，规避树 ~0.99 虚假天花板），专注非自动续费流失、提前预警与多任务。
     - **`MerRec`**：6 步电商漏斗、秒级真实时间（仅 6 个月）；只做漏斗优先级与实体排序专项，不做长程 OOT。
   - **明确排除**：`EB-NeRD`（仅 6 周且为实时热点新闻冷启动，不适合多步用户内在状态演化）。
2. **扩展燃料池（宽进，目标 20–50+ 个多行业数据集）**：
   - 凡满足「稳定用户 ID + 明确时间先后 + 无未来泄漏 + 许可合规」的公开或合规行为数据（电商/零售交易流、金融多表、泛娱乐/随机曝光流、时空/社区事件流等）均可按配置批量清洗入库，用于大规模自监督预训练与多任务扩展；
   - **强制保留未参与预训练的留出域（Held-out Domains）**，专门用于检验真实跨领域泛化能力。

### 2.2 数据入库与发布的 8 项质量硬要求（不达标即阻断发布）

任何数据集在数据工厂产出只读成品包前，必须逐项通过以下数据质量体检：

1. **主体连续性与主键对齐**：跨多表、跨周期的用户主键必须经过确定性哈希与覆盖率核验；训练/测试切分必须按用户主键隔离（或严格时间外切分），严禁同一用户跨越 `train`/`test` 同一锚点。
2. **时间单调与抖动治理**：所有时钟步 `step_ids` 严格递增；对于含时间戳抖动的数据源（如 `T-ECD`），须在数据工厂内完成确定性归桶与边界清洗，并在审计报告中记录抖动范围。
3. **四态缺失严格解耦**：彻底区分 ① 步缺席（`step_present=False`）、② 单元级缺失（`valid=False`，对应数值强制填 `0.0`）、③ 真实观测值 `0.0`、④ 曝光未观测（`passive_observed=False`）。未知或未揭晓的历史标签严禁伪装成负例 `0`。
4. **全量回填列自动体检（`backfilled` 审计）**：自动扫描并识别按最新快照回填到历史周期的静态/慢变属性（如历史账期里出现了未来才更新的画像或状态），强制采取 `dropped`（整列剔除）或 `lagged`（按严格因果滞后 `lag_steps` 读取），并逐列登记到 `DomainSpec.backfilled`。
5. **k-core 幸存者偏差门禁（`k_core_audit`）**：自动检测开源数据集是否经过 k-core（如 5-core）过滤。若存在幸存者偏差，必须设置 `is_k_core_filtered=True`、`k_min` 与 `forbid_churn_tasks=True`；契约校验器将自动拦截在该数据集上构造的任何流失类任务（`churn` / `lapse` / `attrition`）。
6. **环境可见度诚实表达（`exposure_observability`）**：绝不把“数据源未采集曝光日志”硬填成“零曝光”。每个域必须诚实声明 `"none" | "passive_logged" | "randomized"`，并与步级 `passive_observed` 及任务 `decision_mode` 强一致性校验。
7. **22→220 正交多任务网格与原生/派生分账**：
   - 多任务扩展必须按「业务域 × 目标/品类 × 行为类型 × 时间视野」等正交因子结构化展开（写入 `TaskSpec.task_factors`），**禁止用同一指标的不同阈值变体凑任务数量**；
   - 燃料池允许按统一模板派生代理任务（`label_origin="derived"`），但**最终验收报告必须与第三方原生真实标签（`label_origin="native"`）严格分账**，禁止只靠自造代理任务宣称有效。
8. **许可证台账与不可变指纹归档**：每个成品包必须登记非空 `license_id`、原始源文件 `raw_source_sha256` 与全部成品分片 SHA256，一经发布即不可变（修改必须发布新版本目录）。

---

## 3. 第 0 层：只读成品包交付契约（`BundleManifest` + `safetensors_v1`）

### 3.1 双层存储分工（为什么不用单一格式？）

- **中间治理层（数据工厂内部）**：采用 **Parquet / Arrow**（列式压缩体积小，支持 DuckDB / Polars / SQL 高速清洗、体检与统计查数）。
- **最终只读交付包（交付给训练主仓）**：统一采用 **`safetensors_v1` 分片**（原生支持 3D/4D 规则张量、OS 级零拷贝 `mmap` 切片防止大数据集 OOM、零 `pickle` 代码执行风险；且数据工厂可用纯 `safetensors.numpy` **零 PyTorch 依赖**写出与训练侧 100% 字节等价的文件）。

### 3.2 标准目录布局（物理隔离 + 220 任务懒加载 + 共享向量查表）

```text
<bundle_root>/
  domain_spec.json                     # DomainSpec 权威结构定义（全 split 共享同一 schema_fingerprint）
  bundle_manifest.json                 # BundleManifest（不可变交付清单：许可、k-core 审计、全文件 SHA256）
  features/
    <split>/                           # pretrain / train / val / test / oot_*
      shard_00000.safetensors          # 纯张量分片（独立底层存储，无共享内存视图）
      shard_00000.ids.json             # 本分片 user_ids（纯 JSON 字符串列表）
  label_vault/                         # 与 features/ 物理隔离；pretrain split 不产出 label_vault
    <split>/
      tasks.json                       # 全部 TaskSpec 定义
      <task_name>/                     # 按任务分目录存放，支持 22->220 任务按子集懒加载
        shard_00000.safetensors        # anchor_step, values, valid_mask, 可选 candidate_* 与逐样本窗口
  entity_tables/                       # 可选：千万级实体高维外部语义向量共享查表（避免逐事件重复拷贝膨胀）
    <slot_id>.safetensors              # 键 embeddings: [V, D_ext]，metadata 含 slot_id 与 ext_emb_cutoff
```

> **大规模 `ext_emb` 存储约定**：小规模探针或低维向量可直接内联写入 `track_e.ext_emb [N, T, M, D_ext]`；当实体词表达百万/千万级且向量维度较高（如 128–768 维）时，**必须使用 `entity_tables/<slot_id>.safetensors` 共享查表模式**（`fp16`/`bf16`），通过 `write_entity_table()` 登记到 `bundle_manifest.json` 并受 SHA256 与 `ext_emb_cutoff` 保护，可节省 90% 以上磁盘与 IO。

---

## 4. 三级能力演进阶梯与第 1 层三轨契约（`EventStateBatch`）

### 4.1 三级向下兼容阶梯（Tier-0 / Tier-1 / Tier-2）

**同一共享主干 `WorldModelCore` 必须零改动兼容全部三档数据。**

| 层级 | 定义 | 开启轨道与形状 | 典型数据 | 严禁的反模式 |
| :--- | :--- | :--- | :--- | :--- |
| **Tier-0**<br>纯面板兼容档 | 单步规整宽表（无步内子序列、无事件流） | Track S（`L_sub = 1`）+ 可选 Track C；Track E 为 `None` | `AmEx`、`Freddie Mac`、周期宽表基线 | 禁止在 `WorldModelCore` 中硬编码列数或字段组数 |
| **Tier-1**<br>步内多粒度档 | 粗时钟步内保留细粒度子步时序（如周内 7 天） | Track S（`L_sub > 1`）+ 可选 Track C；Track E 为 `None` | `Yambda` 日序列档、多粒度纯数值消融 | **禁止拍扁成 `7×F` 静态宽表列，禁止为单数据集外挂专用卷积旁路** |
| **Tier-2**<br>完整事件-状态档 | 连续状态 + 原生高基数离散实体事件流 + 上下文 | Track S（可选，`L_sub >= 1`）+ Track E（`M >= 1`）+ Track C（可选） | `Yambda`、`VK-LSVD`、`T-ECD`、`Sber MBD`、`KKBox`、`MerRec`、完整多模态底座 | **禁止离线预训练实体向量后按日取均值伪装成普通数值列塞进 Track S** |

> 在 **Tier-2** 中允许 `Track S` 为空（纯事件流数据集不造手工宽表时），但 `Track S` 与 `Track E` 不能同时为空。

### 4.2 批级公共字段与多锚点支持

所有样本沿相对时钟步轴 $t = 0, \dots, T-1$ 对齐（`step_unit ∈ {"day", "week", "month"}`）：
- `domain_id: str`（仅用于日志/审计，**禁止用于模型条件分支**）
- `anchor_step: int64 [B]`（**逐样本锚点周期号**，单锚点可用 `make_anchor_steps()` 构造；原生支持 `T-ECD` / `Freddie Mac` / 大燃料池多期滑窗混批）
- `step_ids: int64 [B, T]`（严格递增，有效步满足 `step_ids[b, t] <= anchor_step[b]`）
- `step_delta_t: float32 [B, T]`（非负步长跨度，支持变间隔/缺期）
- `step_present: bool [B, T]` 与 `pad_mask: bool [B]`（`step_valid = step_present & pad_mask[:, None]`）
- `spec: DomainSpec`（含匿名列定义、`exposure_observability`、`backfilled` 与确定性 `schema_fingerprint`）

### 4.3 三轨标准张量

- **Track S（`TrackS`）**：`numeric [B, T, L_sub, F_num]`（无效处强制 `0.0`）、`numeric_valid [B, T, L_sub, F_num]`、`sub_step_present [B, T, L_sub]`，可选 `categorical [B, T, L_sub, F_cat]`（缺席填 `n_values`）、`hist_labels / hist_label_valid [B, T, F_hist]`（凡 `step_ids + reveal_lag > anchor_step` 处必须遮蔽）。
- **Track E（`TrackE`）**：定长 `M` 条/步，含 `event_mask [B, T, M]`、`event_type [B, T, M]`（`0` 为 padding，真实 `>=1`）、`sub_step_offset [B, T, M]`（`[0, 1]` 步内升序）、`entity_ids [B, T, M, E_slots]`、`num_attrs / attr_valid [B, T, M, F_e]`、`is_passive [B, T, M]`、可选 `passive_observed [B, T]`、可选 `ext_emb [B, T, M, D_ext]` + `ext_emb_cutoff`（标量或 `[B]`，`<= anchor_step`）。
  - **高密事件裁剪（`pack_events_with_priority`）**：超过 `M` 条时严禁尾部截断或随机丢弃，必须按 `EventChannelPolicy` 的 `priority`（主动高意图保底）、`dedup_passive`（去重）与 `max_quota`（被动曝光配额上限）裁剪，裁剪后按 `sub_step_offset` 升序排列。
- **Track C（`TrackC`）**：`context_num / context_valid [B, T_or_1, F_c]` 与可选 `context_cat [B, T_or_1, F_cc]`，严格满足因果截止期与回填审计。

---

## 5. 第 2/3 层：The Seam、多域混训与跨项目合流协议（`CoreArtifact`）

### 5.1 硬契约边界（The Seam：`SeamTensor`）

- 任何域适配层（`DomainFrontEnd`）将输入压缩为定长 `SeamTensor`：
  - `tokens: [B, T, K, d]`（推荐 `K = 4..8`，彻底切断与输入列数/字段组数的耦合）；
  - **`state_slot_index == K - 1`（全局硬约定）**：每步末槽固定为全局步态槽 `[STATE_t]`；
  - 所有 `step_valid == False` 的步，其 `tokens` 必须严格清零；
  - 必须携带 `schema_fingerprint` 与 `stats_fingerprint`。
- **多域混合预训练规范**：不同数据域的 `T / L_sub / M / F_num` 异构，**单个 batch 保持域内同质（domain-homogeneous batch）**；训练侧通过多域温度采样器按 step/rank 调度不同域的 `DomainFrontEnd`，经 The Seam 统一汇入同一个共享 `WorldModelCore` 做梯度累积更新。

### 5.2 标准参数组（`PARAM_GROUPS`）与 `WorldModelCore` 约束

- 顶层参数组统一命名：`("frontend", "core", "pretext", "readout", "head")`；
- `WorldModelCore` 签名：`forward(seam: SeamTensor) -> SeamTensor`（同形输出、严格因果、零跨用户算子、无动态控制流）。

### 5.3 跨项目主干合流交付包（`CoreArtifact`，[`artifact.py`](artifact.py)）

**为确保不同项目、不同代码库独立训练出的 `WorldModelCore` 最终能够无损合流互插**，所有主干导出统一使用 `save_core_artifact()` 产出：

```text
<core_artifact_dir>/
  core_manifest.json          # arch_name, d_model, num_slots(K), state_slot_index(K-1), layers, heads, core_fingerprint, trained_domains, license_id, SHA256
  core.safetensors            # 仅含 WorldModelCore 纯权重（零 frontend/head/pickle）
  golden_seam.safetensors     # 黄金输入 SeamTensor + 期望输出 tokens（供跨项目数值对账）
```

合流方调用 `validate_core_artifact(artifact_dir, core_builder=..., verify_checksums=True)` 自动完成三道合流门禁：
1. SHA256 完整性与 `core_fingerprint` 指纹校验；
2. 目标项目 `WorldModelCore` 执行 `load_state_dict(..., strict=True)` 零缺键零多键校验；
3. 将 `golden_seam.safetensors` 输入目标项目主干，验证前向输出与导出方在 `atol=1e-4` 内逐元素一致。

---

## 6. 第 4 层：四件套预训练目标与相对视野任务协议

### 6.1 四件套预训练目标（`PretextMaskPlan.from_batch` 自动启停）

1. `state_dist`（Track S 非空）：连续状态未来多视野分布预测；
2. `future_entity`（Track E 非空）：过滤被动曝光后的未来主动交互实体预测；
3. `latent_jepa`（全数据通用）：潜空间多步动态预测 + 防塌缩正则；
4. `cross_track_recon`（多轨或 Track S 含 ≥2 组）：步内随机整轨/整字段组遮蔽重建。

### 6.2 相对视野任务协议（`TaskSpec` + `SupervisionBundle`）

- 4 类标准任务头：`binary`、`multiclass`、`continuous_dist`、`entity_ranking`；
- 统一采用相对偏移视野（`label_start_offset >= 1`、`label_end_offset >= label_start_offset`、`reveal_lag >= label_end_offset`），同一 `TaskSpec` 天然跨全部滑窗锚点复用（非均匀窗口可在 `TaskTarget` 逐样本附带 `label_start / label_end / available_at`）；
- 显式声明 `decision_mode ∈ {"autonomous", "conditioned"}`、`label_origin ∈ {"native", "derived"}` 与正交 `task_factors`。

---

## 7. 六条不可妥协的工程与防泄漏红线

每条红线均由 [`validator.py`](validator.py)、[`bundle.py`](bundle.py) 与 [`artifact.py`](artifact.py) 自动执行，违规直接抛 `ContractViolation`：

1. **红线 1 · 严格因果截止期**：逐样本核验 `step_ids <= anchor_step`、`step_ids + reveal_lag <= anchor_step`、`ext_emb_cutoff <= anchor_step`、`TrackC.available_at <= anchor_step`、`label_start > anchor_step`、`available_at >= label_end`。
2. **红线 2 · 无标签主干隔离**：磁盘端 `features/` 与 `label_vault/` 物理隔离；内存端 `EventStateBatch` 严禁挂载任何目标监督属性。
3. **红线 3 · 四态缺失解耦**：全轨显式 `valid / present / passive_observed` 掩码，缺失位置数值强制 `0.0`，未知历史标签绝不填作负例 `0`，未观测曝光绝不伪装为零曝光。
4. **红线 4 · 零跨用户算子**：模型前向在任意微批切片与用户行置换下数值等价（`validate_user_independence` 强制拦截 BatchNorm 等跨用户操作）。
5. **红线 5 · 静态 Shape 与有限数值**：输入张量定长、无 NaN/Inf，模型前向无动态控制流。
6. **红线 6 · 指纹、完整性与治理台账绑定**：强制校验 `schema_fingerprint`、`stats_fingerprint`、`core_fingerprint`、全文件 SHA256、`license_id`、`backfilled` 与 `k_core_audit`。

---

## 8. 四项不可妥协的科研验收基准（Evaluation Constitution）

任何基于 `WM-Contract v1` 构建的数据工程与世界模型训练项目，必须以以下 **4 项硬效果** 作为成败判据（缺一不可）：

1. **预训练的真实净收益**：在**等监督预算**与**等总计算预算**下，预训练模型稳定打赢「不冻结骨干、充分调优、独立种子复验」的同结构随机初始化强对照；并在 `1% / 5% / 10% / 100%` 少样本标签比例下呈现清晰的迁移增益曲线。
2. **纯单网稳定超越同输入强 GBDT**：禁用树融合、树特征与树蒸馏，在同原始输入信息集（允许 GBDT 使用无泄漏通用跨期统计特征作为公平强基线）下，纯神经网络在宽表、稀疏商业转化与高密事件流场景稳定超越强树基线（综合看 AUC / AP / Top-K Lift 及多分类/分布/排序指标）。
3. **统一架构的逐阶提分与多任务扩展无负迁移**：
   - 锁定同一 `WorldModelCore` 结构，输入从 **Tier-0 → Tier-1 → Tier-2** 升级时指标逐阶提升；
   - 任务从单任务扩展到 **22 → 220 正交多任务** 并联合 **行为预测 + 实体排序** 时，共享表征无明显负迁移且稀疏任务获得正迁移；**原生标签与派生代理任务严格分账报告**。
4. **跨周期与跨领域通用泛化**：
   - 同时覆盖周粒度、月粒度与多期严格时间外（OOT）+ 独立锁定期验证；
   - 在大规模燃料池预训练出的共享主干（`CoreArtifact`），仅更换域适配层 `DomainFrontEnd` 迁移到**未见过的留出域（Held-out Domains）**或低阶 Tier-0/1 数据集时，稳定获得相对从头训练的正收益。

---

## 9. 新项目从零启动四步合流路线图（Zero-to-Convergence Guide）

一个全新项目拿到本 `world_contract/` 目录后，按以下 4 个阶段推进即可零偏航完成独立演进并最终合流：

- **Phase 0 · 接入契约与自检（1 天）**：
  - 将 `world_contract/` 复制到新项目，执行 `python -m world_contract.self_check` 验证环境与全部门禁通过；
  - 确立双仓边界：数据工厂（Parquet 治理 → `safetensors_v1` 成品包）与训练仓（消费只读成品包）严格分离。
- **Phase 1 · 2–3 个主力集跑通最小闭环（1–2 周）**：
  - 优先接入 `Yambda`（验 Tier-0→1→2 升级）、`VK-LSVD`（验被动曝光配额裁剪与 `entity_ranking`）及 `Sber MBD` 或 `T-ECD` 其一（验多期 OOT 与原生多任务）；
  - 全量通过 `validate_bundle_manifest(verify_checksums=True)` 与 `validate_batch / validate_supervision / validate_user_independence` 门禁。
- **Phase 2 · 共享主干规模化与 22→220 多任务扩展（3–6 周）**：
  - 按 `PARAM_GROUPS` 实现生产级 `DomainFrontEnd` + 共享 `WorldModelCore` + 四件套 `PretextSuite` + `TaskSuite`；
  - 采用域内同质批 + 多域温度采样梯度累积扩展至全部 8 核验收集 + 20–50+ 扩展燃料池（保留 Held-out Domains），逐项验证第 8 章 4 项硬验收标准。
- **Phase 3 · 导出 `CoreArtifact` 跨项目无损合流**：
  - 导出 `core.safetensors` + `core_manifest.json` + `golden_seam.safetensors`，经双方 `validate_core_artifact(..., core_builder=...)` 数值对账通过后，直接将共享主干 `WorldModelCore` 权重互插迁移至目标业务域或新训练仓。
