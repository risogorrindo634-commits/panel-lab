# `WM-Contract v1`：数据交付包、内存张量与合流接口规范

- **版本**：`1.0`
- **文档定位**：本文档是 `WM-Contract v1` 的**可执行技术与接口协议规范**，面向数据治理工厂研发与 RSI 实验平台研发，逐层定义磁盘交付格式、三轨张量契约、硬契约边界 The Seam、跨项目主干合流包 `CoreArtifact` 与六条自动化防泄漏红线。
- **配套文档**：
  - 顶层系统框架、双核心平台边界与世界模型核心架构见 [ARCHITECTURE.md](ARCHITECTURE.md)；
  - 数据集双池规划、8 项数据质量化验门禁、四项科研验收基准与从零落地路线见 [BENCHMARK.md](BENCHMARK.md)。

---

## 1. 第 0 层：只读成品包交付契约（`BundleManifest` + `safetensors_v1`）

第 0 层是**数据治理工厂 → RSI 实验平台**之间唯一的磁盘数据边界，代码实现见 [bundle.py](bundle.py)。

### 1.1 双层存储分工

- **中间治理层（数据治理工厂内部）**：采用 **Parquet / Arrow**（高压缩比列式存储，适配 DuckDB / Polars / SQL 高速清洗、化验体检与统计分析）。
- **只读成品交付包（交付给 RSI 实验平台）**：统一采用 **`safetensors_v1` 分片**（原生支持 3D/4D 规则张量、OS 级零拷贝 `mmap` 按需切片防 OOM、零 `pickle` 反序列化风险；且数据治理工厂可用纯 `safetensors.numpy` **零 PyTorch 依赖**写出与训练侧 100% 字节等价的文件）。

### 1.2 标准目录布局（物理隔离 + 220 任务懒加载 + 共享向量查表）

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
  entity_tables/                       # 可选：千万级实体高维外部语义向量共享查表（避免逐事件拷贝膨胀）
    <slot_id>.safetensors              # 键 embeddings: [V, D_ext]，metadata 含 slot_id、provenance 与 ext_emb_cutoff
  entity_state_tables/                 # 可选：严格因果（<= anchor_step）的实体/创作者群体供给与动量状态表
    <slot_id>.safetensors              # 键 states: [V, T_steps, D_state]，metadata 含 slot_id 与 max_step_cutoff
```

### 1.3 大规模外部语义向量与因果实体群体状态约定

- **外部语义向量（`entity_tables/`）**：
  - 小规模探针或低维语义向量可直接内联写入事件分片键 `track_e.ext_emb [N, T, M, D_ext]`；
  - 当实体词表达百万/千万级且外部语义向量维度较高（如 32–768 维）时，**必须采用 `entity_tables/<slot_id>.safetensors` 共享查表模式**（推荐 `fp16` / `bf16`），通过 `write_entity_table(..., provenance=...)` 写入并在训练/推理侧用 `load_entity_table()` 传入 `EntityEncoder(..., external_tables=...)` 在线查表（此时 `TrackE.ext_emb` 可为 `None`，仍受 `ext_emb_cutoff <= anchor_step` 保护）；
  - 每个向量表必须声明来源 `provenance ∈ {"pure_content", "causal_cutoff_cf"}`，严禁使用跨未来窗口拟合的全量协同过滤/SVD 向量。
- **因果实体群体状态（`entity_state_tables/` 与 `TrackE.entity_state`）**：
  - 为在严格遵守红线 4（模型前向零跨用户算子）的前提下保留创作者/物品供给侧动态（如 $\le t$ 窗口内的创作者上新频次、群体活跃度与短期动量），数据治理工厂可按截止期 `max_step_cutoff <= anchor_step` 预计算群体状态并写入 `entity_state_tables/<slot_id>.safetensors`（键 `states [V, T_steps, D_state]`）或直接随事件写入 `TrackE.entity_state [B, T, M, D_state]` 与 `entity_state_valid`；
  - 所有源数据中的全量统计泄漏列（例如跨完整训练/验证/测试窗口计算的全局交互排名 `train_interactions_rank`）必须在 `DomainSpec.forbidden_source_cols` 与 `BundleManifest.forbidden_source_cols_audit` 中显式登记剔除，并确保绝不出现在已导出列清单中。

### 1.4 不可变清单校验门禁

消费方读取成品包前必须调用 `validate_bundle_manifest(bundle_root, verify_checksums=True)`，自动校验：
1. `contract_version`、`storage_format == "safetensors_v1"` 与非空 `license_id`；
2. `domain_spec.json` 实时计算的 `schema_fingerprint` 与清单记录一致；
3. `features/`、`label_vault/`、`entity_tables/`、`entity_state_tables/` 全部登记文件的字节大小与 SHA256，以及 `entity_tables` 的合法 `provenance` 声明；
4. `forbidden_source_cols` 与 `forbidden_source_cols_audit` 审计一致性（已禁源列绝不能出现在导出列中）；
5. 若 `k_core_audit.forbid_churn_tasks == True`，自动阻断任何流失类任务（`churn` / `lapse` / `attrition`）。

---

## 2. 第 1 层：三级兼容阶梯与三轨内存批契约（`EventStateBatch`）

第 1 层定义数据读入训练与仿真引擎后的标准内存张量契约，代码实现见 [schema.py](schema.py)。

### 2.1 三级向下兼容阶梯（Tier-0 / Tier-1 / Tier-2）

**同一共享主干 `WorldModelCore` 必须零改动兼容全部三档输入。**

| 层级 | 定义 | 开启轨道与形状 | 典型输入形态 | 严禁的反模式 |
| :--- | :--- | :--- | :--- | :--- |
| **Tier-0**<br>纯面板兼容档 | 单步规整宽表（无步内子序列、无事件流） | Track S（`L_sub = 1`）+ 可选 Track C；Track E 为 `None` | 月账单宽表、周期汇总面板基线 | 禁止在 `WorldModelCore` 中硬编码列数或字段组数 |
| **Tier-1**<br>步内多粒度档 | 粗时钟步内保留细粒度子步时序（如周内 7 天） | Track S（`L_sub > 1`）+ 可选 Track C；Track E 为 `None` | 周内逐日序列、多粒度纯数值消融 | **禁止拍扁成 `7×F` 静态宽表列，禁止为单域外挂专用卷积旁路** |
| **Tier-2**<br>完整事件-状态档 | 连续状态 + 原生高基数离散实体事件流 + 上下文 | Track S（可选，`L_sub >= 1`）+ Track E（`M >= 1`）+ Track C（可选） | 高频交易/点击/曝光事件流、完整多模态行为底座 | **禁止离线预训练实体向量后按日取均值伪装成普通数值列塞进 Track S** |

> 在 **Tier-2** 中允许 `Track S` 为空（纯事件流数据集不构造手工宽表时），但 `Track S` 与 `Track E` 不能同时为空。

### 2.2 批级公共字段与多锚点支持

所有样本沿相对时钟步轴 $t = 0, \dots, T-1$ 对齐（`step_unit ∈ {"day", "week", "month"}`）：
- `domain_id: str`（仅用于日志与多域路由审计，**禁止进入 `WorldModelCore` 条件分支**）
- `anchor_step: int64 [B]`（**逐样本锚点周期号**，单锚点批可用 `make_anchor_steps()` 构造；原生支持多期滑窗混批）
- `step_ids: int64 [B, T]`（严格递增，有效步满足 `step_ids[b, t] <= anchor_step[b]`）
- `step_delta_t: float32 [B, T]`（非负步长跨度，支持变间隔/缺期）
- `step_present: bool [B, T]` 与 `pad_mask: bool [B]`（有效步掩码 `step_valid = step_present & pad_mask[:, None]`）
- `spec: DomainSpec`（含匿名列定义、`exposure_observability`、`backfilled` 与确定性 `schema_fingerprint`）

### 2.3 三轨标准张量

- **Track S（`TrackS` · 连续状态轨）**：
  - `numeric [B, T, L_sub, F_num]`（无效位置强制置 `0.0`）、`numeric_valid [B, T, L_sub, F_num]`、`sub_step_present [B, T, L_sub]`；
  - 可选 `categorical [B, T, L_sub, F_cat]`（缺席或填充位置填 `n_values`）；
  - 可选 `hist_labels / hist_label_valid [B, T, F_hist]`（凡 `step_ids + reveal_lag > anchor_step` 处必须遮蔽为 `False` 且数值置 `0.0`）。
- **Track E（`TrackE` · 离散实体事件轨）**：
  - 定长 `M` 条/步：`event_mask [B, T, M]`、`event_type [B, T, M]`（`0` 为 padding，真实事件 `>= 1`）、`sub_step_offset [B, T, M]`（`[0, 1]` 区间且步内升序）、`entity_ids [B, T, M, E_slots]`、`num_attrs / attr_valid [B, T, M, F_e]`、`is_passive [B, T, M]`；
  - 可选步级 `passive_observed [B, T]`：与 `DomainSpec.exposure_observability` 强一致校验（`none` 时严禁出现被动曝光，`passive_observed=False` 步严禁出现 `is_passive=True`）；
  - 可选内联 `ext_emb [B, T, M, D_ext]` + `ext_emb_cutoff`（标量或 `[B]`，严格满足 `<= anchor_step`）；当采用 `entity_tables/` 在线查表模式时，允许 `ext_emb=None` 而仅保留 `ext_emb_cutoff` 与 `spec.event_ext_emb_dim > 0`；
  - 可选因果实体群体状态 `entity_state [B, T, M, D_state]` 与 `entity_state_valid [B, T, M, D_state]`（无效位强制置 `0.0`，对应 `spec.event_entity_state_dim`）；
  - 可选连续事件间隔 `event_delta_t [B, T, M]`（非负浮点，无效事件位强制置 `0.0`，用于连续时间点过程 `neural_tpp` 与精细脉冲编码）；
  - **高密事件裁剪规范（`pack_events_with_priority`）**：单步事件超过 `M` 条时，严禁简单时间截断或随机丢弃，必须按通道策略 `EventChannelPolicy` 的 `priority`（高意图主动事件优先保底）、`dedup_passive`（被动曝光按实体去重）与 `max_quota`（通道配额上限）裁剪，裁剪完成后按 `sub_step_offset` 升序排列。
- **Track C（`TrackC` · 慢变/环境上下文轨）**：
  - `context_num / context_valid [B, T_or_1, F_c]` 与可选 `context_cat [B, T_or_1, F_cc]`；
  - 静态/慢变列严格满足 `available_at <= anchor_step` 并通过 `DomainSpec.backfilled` 回填审计。

---

## 3. 第 2/3 层：The Seam 与跨项目合流交付协议（`CoreArtifact`）

代码实现见 [seam.py](seam.py) 与 [artifact.py](artifact.py)。

### 3.1 硬契约边界（The Seam：`SeamTensor`）

- 任何 `DomainFrontEnd` 实现 `forward(batch: EventStateBatch) -> SeamTensor`，输出：
  - 必选宏观轨：`tokens: [B, T, K, d]`（固定槽数 $K$，彻底切断与输入列数/字段组数的耦合）；
  - **`state_slot_index == K - 1`（全局硬约定）**：每步末槽固定承载全局用户状态摘要 `[STATE_t]`；
  - **缺席步处理模式（`absence_mode`）**：
    - `absence_mode == "continuous"`（推荐默认）：真实用户（`pad_mask=True`）的缺席步（`step_present=False`）允许承载可学习缺席嵌入与连续时间编码，**仅 `pad_mask == False` 的样本填充行必须严格清零**；
    - `absence_mode == "zero_absent"`（兼容模式）：所有 `step_valid == False` 的步，其 `tokens` 必须严格清零；
  - **可选事件原生轨（Event-Native Seam）**：当 `DomainFrontEnd(..., preserve_event_stream=True)` 且输入含 `TrackE` 时，额外透传 `event_tokens [B, L_e, d]`、`event_valid [B, L_e]`（无效事件位严格清零）与 `event_time [B, L_e]`，支持主干内因果事件层建模及 `entity_ranking` 任务头的目标-历史交叉注意力检索；
  - 携带 `schema_fingerprint` 与归一化统计指纹 `stats_fingerprint`。
- 标准顶层参数组命名：`PARAM_GROUPS = ("frontend", "core", "pretext", "readout", "head")`。
- `WorldModelCore` 抽象签名：`forward(seam: SeamTensor) -> SeamTensor`（宏观轨与事件轨均同形输出、严格因果、显式消费 `step_delta_t`、零跨用户算子、无动态控制流）。

### 3.2 跨项目主干合流交付包（`CoreArtifact`）

任何遵循 `WM-Contract v1` 的独立项目导出共享主干时，统一调用 `save_core_artifact()` 产出：

```text
<core_artifact_dir>/
  core_manifest.json          # arch_name, d_model, num_slots(K), state_slot_index(K-1), layers, heads, core_fingerprint, trained_domains, license_id, SHA256
  core.safetensors            # 仅含 WorldModelCore 纯权重（零 frontend/head/pickle）
  golden_seam.safetensors     # 黄金输入 SeamTensor + 期望输出 tokens（跨仓数值对账基线）
```

合流接收方调用 `validate_core_artifact(artifact_dir, core_builder=..., verify_checksums=True)` 自动完成三道门禁：
1. `core_fingerprint` 与全文件 SHA256 校验；
2. 目标项目主干实例 `load_state_dict(..., strict=True)` 零缺键零多键校验；
3. 输入 `golden_seam.safetensors` 验证前向输出与导出方在 `atol=1e-4, rtol=1e-4` 内逐元素一致。

---

## 4. 第 4 层：四件套预训练与相对视野任务协议

### 4.1 预训练目标自动启停协议（`PretextMaskPlan.from_batch`）

| 目标名 | 自动启用判定条件 |
| :--- | :--- |
| `state_dist` | `batch.track_s is not None` 且连续数值列非空 |
| `future_entity` | `batch.track_e is not None` 且实体槽非空 |
| `latent_jepa` | 恒为 `True`（全 Tier 通用） |
| `cross_track_recon` | 同时存在 ≥2 条轨道，或 `Track S` 含 ≥2 个字段组 |
| `in_window_ratio` | `batch.track_s is not None`、连续数值列非空且 `T >= 4` |
| `neural_tpp` | `batch.track_e is not None` 且提供 `event_delta_t` |
| `next_content_emb` | `batch.track_e is not None` 且 `spec.event_ext_emb_dim > 0` |

### 4.2 相对视野任务协议（`TaskSpec` + `SupervisionBundle`）

- 5 类标准任务头：`binary`、`multiclass`、`continuous_dist`、`entity_ranking`、`uplift`（与契约 1.13 草案 `02 §10` 五种输出形式对齐）；
- 统一采用相对偏移视野：`label_start_offset >= 1`、`label_end_offset >= label_start_offset`、`reveal_lag >= label_end_offset`，同一 `TaskSpec` 可跨全部滑窗锚点复用（非均匀窗口可在 `TaskTarget` 中逐样本提供 `label_start / label_end / available_at`）；
- 显式声明决策模式 `decision_mode ∈ {"autonomous", "conditioned"}`、标签来源 `label_origin ∈ {"native", "derived"}` 与正交网格因子 `task_factors`。

---

## 5. 六条不可妥协的工程与防泄漏红线

每条红线均由 [validator.py](validator.py)、[bundle.py](bundle.py) 与 [artifact.py](artifact.py) 自动执行，违规直接抛出 `ContractViolation`：

| 编号 | 红线名称 | 自动化校验规则 |
| :--- | :--- | :--- |
| **红线 1** | **严格因果截止期** | 逐样本核验 `step_ids <= anchor_step`、`step_ids + reveal_lag <= anchor_step`、`ext_emb_cutoff <= anchor_step`、`TrackC.available_at <= anchor_step`、`label_start > anchor_step`、`available_at >= label_end` |
| **红线 2** | **无标签主干隔离** | 磁盘端 `features/` 与 `label_vault/` 物理隔离；内存端 `EventStateBatch` 严禁挂载任何目标标签属性（`label` / `labels` / `target` / `targets` / `y` / `supervision`） |
| **红线 3** | **四态缺失与曝光解耦** | 全轨显式 `valid / present / passive_observed` 掩码，缺失位置数值强制 `0.0`，未知历史标签绝不填作负例 `0`，未观测曝光绝不伪装为零曝光 |
| **红线 4** | **零跨用户算子** | `validate_user_independence` 强制校验任意微批切片与用户行置换下前向输出逐位数值等价，拦截 BatchNorm 等跨用户泄漏 |
| **红线 5** | **静态 Shape 与有限数值** | 输入与中间张量定长、零 NaN/Inf，模型前向无动态控制流 |
| **红线 6** | **指纹、完整性与治理台账绑定** | 强制校验 `schema_fingerprint`、`stats_fingerprint`、`core_fingerprint`、全文件 SHA256、`license_id`、`backfilled` 与 `k_core_audit` |
