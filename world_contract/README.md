# `world_contract/` — `WM-Contract v1` 统一用户行为世界模型架构与契约包

本目录是**统一用户行为世界模型（World Model, WM）**的独立架构蓝图与可执行契约包（**`WM-Contract v1`**），同时规范：
- **顶层架构蓝图**：数据治理工厂 ↔ RSI 实验平台双核心系统边界、世界模型四段式核心架构、跨行业语义桥梁、三阶段训练与跨项目合流治理；
- **可执行数据与接口契约**：第 0 层 `safetensors_v1` 只读成品包（含共享外部语义表 `entity_tables/` 与因果实体群体状态表 `entity_state_tables/`）、第 1 层三轨多锚点内存批、第 2/3 层双粒度 The Seam（宏观状态槽 + 可选事件原生流 `Event-Native Seam` + `continuous` 连续缺席演化）与 `CoreArtifact` 跨项目权重对账、第 4 层扩展预训练协议（含 `in_window_ratio` / `neural_tpp` / `next_content_emb`）与 22→220 相对视野任务协议；
- **科研与数据基准**：双池数据集体系、Gate 1 信号天花板前置探针、8 项数据质量化验门禁、四项科研验收宪法与从零启动合流路线。

## 独立复用与一键自检

- **零外部仓依赖**：仅依赖 Python 标准库、`torch` 与 `safetensors`；包内全部采用相对导入。
- **拿出去即用**：将整个 `world_contract/` 目录原样复制到任意数据治理工厂或 RSI 实验平台仓库（顶层或任意子包均可），直接执行一键自检即可验证全套契约与合流门禁：

```bash
python -m world_contract.self_check
```

> 若数据治理工厂侧不希望安装 PyTorch，可使用纯 `safetensors.numpy` 按 [SPEC.md](SPEC.md) 第 1–2 章规定的键名、dtype 与 shape 写出字节完全等价的 `.safetensors` 成品包。

## 三层文档与代码清单

建议按 **`ARCHITECTURE.md` → `SPEC.md` → `BENCHMARK.md`** 的顺序阅读：

| 文件 | 层级 / 作用 |
| :--- | :--- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | **顶层架构蓝图**：第一性原理、数据治理工厂 ↔ RSI 实验平台双核心架构与防作弊边界、世界模型四段式架构、跨行业语义桥梁、三阶段训练与 Scaling、跨项目合流冻结区 vs 创新区 |
| [SPEC.md](SPEC.md) | **可执行接口与数据契约**：第 0 层 `safetensors_v1` 成品包与 `entity_tables`、第 1 层 Tier-0/1/2 与三轨张量、第 2/3 层 The Seam 与 `CoreArtifact` 对账协议、第 4 层预训练与任务接口、6 条工程红线 |
| [BENCHMARK.md](BENCHMARK.md) | **数据集基准与验收宪法**：「宽进严出」双池数据集体系、数据治理工厂 8 项质量硬门禁、RSI 实验平台 4 项不可妥协科研验收标准、新项目从零启动四步合流路线图 |
| [schema.py](schema.py) | 核心数据结构：`DomainSpec`、`TrackS`、`TrackE`（含 `passive_observed`）、`TrackC`、`EventStateBatch`（多锚点 `anchor_step [B]`）、`SeamTensor`、相对视野 `TaskSpec`、`SupervisionBundle`、`PretextMaskPlan`、`pack_events_with_priority` |
| [bundle.py](bundle.py) | 第 0 层只读成品包契约：`BundleManifest`、`SplitManifest`、`EntityTableEntry`、`KCoreAudit`、`FileChecksum`、`write_bundle_split`、`write_entity_table`、`validate_bundle_manifest`（SHA256、许可、k-core 流失禁令与指纹校验） |
| [validator.py](validator.py) | 严格张量与边界校验器（违规直接抛 `ContractViolation`）：多锚点因果防泄漏、无标签隔离、四态缺失/曝光可见度校验、The Seam 校验、零跨用户算子验证器 `validate_user_independence` |
| [seam.py](seam.py) | 标准参数组 `PARAM_GROUPS`、`DomainFrontEnd` / `WorldModelCore` 抽象基类，以及可运行的轻量参考实现（`ReferenceFrontEnd`、`ReferenceWorldModelCore`、`ReferenceTaskHead`） |
| [artifact.py](artifact.py) | 跨项目主干权重交付与合流对账协议：`CoreManifest`、`compute_core_fingerprint`、`save_core_artifact`、`validate_core_artifact`（`core.safetensors` + `golden_seam.safetensors` 跨仓数值对账） |
| [self_check.py](self_check.py) | 零外部依赖一键自检脚本，覆盖跨 Tier 共享主干、多锚点、配额裁剪、零跨用户算子、第 0 层成品包与 `CoreArtifact` 合流对账 |
