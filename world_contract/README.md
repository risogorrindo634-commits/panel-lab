# `world_contract/` — `WM-Contract v1` 统一行为世界模型契约包

本目录是**统一用户行为世界模型（World Model, WM）**的独立契约包（**`WM-Contract v1`**），同时定义：
- **独立数据工厂 → 训练主仓** 的只读成品包交付标准（第 0 层 `safetensors_v1` + `entity_tables` + `BundleManifest`）；
- **域适配层 → 共享世界模型主干** 的内存张量与接口边界（第 1–4 层 `EventStateBatch` / `SeamTensor` / `PretextMaskPlan` / `TaskSpec`）；
- **跨项目共享主干合流** 的权重与黄金向量对账协议（`CoreArtifact`）。

## 独立复用说明

- **零外部仓依赖**：仅依赖 Python 标准库、`torch` 与 `safetensors`；包内全部采用相对导入。
- **拿出去即用**：将整个 `world_contract/` 目录原样复制到任何数据工厂或训练仓库（放在顶层或任意子包下均可），直接运行一键自检即可确认全套契约与合流门禁可用：

```bash
python -m world_contract.self_check
```

> 若数据工厂侧不希望安装 PyTorch，可使用纯 `safetensors.numpy` 按 [SPEC.md](SPEC.md) 第 3–4 章规定的键名、dtype 与 shape 写出字节完全等价的 `.safetensors` 成品包。

## 文件清单

| 文件 | 作用 |
| :--- | :--- |
| [SPEC.md](SPEC.md) | `WM-Contract v1` 完整权威规范：项目愿景、数据集双池体系、8 项数据质量门禁、五层架构、`CoreArtifact` 合流协议、6 条红线、4 项科研验收基准与从零启动四步路线图 |
| [schema.py](schema.py) | 核心数据结构：`DomainSpec`、`TrackS`、`TrackE`（含 `passive_observed`）、`TrackC`、`EventStateBatch`（逐样本多锚点 `anchor_step [B]`）、`SeamTensor`、相对视野 `TaskSpec`、`SupervisionBundle`、`PretextMaskPlan`、`pack_events_with_priority` |
| [bundle.py](bundle.py) | 第 0 层只读成品包契约：`BundleManifest`、`SplitManifest`、`EntityTableEntry`、`KCoreAudit`、`FileChecksum`、`write_bundle_split`、`write_entity_table`、`validate_bundle_manifest`（SHA256、许可、k-core 流失禁令与指纹校验） |
| [validator.py](validator.py) | 严格张量与边界校验器（违规直接抛 `ContractViolation`）：多锚点因果防泄漏、无标签隔离、四态缺失/曝光可见度校验、The Seam 校验、零跨用户算子验证器 `validate_user_independence` |
| [seam.py](seam.py) | 标准参数组 `PARAM_GROUPS`、`DomainFrontEnd` / `WorldModelCore` 抽象基类，以及可运行的轻量参考实现（`ReferenceFrontEnd`、`ReferenceWorldModelCore`、`ReferenceTaskHead`） |
| [artifact.py](artifact.py) | 跨项目主干权重交付与合流对账协议：`CoreManifest`、`compute_core_fingerprint`、`save_core_artifact`、`validate_core_artifact`（`core.safetensors` + `golden_seam.safetensors` 跨仓数值对账） |
| [self_check.py](self_check.py) | 零外部依赖一键自检脚本，覆盖跨 Tier 共享主干、多锚点、配额裁剪、零跨用户算子、第 0 层成品包与 `CoreArtifact` 合流对账 |
