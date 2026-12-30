# panel-lab：契约约束下的用户面板校验、评测与训练

**科研愿景**　探索具有通用行为表征能力和跨任务迁移能力的 Transformer 时序预训练模型，在跨期验证与独立锁定评测中稳定超越强 GBDT 基线。

项目用 Yambda 和 VK 的周期面板研究用户行为，从历史状态学习行为变化，再微调到流失和消费下降等任务。Transformer 是当前的主要探索方向，契约没有限定网络架构，其他神经网络结构同样可以立项和比较。

新研究使用[契约集 1.12](contracts/README.md)，旧结果不得改号追认。任务定义随研究计划登记，现有[公开主任务](doc/research/benchmark.md#预测什么)保持不变。科研挑战要求端到端神经网络模型在每个判定期和独立锁定期，相对冻结强树与同输入强树的绝对 ΔAUC 均严格大于 0.200。迁移和上线分别登记。

正式评测沿用契约术语“纯单网”（[04 §2](contracts/04_research_contract.md#2-纯单网与任务)），指一个可端到端训练的神经网络，用一份发布参数为每个用户给出一个主任务分数。它可以包含多分支、专家路由和自监督预训练，不能借助树模型的输出，也不能集成多个独立模型的预测。

## 从这里开始

- [站点连续研究](doc/algorithms/station.md) 说明分包部署、按完整回传选题、冻结图签收、同一预算清账和三次续接的验收边界。参见[真实反馈只读回放](doc/algorithms/research.md#只读回放)、[事件驱动与开发交接](doc/algorithms/station.md#让完整回传触发下一题)、[决策回放与开发交接](doc/algorithms/station.md#v2-决策回放)、[分级计划和规模矩阵](doc/algorithms/research.md#分级计划和规模矩阵)。
- [AI Agent 科研操作指南](doc/algorithms/research.md) 从多尺度预训练出发，生成 v2 多路微调计划、检查签名快照复用、按证据复核候选并导出独立算法。
- [统一研究登记](doc/algorithms/registry.md) 说明问题、设计、执行、比较和决定的格式、校验规则，以及目标层级怎样推导。
- [算法开发与配方预检](doc/algorithms/README.md) 介绍默认组件、同窗预训练、消融矩阵和签名推理。参见 [RSI 原生搜索](doc/algorithms/search.md)、[主干复用](doc/algorithms/checkpoints.md)和[逐项验收](doc/algorithms/acceptance.md)。[NEXT 迁移规范](doc/algorithms/transfer.md) 配有独立训练器和合成一致性样例。

- [研究手记](https://risogorrindo634-commits.github.io/panel-lab/) 展示公开数据上的并行问题、逐种子证据和决策回放。范围及更新方式见[研究页说明](doc/research/README.md)。
- 开发改动看 [AGENTS.md](AGENTS.md)，合并和发布看 [GOVERNANCE.md](GOVERNANCE.md)。
- 本地验证从 [M9 空跑](M9-START.md#无训练空跑)开始。真实开发研究用[离线安装](DEPLOY.md)和 [M9 启动说明](M9-START.md)，需要独立执行环境和有效授权。
- 模型接口、读取规则与里程碑验收见[技术实现方案](技术实现方案.md)。[历史代码和说明](https://github.com/risogorrindo634-commits/panel-lab/tree/m8-original)仅供复现。

## 本地开发

```bash
python3 -m pip install numpy pandas pyarrow torch safetensors pytest scikit-learn lightgbm
python3 -m tools.check --full
```

完整验收包含环境检查、无跳过测试、合成训练与推理自检、判定样例。CPU 结果不能替代目标机验收。仓库检出缺正式发布附件，仅供开发。

## 目录

| 目录 | 里程碑 | 做什么 |
| --- | --- | --- |
| [`contracts/`](./contracts/) | M0 | 契约集 1.12（00–05）及独立参考（06、07），运行时只读；各版本的变更记录在其 README |
| [`tools/`](./tools/) | M0 | `doctor` 环境自检：依赖白名单、只读挂载、可写白名单、不写死路径、昇腾算子逐项 |
| [`panel_io/`](./panel_io/) | M1 | meta 解析、面板读写、01 §10 的全部校验项、三套互不相同的哈希 |
| [`evaluator/`](./evaluator/) | M2 | AUC/AP/阈值/Top-k lift、配对 bootstrap、判定三前提（含读取记录的签名核对）、σ₀ 与 T、五种结局 |
| [`ledger/`](./ledger/) | M3 | `UsageLedger`：所有面板读取都经过它，`data_usage`（03 §1）用于与启动器签名记录对账 |
| [`adapters/`](./adapters/) | M5、M7 | Yambda 与 VK 周表、单任务面板、训练与推理视图 |
| [`gbdt/`](./gbdt/) | 对照 | 活跃量、树模型及平均秩融合 |
| [`rsi/`](./rsi/) | M9 启动 | 受监督的合成闭环、正式预检、双期评测、谱系预算、回执与草稿核验 |
| [`model/`](./model/) | M4 | 配置与 recipe、批转张量、按位置归一化、`PARAM_GROUPS` 按组继承、训练循环 |
| `train.py` / `predict.py` | M3 | 03 §1 的两个入口；`train_report.json` 与 `predict_report.json` |
| [`launcher/`](launcher/) | 执行 | 核验授权、依赖与租约，隔离输入，签名派发、登记和计费 |
| [`scheduler/`](scheduler/) | M9 | [工作机顺序、任务顺序和忙卡退避](scheduler/queue.json) |
| [`orchestration/`](orchestration/) | M9 | [轮询与续期](orchestration/loops.json)、[公开研究队列和进度交接](orchestration/research_queue.py) |
| [`data_tools/`](data_tools/) | 开发 | [合成面板生成器](data_tools/synth.py)，保留原 `panel-io synth` 命令 |
| [`world_contract/`](world_contract/) | 契约 | `WM-Contract v1` 独立契约包：[架构](world_contract/ARCHITECTURE.md)、[接口规范](world_contract/SPEC.md)、[数据与验收基准](world_contract/BENCHMARK.md)，自检用 `python3 -m world_contract.self_check` |
| [`recipes/`](./recipes/) | M3 | 超参数和训练流程（只有 JSON，白名单里没有 yaml）；`auto/` 留给 M9 |
| [tests/](tests/) | 验收 | 契约样例、反例和端到端检查 |
