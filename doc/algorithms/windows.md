# 真实训练窗的原生搜索与多轮接续

## 一次研究如何推进

训练准备端先按 01 §8–10 核对公开数据，独立冻结数据版本、用途、窗口和人群。下列工具只消费审核过的配置和执行端的回传。研究目标仍是纯单网分别相对两棵强树的提升。开发期 E、J 均为单网。这里的末轮留出只用来选择后续研究问题，不能登记挑战结果。

1. 从目标版本的 `tools.algorithms` 自动发现版本、阶段、参数域和候选空间。登记阶段、算法空间和可执行范围分别展示。
2. 按目标任务展开完整默认值。用 `rsi.native.grid` 逐项搜索和冻结变化。先比对登记配方的模型、训练字段与阶段，再按配方摘要、算法摘要及种子建卡。缺对照、重复配置和任一额外变化均阻断整批。
3. 设备服务独立发现空闲卡，冻结输入与全部任务。宿主逐项核对执行后端、配方、顺序及指纹。只有全部一致才生成派发请求。签发、金丝雀、现场验收、独占、签名、计费和中断恢复继续走[原执行服务](../operations/M9-SERVICE.md)。
4. 独立端完成签名和账本核对后，宿主核对整批回传的用途、配方、完整人群、留出、读取顺序、步数和费用。只整理评测端已产生的标量。缺一项不选择下一轮。
5. 单项严格改善指三个配对种子的末轮留出 AUC 和 AP 均严格提高。任一主比较未通过就停止扩大该机制。主比较全过而 E 或 J 未全过则保留作对照。全部通过才提出换范围复验。这只决定队列顺序，不能触发测试、晋级或更换研究目标。

| 训练侧问题 | 登记候选 | 主要反例 | 物理训练 |
| --- | --- | --- | ---: |
| 单窗 NEXT | NX、NI、NR、NJ 与 E、J | 分别比较监督、初始化、辅助项和总迁移 | 18 |
| 已冻结多窗历史检索 | TF、TX、BF、BX、UF、AV 与 E、J | 错配后续、只用活跃标记、均匀检索、关闭检索 | 24 |
| 字段组查询的配方预检 | QG、QM、AV 与 E、J | 同周只能取组均值、关闭查询 | 未派发 |

`pwm_window@1` 的登记轴还覆盖等待时间的尾部比例。版本声明一种能力不等于本批已选用它。当前多窗登记仍是历史检索，[逐组查询](../pwm/query.md)保留为结构消融。新增研究优先使用单窗[匹配的 NEXT](../pwm/next_transfer.md)。主候选使用 Transformer 历史预训练、微调和推理，对照保留随机初始化及关闭辅助项。旧检索图仍按旧登记复算，不能追认为新类型。工作对照在配方中保留。新型窗口候选由原生配置编译到已登记的 `baseline@1` 运行布局，搜索与执行算法都写入依赖表。九窗合成训练逐张量验证这两条路径。原始 JSON 不能直入签发端。

## 本地预检

在干净检出或已安装的代码包上执行。使用实际准备端交付的训练范围 JSON。必须提供 `route`、`dataset`、`task`、`train_ends`、`evidence_sha256` 和 `inputs_sha256`，目标为当前已登记的 `drop_50`。路径均从参数指定，工作目录在检出和发布目录之外。正式包另给 `--trust-root`。

```bash
python3 -m rsi.native_rounds discover --code "$code"
python3 -m rsi.native_rounds plan --code "$code" --scope "$scope" --out "$plan"
python3 -m rsi.native_rounds advance --schedule "$schedule" --work "$work" \
  --inbox "$inbox" --wait-seconds 3600
```

`plan` 留下算法目录、实验卡和逻辑依赖。阶段数量不等于物理训练次数。同任务内的历史预训练、微调和末轮留出前向只结算一次。训练内留出不产生独立预测文件。

## 无人值守的多轮交接

计划使用 `available` 数组，每项仅给受检 `code` 路径和准备端的 `scope` 对象。按登记优先级列出可用版本和范围。程序生成各问题、反例和前序条件。不同机制在原机制停下或只保留对照时接续。同机制在取得严格正证据后才进入换范围复验，必须保留原配置并更换输入。也可用显式 `steps` 数组登记独立问题，每项给 `id, after, when, hypothesis, falsification, code, scope`。起点为 `after=null, when=start`，后继为 `stop_variant`、`keep_control`、`alternative`、`replicate` 或 `complete`。不接收任意脚本、预测向量、密钥或授权布尔值。

- 宿主冻结 `program.json`，按规范请求摘要分目录。每轮先写 `request.json`。下游请求包含父轮完整决策摘要。
- 独立端只读投递同一摘要子目录中的 `graph.json` 和 `feedback.json`。事件包含 `request_sha256, phase, status, payload_sha256, payload`。状态为 `done` 或 `failed`。必须由独立端核验原件，宿主校验摘要不替代签名。接收目录及文件不得由宿主拥有或可写，部署方保护父目录与挂载点。
- 图投影包含 `proposal, study, graph, dispatch`。前三者为原提案和任务图摘要，末项按实际执行图顺序列明 `arm, seed, backend, recipe_sha256, fingerprint`。宿主核对后写 `bound.json` 和 `dispatch.json`。独立端仍须核对原始图与真实版本后方能接单。缺少服务适配时只会等待。
- 反馈载荷沿用受保护服务对整批 `round-1.json` 核验后的最小回传。宿主写 `decision.json`，再按触发条件选择后继。各阶段共用同一等待期限，只等约定文件。超时保留进度。以相同参数恢复会重验版本和整条父链。回传消失、冲突或失败都不会自动重训。

## 不重叠的时间检查

相邻训练锚点可能共用未来四周标签。调用 `rsi.window_controls.prior_manifest(source)`，只在已经核过的训练范围内，选择标签期结束、标签发布均不晚于末窗锚点的最近一窗。先固定日期与两棵树的比较草案，不能按模型成绩换周。每次由准备端对照原始覆盖重新生成单窗训练视图。预训练只见该锚点之前及当期可见的历史，留出用户不能参与拟合和预训练。

```bash
python3 -m rsi.window_controls --code "$code" --source "$source" \
  --single-scope "$scope" --single-design next_full --prior
```

例如末锚点为第 19 周且标签四周后可见，前一窗是第 15 周。两窗标签分别覆盖第 20–23 周和第 16–19 周。用户及输入历史仍可能重叠。这里只核对三种子配对方向随训练时点的稳定性。既有末窗原样保留，无法推导前窗时拒绝生成。前窗既不参加密度选优，也不能代替正式跨期和独立锁定评测。

## 一份预训练快照的下游任务

`rsi.transfer_flow.advance(code, spec, work, exchange)` 消费预登记的 `task, seed, export, targets`。配方及接收方示例见[主干复用](checkpoints.md)。先预检所有接收方。上游成功封存后，按各个接收方生成带上游来源的独立微调配方。推理只依赖本路微调。微调间可并行。一个工作目录同时只允许一个推进者。

执行集成给出 `exchange(request, recipe_path, fresh, parent_dir)`。第一次提交时 `fresh` 为真，恢复时只能按请求查询。独立端验签后返回产物目录及核验过的记录，未完成返回空值。依赖检查覆盖来源、可见性、用户、继承记录、任务和配置。当前真实窗口服务只接同任务内的阶段依赖。跨任务快照的接入验证使用合成数据和开发启动器，不能将其替换为真实训练输入，也不能把人工构造的回执送入执行流程。

```bash
python3 -m pytest tests/test_native_windows.py tests/test_m9_public_windows.py \
  tests/test_backbone_checkpoint.py tests/test_rsi_isolation.py
```
