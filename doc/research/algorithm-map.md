# 算法地图的维护

研究站的「算法地图」页把[调研报告](../algorithms/research-map.md)整理成一棵可点亮的科技树。页面地址是 `#algorithm-map`，单个节点是 `#algorithm-map/<编号>`。

## 数据从哪里来

| 文件 | 内容 |
| --- | --- |
| [algorithm-map.json](algorithm-map.json) | 节点目录。维度、技术路线、具体算法、原创假设、文献，以及每个节点“哪些对照算作证据”。**不存指标** |
| [viewer.js](viewer.js) 的算法地图段 | 状态推导（`algorithm-core` 标记内，只看已核验快照里逐种子读数的配对方向）、页面呈现和目录副本 |
| [study.css](study.css) 末尾 | 页面样式 |
| [algorithm_map.py](algorithm_map.py) | 校验目录，并把它同步进 `viewer.js` |

代码放在 `viewer.js` 和 `study.css` 里，脚本放在 `doc/research/`，是因为 `tools/` 随包交付：改动其中任何 `.py`（包括页面构建器）都会改变代码摘要，已冻结的研究配方随之失配。

颜色在浏览器里按页面当前载入的快照推导。同一批对照的新结果回传后，发布端照常更新公开数据，地图随之变化，不用改目录。停发、未核验和排除计分的批次不进证据。读数完全相同的复用训练只计一次。

页面显示的差值是两臂公开末轮读数直接相减，与各轮次页面口径相同。它不是新的评测，也不作正式判定。正式结论只来自 `evaluator/`。

## 颜色规则

| 状态 | 条件 |
| --- | --- |
| 稳定有效（绿） | 全部已核验配对两项指标都提高，且至少两批、两个评测时点 |
| 初步有效（黄） | 无负向且正向不少于混合的两倍，或全部正向但只有一批或一个时点 |
| 负向结果（红） | 无正向且负向不少于混合的两倍。只否定登记的配方 |
| 结论不确定（橙） | 其余有对照的情形，或只有历史文档、多因素、不完整对照 |
| 研究中（深蓝） | 没有可读结果，但有 `record` 或 `plan` |
| 已实现待实验（浅蓝） | 只有 `code` |
| 未探索（灰） | 以上都没有 |

“已探索”指前五种。假设（`H-*`）只按自己的 `evidence` 定色，部件的阳性不会点亮整条假设。

## 目录字段

改完目录后运行下面这条命令。它先校验，再更新 `viewer.js` 里的副本。测试会拒绝两边不一致的提交。

```bash
python3 doc/research/algorithm_map.py
```

手上有公开研究摘录时加 `--study <study-*.json 的路径>`，一并核对 `edges` 证据引用的对照编号。

编号一经发布不改、不复用，外部链接和交接记录会引用它。格式是维度 `d6`、路线 `d6.dist`、节点 `d6.dist.next`、假设 `H-A1`。节点改名只改 `name`。

节点必填 `id`、`route`、`name`、`summary`、`goals`。可选 `code`（已有实现的文件）、`refs`（`refs` 表里的键）、`docs`、`evidence`、`notes`（未决问题）、`next`（下一步）、`gap`（空白价值 1–3）。

节点和实验臂是多对多：一个节点可以列多条证据，一个对照也可以挂在多个节点下。**节点表示机制，不表示某一次配方。** 多处同时改动的对照加 `"role": "context"`，只作展示，不参与定色。

## 证据类型

| `type` | 字段 | 说明 |
| --- | --- | --- |
| `contrast` | `candidate` `reference` `label` | 同一批里两个实验臂按种子配对。所有含这两臂的已核验批次自动匹配 |
| `cross` | `batch` `against` `arms` `label` | 同臂同种子跨批配对，用于换训练窗的对照 |
| `edges` | `edges` `label`，可选 `invert` | 早期探索摘录里的方向箭头。`invert` 表示登记方向与机制方向相反 |
| `verdict` | `factor` `label` | 评测器的跨期正式判定，只转述 |
| `record` | `batches` `text` `doc` | 研究站批次，还没有公开读数 |
| `plan` | `recipe` `text` | 预登记计划，尚无回传 |
| `doc` | `doc` `lean` `text` | 历史文档记录。文字里的数值必须能在原文逐字找到 |

`candidate`、`reference` 只能用 [rounds.json](rounds.json)、[window-studies.json](window-studies.json) 和首三轮登记过的臂名。

## 日常维护

**新实验回传。** 臂已经挂在节点下就不用改。页面底部“状态规则与数据口径”会列出尚未挂载的实验臂，看到后给对应节点补一条 `contrast`。`record` 或 `plan` 对应的结果回传后，换成 `contrast` 并删掉原条目，否则节点会一直带“另有在研”。

**新机制进入代码。** 给节点加 `code`。没有合适节点时，在现有路线下新增。

**新一轮前沿调研。** 新增路线或节点，文献写进 `refs`（键、标题、出处、https 链接），更新 `surveyed` 和报告正文。已经证伪的节点保留。

**评测周变化。** 首三轮和 `--followup` 各轮的末窗周号记在 `anchor`。窗口研究的周号取自各自的登记，不用改。后续训练轮次若换了评测周，需要先扩展目录和推导逻辑，不能沿用旧值，否则两个时点会被算成一个。

## 检查

```bash
python3 doc/research/algorithm_map.py --check
```

```bash
node --test tests/algorithm_map.cjs
```

```bash
python3 -m pytest tests/test_algorithm_map.py
```

构建与发布沿用[研究页说明](README.md#复建一个已公开版本)，算法地图随同一组静态文件产出，发布目录仍是原有那几个文件。页面行为测试见[页面行为测试](README.md#页面行为测试)。
