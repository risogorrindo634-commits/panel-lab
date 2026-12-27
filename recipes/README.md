# recipes

超参数和训练流程在这里，结构在 `model/`（契约 03 §5）。

[分阶段开发样例](../doc/algorithms/recipes/) 显式指定 algorithm.name 与 version。参见[开发指南](../doc/algorithms/README.md)中的能力查询与消融命令。下文保留原 model/train 配方约定。

- **只有 JSON。** 依赖白名单（03 §2）里没有 yaml。要注释就加 `note` 字段。
- **`recipe_sha256` 取规范化字节的哈希**（键排序、不留空格），进 `train_report.json`。
  它是配置的身份证，用来认「这是哪一次试验」和挡住重复提议，不是完整性核对。
- **没有 `patience`。** 早停按技术实现方案 审视（二）去掉了：固定训满 `epochs`、取最后
  的权重。要做早停消融，走 `ablation` 字段登记。
- **`init_groups` 决定 `--init` 按哪些组继承**（`model/config.py` 的 `PARAM_GROUPS`）。
  A1（重置主体）和 A2（重置投影）两个消融因此只是这里的一个字段，不用改代码。
  `norm` 永远重拟合，不接受继承。
- [auto/](auto/) 只容纳工作区草稿。该目录不打包，草稿不能直接作为已安装研究。

## 按路线查找

先选研究路线，再选算法族。NEXT 候选较多，第三层按主消融因素分组。组合研究放在主因素所在目录，同一配方只保留一份。

| 研究路线 | 算法族与入口 | 用途 |
| --- | --- | --- |
| 迁移研究 | NEXT · [预训练目标](transfer/next/objective/) | 分布、变化和多步预测 |
| 迁移研究 | NEXT · [骨干](transfer/next/backbone/) · [数值编码](transfer/next/tokenizer/) | 注意力与字段表示 |
| 迁移研究 | NEXT · [微调](transfer/next/finetune/) | 学习率、冻结、渐进解冻和历史辅助目标 |
| 监督训练 | [联合模型](supervised/joint/) · [阈值](supervised/hinge/) · [残差](supervised/residual/) · [规模](supervised/scale/) | 历史神经网络和结构消融 |
| 监督训练 | [活跃度](supervised/activity/) · [上下文](supervised/context/) · [周内](supervised/intraweek/) · [收听](supervised/listen/) · [会话](supervised/session/) | 行为序列与输入对照 |
| 基线 | [GBDT](baseline/gbdt/) | 树特征族与网格起点 |

顶层保留启动器直接读取的 [E](joint_E.json)、[J](joint_J.json)、起始研究、开发返回件、两份自检配方。
旧版平铺研究仍可读取。向源码树安装新研究时，`rsi.research.save_recipe` 依据文件名选择目录，独立开发返回目录仍按原接口写出。
`tools.env_policy.recipe_relative` 给出规范相对路径，打包时核对目录和文件名，运行时还要核对研究摘要。源码变动后使用当前实现重新编译，不得手改旧回执和旧安装。

现有的：

| 文件 | 用途 |
| --- | --- |
| `smoke.json` | 自检用，合成面板上跑通 `train` / `predict`；M4 起按真模型调过学习率和轮数 |
| `wide700.json` | 700 列宽面板的冒烟配方，`tools.ascend_check` 用（M4 第三条验收）。卡上把 `batch_size` 调到真实值再量一遍 |

## NEXT 研究配方

从[排队前先算工作量](../doc/algorithms/research.md#排队前先算工作量)开始。下表是两份起始配方的网络任务数，不含额外的 CPU 强树。安装、登记和实际开跑分别核对。选用的窗口、数据规模和可用设备由执行端验证。

| 起始研究 | 范围 | 种子 | 预训练 | 微调 | 独立推理 |
|---|---|---|---:|---:|---:|
| [Yambda 微调时长](next_transfer.json) | W15，L3，`drop_50` | 140、141、142 | 3 | 12 | 12 |
| [VK 辅助损失](transfer/next/finetune/research_next_history_aux_lr3e-5_08346cea86.json) | W20，L2，`drop_50` 和 `drop_75` | 140 | 1 | 8 | 8 |

Yambda 在同一预训练快照下比较四轮和十轮，并分别配对随机初始化。首轮冻结骨干，关闭历史辅助损失，微调用恒定学习率，让长短两组前四轮的学习率相同。预训练保留原学习率日程。只对比预先指定的末轮，不能把十轮里的留出高点当作四轮结果。每个窗口的平移副本只供按需选用，不同时派发。

主任务 `drop_50` 的当前目标是 G1。主候选固定为预训练后微调四轮，比较它与同输入强树的配对平均 ΔAUC。没有可复用的对照时带 `--attach paired_tree`，同图另计 24 次 CPU 训练。单窗非负只作该窗观察，缺树则保留未知。

时长消融另看预训练组四轮减十轮，三个种子的 AUC 差值都为正且平均 AP 不退才支持短微调。再分别对照相同轮数的随机初始化。
若随机组缩短训练也同样获益，就不能将改善归于预训练。需要回答跨任务问题时，保留[三任务时长对照](research_next_epochs_lr3e-5.json)及[原三任务辅助损失对照](transfer/next/finetune/research_next_history_aux_lr3e-5_ba500785e6.json)供独立选择。

VK 由[入口索引](transfer_starts.json)选出。沿用两项任务，分别比较预训练和随机初始化、辅助权重 0.1 和 0。微批量 128，预训练和微调逻辑批量仍为 2048 和 1024。单种子仅供初筛，不能据此确认目标或挂载要求多种子的强树网格。[三种子原设计](transfer/next/finetune/research_next_history_aux_lr3e-5_4015b3b642.json)仍按原摘要可查。

其他配方按算法、研究因素和微调学习率命名。下表每格链接到一份完整的匹配消融计划。

| 研究因素 | 学习率 0.0001 | 学习率 0.0003 |
| --- | --- | --- |
| 数值编码 | [tokenizer · lr1e-4](transfer/next/tokenizer/research_next_tokenizer_lr1e-4.json) | [tokenizer · lr3e-4](transfer/next/tokenizer/research_next_tokenizer_lr3e-4.json) |
| 主干结构 | [backbone · lr1e-4](transfer/next/backbone/research_next_backbone_lr1e-4.json) | [backbone · lr3e-4](transfer/next/backbone/research_next_backbone_lr3e-4.json) |
| 预训练目标 | [objective · lr1e-4](transfer/next/objective/research_next_objective_lr1e-4.json) | [objective · lr3e-4](transfer/next/objective/research_next_objective_lr3e-4.json) |

另有五份学习率 0.0003 的匹配计划。按保留条件选用，不能按文件出现顺序派发。

- [平方根编码消融](transfer/next/tokenizer/research_next_tokenizer_lr3e-4_3b06008d4c.json)固定 block 主干和 distribution 目标，与 threshold 比较。
- [复验微调学习率](transfer/next/finetune/research_next_finetune_lr3e-4.json)使用独立种子 128、129、130。
- [分段编码下的主干消融](transfer/next/backbone/research_next_backbone_lr3e-4_1a0524383e.json)保留 distribution 目标。
- [阈值编码下的主干消融](transfer/next/backbone/research_next_backbone_lr3e-4_8741f29b9e.json)保留 distribution 目标。
- [分解主干下的目标消融](transfer/next/objective/research_next_objective_lr3e-4_ea3575a064.json)保留 threshold 编码。

例如 `research_next_backbone_lr1e-4.json` 研究 NEXT 主干结构，微调学习率为 0.0001。不同窗口、种子或规模导致重名时，生成器才在末尾追加研究摘要前 10 位。签收仍核对完整研究摘要与实现版本。历史复算使用原安装包。升级时应从研究计划重新编译，不能在运行目录重命名。

## M4 训练参数

两个 M4 新增的字段值得单独说一句：

- **`column_chunks`** 是列轴分几块。1 就是方案 风险 2 要的那个不分块对照——两条路数学上
  是同一个函数（在线 softmax 只改浮点加法的顺序），比的是速度和显存。
- **`recompute_chunks`** 是反向时重算列令牌。分块本身只压住**前向**的峰值：反向要用的
  中间量每一块都还活着，700 列、批 64 上实测只省两成（1059 MB → 851 MB）。开了重算之后
  是 1059 MB → 360 MB，代价是多一遍前向。第三条验收放不下的时候，先加块数，再开这个,
  最后才降 `batch_size`。

## M9 首周风险分支

首周分支只用于另行登记的神经网络消融。原版 `joint_VQ.json` 和首轮挑战计划不变。新实验使用同一历史输入、曲目拟合期、训练用户、主任务和读序，声明 `repertoire_train_ends`。三窗为 11、13、15，五窗再加 17、19。实际能用的窗口受已发布投影限制。旧发布包不会因为配方指定了五窗就多出两个登记窗口。

| model.first_week | 主任务输出 | 训练监督 |
| --- | --- | --- |
| 省略或 off | 原版四周风险 | 原十一项 |
| auxiliary | 原版四周风险 | 加入首周十档的负对数似然，权重 0.2 |
| marginal | 按首周预测概率对分档条件风险求和 | 同 auxiliary |
| conditional | 同 marginal | 再加真实档位的条件风险负对数似然，权重 0.2 |

后三组的任务顺序为原十一项后接 `partial_07_01` 至 `partial_07_08`。令 H 为最近四周有效播放次数，F 为未来第一周有效播放次数。在主任务人群内，第 k 列表示 16F 严格小于 kH。零次直接复用 `silent_1w`。同一训练视图中的九个累积标记必须单调，每个首周标记的起止和揭晓周均为观测末周加一。各期由准备端独立核对数据来源、可观察性和用户集合。各档任务只在训练侧的标签视图里可读。

模型从原始历史表示同时学习首周分布和条件风险，不读取真实首周档位作输入。首周已达到历史一半时，四周减半的条件概率为零。其余九档假设条件概率随档位上升而不增。训练和推理使用同一边际主分数，预测不需要任何首周标签。比较辅助监督、边际化、条件损失时逐项单独变更。与原版比较须保留原版独立训练，并按 04§3 补主任务单独训练的对照。

[合成数据示例和反例](../tests/test_first_week_risk.py)覆盖有序标签、同阈值跨期约束、权重保存和仅凭历史预测。这里没有向正式适配器增加标签。正式视图、数据截止和问题须由受保护服务核验。

### 按反馈预编相邻方案

在独立开发检出中，使用已核实研究上下文的候选列表。输出应为仓库外的新目录。

```bash
python3 -m experiments.algorithms.frontier --context "$offer/context.json" --out "$work/alternatives" --depth 2
```

保留候选顺序，预编首选的候选基点、消融基点及相邻的单因素假设。额外编译一组不重叠的种子供有争议时复验。实际种子与已有历史冲突时，宿主会重新提出方案。每层只深入首个新问题，展开深度控制离线编译量，不控制研究轮数。每份声明经注册表与编译器复验，已有研究按完整摘要跳过。开发者仍须核对证据、合并与发布，执行站点只接收受审版本，不能从输出目录加载候选。

这次补齐的问题源于第 38 批注意力消融后的转向。先检验改变字段编码能否恢复损失，同时保留预训练目标、微调学习率和不同基点下的对照。文件只描述待验证的假设，不写入实验结果或预定执行次序。若出现缺证、停止或新的未安装方案，沿用站点原有的隔离和开发交接。

### G0 短微调跨期复验

[W11](transfer/next/finetune/research_next_freeze_epochs_lr3e-4.json) 和 [W15](transfer/next/finetune/research_next_freeze_epochs_lr3e-4_6e462c4e7c.json) 的标签期分别为 W12–15、W16–19。两个训练窗独立登记，沿用相同的 10% 历史和 1% 监督抽样规则。沿用第 52 批的种子 128、129、130，与第 51 批分开。新窗首发沿用第 52 批的学习率复验，原来的第 50 批配方保留在 [微调目录](transfer/next/finetune/research_next_finetune_lr3e-4.json)。按完整研究摘要区分两组种子。每个种子只预训练一次，窗间不复用权重。短微调每窗 54 次训练、54 次推理。新窗的学习率对照另计 36 次训练、36 次推理。

- 主消融比较两轮全冻结与仅冻结第一轮。单轮冻结是预登记的速度对照。三种策略各有相同更新条件的随机初始化对照，只取各自末轮。
- G0 按任务看两轮全冻结相对匹配随机初始化的种子平均 ΔAUC。须两窗分别严格为正，逐种子并列报告 AP 和绝对成绩。另两种策略各自报告，不事后替换主候选。不能把只赢冻结随机组解释成超过充分训练的工作对照。
- G0 有稳定证据的任务再与同输入强树比较 G1。没有匹配的树成绩就保留未知。训练内复验不作正式挑战判定。

原有 W11 至 W19 的学习率入口均保留两个种子组的精确平移副本，以便新旧登记各自复核。安装这些配方不会派发训练。本次短微调仅登记 W11 与 W15。
