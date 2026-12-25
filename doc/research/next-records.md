# NEXT 迁移：公开快照之后的记录

**本页已停用，不再新增。** 各批读数和结论看[统一登记](../algorithms/registry.md)，本页保留为科研主线的出处。

公开快照里的 NEXT 读数只有 W19、W11 两批。两批用的是原预训练配方（两轮历史预训练后全量微调），都在[末次有效状态反向偏差](../pwm/next_state_gradient.md)修复之前，结论只对应当时的实现。

之后各批的结论目前只写在合入说明里。回传原件和逐种子读数不在本仓库，下面照录要点和出处，供[科研主线](mainlines.json)引用。**本页没有核对过任何读数。** 表里的批次晚于反向缺陷的修复提交（ce852a0、79e13ac，2026-12-22）合入，各批实际执行版本没有逐一核对。

| 批次 | 照录的记录要点 | 出处 |
| --- | --- | --- |
| 第 40、41 批 | 在两档微调学习率下，三个任务的预训练与同配方随机初始化相比，平均 ΔAUC 均为负 | [#245](https://github.com/risogorrindo634-commits/panel-lab/pull/245) |
| 第 42、44 批 | 均未稳定超过同骨干随机初始化 | [#246](https://github.com/risogorrindo634-commits/panel-lab/pull/246) |
| 第 45 批后 | 两档微调学习率都未稳定消除负迁移 | [#248](https://github.com/risogorrindo634-commits/panel-lab/pull/248) |
| 第 53、55 批 | 在 Yambda 5B 两个窗口验证了冻结骨干的 NEXT 对匹配随机初始化有增益 | [#263](https://github.com/risogorrindo634-commits/panel-lab/pull/263)、[#264](https://github.com/risogorrindo634-commits/panel-lab/pull/264) |
| 第 57 批之后 | 同输入强树对照已清账，读数没有写进仓库 | [#265](https://github.com/risogorrindo634-commits/panel-lab/pull/265) |

冻结骨干的比较，两侧都冻结：随机初始化一侧本身偏弱。它说明预训练表征里有可用信号，不说明预训练模型已经好过从头训练的主网，也不说明能追平强树。

不再往本页追加批次。新批次由研究主机从回传件自动公开（[规则](../../deployment/research-loop.md#研究页同步)），显示在评测页的「最近回传」。上表的批次出现在那里后，删掉对应行。
