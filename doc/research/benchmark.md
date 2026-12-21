# 基准评测

[基准评测](https://risogorrindo634-commits.github.io/panel-lab/#benchmark)在「系统监控」左侧。先选数据集与阶段，再选比较范围和评测期。页末可查看每个数据集与任务在该阶段最新的完整记录。选最近一份依据回传日期，跨期报告取末期，不能按分数挑选。没有跨数据集总分。

## 预测什么

两套公开数据当前的基准任务都是 `drop_50`，预测用户未来四周有效行为次数是否比最近四周下降超过 50%。这是 panel-lab 根据逐次行为生成的用户级二分类标签。每个数据集按自己的规则计算有效次数。

| 数据集 | 有效一次的条件 | 只用于描述历史的反馈 |
| --- | --- | --- |
| [Yambda 5B](../../adapters/yambda.py#L105-L106) | 一条收听事件的播放比例至少 50% | 喜欢、不喜欢及撤销 |
| [VK-LSVD](../../adapters/vk_complete.py#L80-L88) | 观看秒数至少为视频时长的一半，奇数秒向上取整 | 观看超过 10 秒、点赞、点踩、分享、收藏、点击作者、打开评论 |

[标签生成](../../adapters/panels.py#L40-L61)只在未来四周观察完整时进行。模型只看截至锚点的 12 周。H 是含锚点在内最近四周的有效次数，F 是接下来四周的有效次数。H 不足 20 次不纳入。其余用户按 `2F < H` 判为正例。比如 H 为 20 时，F 为 9 是正例，F 为 10 是负例。单次播放恰好一半计入有效次数，四周次数恰好减半不算正例。

**辅助监督与基准分开。** 当前 VK-LSVD 面板只有主任务。Yambda 的历史多任务方案沿用相同入选门槛，另有以下标签。它们不增加公开基准的任务数，也不能用来补成绩。

- `silent_1w` 表示下周零次有效收听。`drop_days_50` 表示四周内至少有一次有效收听的天数比前四周少超过一半。`drop_75` 表示四周有效收听次数下降超过 75%。
- [四周阈值](../../adapters/ordinal.py)有七列 `ratio_02/06/07/09/10/12/14`，各自判断 `16F < kH`，k 对应编号后两位。
- [首周扩展](../../recipes/README.md#L31-L43)另需相应的训练视图。`partial_07_01` 至 `partial_07_08` 用下周次数替换 F，k 取 1 至 8。预训练中的历史字段预测、遮蔽重建也不计为基准任务。

页面按数据集与任务编号共同选择说明。切换到暂无成绩的阶段仍可阅读定义。多任务且未选中报告时不推断任务。新数据集或新标签需先核对适配器，再在 [benchmark-view.js](benchmark-view.js) 补充定义、出处与反例。在此之前只展示已登记编号。

## 如何读数

| 项目 | 含义与限制 |
| --- | --- |
| AUC | 使用评测器的 ROC AUC。单网按预登记种子平均指标，不平均预测。 |
| AP | 平均精确率，概括精确率–召回率表现。不能当作某个阈值的精确率、梯形积分面积或整条 PR 曲线。 |
| Lift@5% | 由评测器报告。得分前 5% 用户的精确率除以同一人群正例率。展示时同时列出正例率、头部精确率和召回率。只有正例率时不反推倍数。 |
| ΔAUC 和 ΔAP | 同一评测期、同一人群和配对种子下的单网减对照。训练内对固定单网 E、同范围树分别展示。跨期对冻结树、同输入树分别展示。 |
| 距挑战线 | 用 0.200 减去逐期公开的 ΔAUC。恰好到线仍未超过门槛。图上标记点估计，原结论由评测器给出。 |

挑战要求见 [04 §1](../../contracts/04_research_contract.md)，每个判定期以及独立锁定期都要分别对两项强树满足严格条件。迁移和上线沿用各自的标准。横线、未公开、未配对和待核验均不表示零。相同树配置复用时保留两个问题，图中只画一条。没有读取用户数据、模型预测、训练日志或原始回执，也不发起训练或测试查询。

## 证据和可比边界

- [跨期验证](https://risogorrindo634-commits.github.io/panel-lab/#benchmark/yambda_5b/out_of_time/e/27)取已核验的历史公开摘要 `formal.evidence`。契约 1.1 的单网 E 在第 23、27 周只有逐期配对均差与判定，不能补出绝对指标、区间、PR 曲线、Lift 或后续候选的成绩。专家消融单独保留在原始比较中。
- [训练内留出](https://risogorrindo634-commits.github.io/panel-lab/#benchmark/yambda_5b/train_holdout)沿用研究评测的 `healthData`、`scopeKey`、预登记主候选和逐种子树对齐。版本、数据、人群、任务、输入、锚点、末轮步数、留出与对照相同才画同一条线。只展示核验完成且没有预测、测试查询的批次。未完成轮次保留空缺，折线不穿过空缺。首末变化只描述已观察到的表现。
- [换窗](window-studies.json)从系统监控的核验矩阵和冻结配方取得。核对 `study`、`audit`、零测试查询、三种子完整性后，用已经公开的末轮 AUC 与 AP 计算种子均值。各排布分开列出主候选与所有同批单网，禁止挪用其他窗口的树参考。末窗容量核对只显示准备状态。
- [独立锁定](https://risogorrindo634-commits.github.io/panel-lab/#benchmark/yambda_5b/locked)只接收单独的已公开独立验证报告。缺少证据时保留空白。合成 NEXT 和 PWM 样例不会进入上述页面。

## 如何扩展

现有摘要继续经各自的发布流程进入。无需为日常更新另做评测。在 [benchmark.json](benchmark.json) 中维护数据集编号和公开展示名。后续已有独立公开报告时，按下表追加 `reports`，与公开出处一同复核，更新 [research_benchmark.py](../../tools/research_benchmark.py) 中绑定的原文件 SHA-256。仅登记可公开的、预先指定的单网，禁止把开发选优结果登记为独立验证。

| 字段 | 登记口径 |
| --- | --- |
| dataset、task、contract、phase | 数据集与任务编号、原契约版本、out_of_time 或 locked。 |
| scope、candidate、seed_count、date、evidence | 完整比较范围摘要、预登记候选、配对种子数、公开日期和已审报告摘要。范围包括数据版本、全部评测期、人群、协议、输入、配方和对照。 |
| periods | 评测期按 anchor 递增。每期包含 metrics 和 contrasts。锁定单列一个锚点。 |
| metrics | 评测器公开的 auc、ap、positive_rate、top5。没有正例率时后两项都写 null。头部信息缺失时 top5 写 null，完整时包含 precision、recall、lift。 |
| contrasts | frozen、same_input 分别含 reference、mean_d_auc、mean_d_ap、verdict 和 direction。全部照录，只做范围与一致性核对。 |

摘要用于复核已审内容是否改变，不能替代执行端验证。补充报告不能包含来源路径、账号、自由文本、用户记录或预测。历史证据不补造。清单独立于七文件发布目录，构建时嵌入已有脚本，计入页面版本号。

## 验证与发布

```bash
python3 -m pytest tests/test_research_benchmark.py tests/test_research_pages.py tests/test_system_monitor.py
node --test tests/research_benchmark.cjs tests/research_health.cjs tests/system_monitor.cjs
```

按[重建公开页面](README.md#复建一个已公开版本)使用同一份公开快照在新目录构建，再执行 `--check`。在该目录的上级运行 `python3 -m http.server --bind 127.0.0.1 --directory "$OUTPUT" 8080`，访问[本地基准评测](http://127.0.0.1:8080/#benchmark)。核对阶段切换、空状态和窄屏导航后，只发布验证通过的七个文件到 `public-pages`。
