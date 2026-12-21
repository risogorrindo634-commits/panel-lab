# 算法平台逐项验收

本次验收使用合成数据、CPU 和开发签名。实现基线取自 7f9f7be，c46d1a2 在改变训练实现之前加入回放程序和原始记录。#200、#201 引入管线和可迁移核心，#202 接入原生搜索。后续阶段复用和匹配对照的验收代码为 78297c3，同步 #204 后的最终验收代码为 8023d77。本文区分配置预检、张量计算、签名运行、独立比较和正式执行。

## 按原始需求核对

| 章节 | 结论与复核位置 |
| --- | --- |
| 一、二 | [改造前盘点与分期方案](design.md)覆盖入口、默认分支、NEXT、拟合、训练、部署与编排。[原始记录](before.json)保留四条路径。 |
| 三、四 | [静态登记与阶段协议](../../model/algorithm.py)和[运行管线](../../model/pipeline.py)支持组件、阶段、整网三种扩展。默认行为、关闭阶段、不支持和缺失必需项分别测试。 |
| 五 | [迁移规范](transfer.md)分开核心、布局与批次适配、平台运行。拟合和推理只有特征，预训练拒绝带标签的读取器，微调步骤单独接收可用标签。 |
| 六 | 下表逐项列出阶段组合。微调和推理重建使用不同进程，快照不带任务头和优化器。 |
| 七 | [严格类型与生效参数](../../model/algorithm_config.py)、[覆盖规则](../../rsi/overlay.py)与独立重算核对摘要、变化、预算和关闭阶段的清理。旧 JSON 在边界解码。 |
| 八 | [路线与命令](search.md)覆盖能力发现、参数及组件空间、预检、单因素提议、反馈及匹配切换。七个空间逐一预检，六个起始配方。沿用计划、金丝雀、任务图、预留结算、签名、判定及封存。 |
| 九 | [清单](next.json)、[固定向量](golden.json)和[隔离测试](../../tests/test_algorithm_portable.py)只带走七个核心模块。验证输入变换、分词、注意力、目标、两种阶段损失、更新、重载和分数。浮点绝对、相对容差均为 1e-5。真实 LUM 尚未接入。 |
| 十 | 基线、NEXT 监督、同窗学习及随机对照均回放。Focal、Huber、末期池化均有独立配方和实际训练。其他域分支由 [PanelParts](../../model/panel_parts.py) 保留布局与顺序。旧配置仍负责解码历史行为，树对照仍使用原独立后端。 |
| 十一 | 未改契约、受保护包、权限、计费和评测口径。签名与登记副本由 launcher 核验。开发结果不能登记、晋级或替代正式回执。 |
| 十二 | 下列回放、插件、反例及整仓结果对应 12.1–12.4。 |
| 十三 | Phase 0 为盘点与冻结，1–4 为管线、基线、分阶段学习与配置，5 为原生 RSI，6 为隔离迁移，7 为复核与文档。按依赖逆序回退，已有账本与签名产物保留原版本。 |
| 十四 | 新目标、24 组矩阵、独立整网和隔离移植分别由 Huber、matrix、test_custom_stages_share_the_same_platform、test_external_trainer 验证。 |

## 阶段组合

| 流程 | 已验证的路径 |
| --- | --- |
| A | 随机初始化 → 监督 → 独立推理。覆盖 baseline 和 NEXT 监督。 |
| B | 同窗无标签预训练 → 微调 → 独立推理。训练用户和时点逐一核对，保留冻结、解冻及继承记录。 |
| C | 已签名上游 → 微调 → 推理。基线走 upstream，NEXT 走预训练快照。 |
| D | [同一快照三个分支](checkpoints.md)。两个同任务分支和一个不同任务标识的合成分支分别启动、分别推理和复核父链。 |
| E | 同主干切换 distribution 与 Huber。两臂独立重训，三个配对种子、两个时间外判定期，均未通过。 |
| F | 同一快照、同任务、同种子、同微调配方，只把冻结期从一轮改到两轮。另以跨任务全冻结分支检验共享参数。 |

启动器实跑中，same 对照有 84 个状态张量逐一相等，排除标识阶段的 mix.signature。两个全程冻结分支分别核对 67 个共享参数张量与预训练快照相等。三份预测记录均追溯到两级来源。这里验证继承语义，没有借此推断哪种冻结策略更优。

## 12.1 与 12.2

- [最新四臂回放](stages-comparison.json)对比用户与顺序、批次、特征、拟合、使用记录、参数量、初值、逐轮损失、验证指标、旧报告字段、最终张量和预测。四臂非资源差异都为空。去除临时路径和计时，新增的元数据与继承关系另验。资源结果见下文。
- [插件 A–F 的增量文件、命令和比较条件](verification.md#插件与迁移)保留在首次引入组件时的记录里。六组配方加三个单因素覆盖的签名运行再次生成[九行结果](examples.jsonl)，逐字节相同。3×2×2×2 矩阵的每个配置均执行一批预训练、微调和重载推理。
- [双期反馈](search.md#验收记录)实跑了 NEXT 两卡、监督基线一张卡和匹配初始化一张卡。其他路线按实际起点预检、展开、重建首卡，不能据此声称已对所有组合进行正式比较。

### 独立进程的资源复核

常规回放中的 RSS 是截至该臂的子进程累计最大值。为分开各臂，另在 c46d1a2 和 78297c3 使用同一份 replay.py、相同数据与种子，每次以独立解释器只运行 run 中的一臂。每次训练与推理都经启动器签名，CPU 单线程。第一、三轮旧版先跑，第二轮新版先跑。对[原始配对](stages-resources.json)的每对数值，左列为旧、右列为新，rss 单位为字节。12 对的非资源摘要均与最初冻结值相同。

| 配方 | 训练总秒数中位数，旧 → 新 | 同轮差值中位数，秒 | 子进程峰值 RSS 中位数，字节，旧 → 新 |
| --- | ---: | ---: | ---: |
| baseline | 3.113 → 3.789 | +0.628 | 390152192 → 391299072 |
| pwm_next_joint | 6.277 → 5.919 | +0.028 | 788480000 → 757235712 |
| pwm_next_full | 4.754 → 6.653 | 0.000 | 898465792 → 790183936 |
| pwm_next_random | 3.046 → 3.084 | +0.052 | 810188800 → 704495616 |

整仓验收同时运行，机器负载不固定。full 的同轮时间差依次为 −0.881、+1.899 和 0 秒。单独比较两列中位数会放大这组差异。基线有两轮变慢，随机对照三轮都较慢，不能判定性能无回归。这里不设事后通过阈值，不推断目标机吞吐或显存表现。

整仓验收结束后，在同一主机依次运行旧版和新版完整回放。四臂非资源摘要仍与冻结值一致。按上表顺序，训练秒数依次为 1.747 → 1.733、3.333 → 2.452、3.806 → 3.550、2.535 → 2.148。该轮未复现前述变慢，仍保留三轮原始记录。共享主机上的一次顺序回放无法排除负载影响。

## 12.3 反例

下表中的管线、快照与搜索分别指 [test_algorithm_pipeline](../../tests/test_algorithm_pipeline.py)、[test_backbone_checkpoint](../../tests/test_backbone_checkpoint.py) 和 [test_native_search](../../tests/test_native_search.py)。每项要求违规输入被拒绝。

| 风险 | 测试 |
| --- | --- |
| 未知算法或版本 | 搜索 test_native_validation、管线 test_bad_config |
| 重名 | 管线 test_registry |
| 未知字段、重复键 | 管线 test_bad_config、test_frozen_overlay_rechecked_and_duplicate_keys |
| 组件不兼容 | 管线 test_panel_parts_are_local_and_reconstructible、test_bad_config |
| 阶段不支持或缺步骤 | 管线 test_registry |
| 非法初始化 | 快照 test_fail_closed、管线 test_signed_parent_and_independent_prediction |
| 继承链断裂 | test_access_log.test_broken_parent_chain_refuses |
| 训练与推理声明不符 | 管线 test_real_recipes |
| 推理缺少拟合状态 | test_next_supervised.test_canonical_layout_reload_and_bad_stats，分别删除校准位、边界和桶数 |
| 预训练混入留出用户 | test_next_service.test_bad_history_cannot_reach_feedback、快照 test_signed_fanout 修改验证切分 |
| 非法标签读取 | test_usage_ledger.test_open_labels_rejects_test_split、管线 test_differential_rates_and_pretrain_boundary |
| 未来信息 | test_next_history.test_targets_match_original_and_have_no_label_or_future_path、快照 test_signed_fanout 缩短接收截止期 |
| 插件绕开读取入口 | 管线 test_anonymous_batches_and_no_plugin_io、test_usage_ledger 的入口扫描。静态检查不能代替部署隔离。 |
| 未登记的因素变化 | 管线 test_overlays、搜索 test_matched_stages、test_feedback_and_scope |
| 非法复用 | 快照 test_signed_fanout 另行生成具有合法回执但特征内容变化的视图，并检查错误来源和结构 |
| 权重、配置、预测被换 | 快照 test_signed_fanout、管线 test_real_recipes、test_access_log.test_swapped_prediction_is_caught |

## 12.4 整仓验收与运行边界

在同步 #204 的干净检出 8023d77 上运行 `OMP_NUM_THREADS=1 python3 -m tools.check --full`。此后仅更新文档和验收记录。

| 命令 | 结果 |
| --- | --- |
| python3 -m tools.doctor | 开发档通过，缺正式双清单、环境锁和昇腾依赖 |
| python3 -m pytest tests/ --require-full-suite | 3,743 项通过，0 失败，0 跳过，772 秒 |
| python3 -m tools.selftest | 全部通过 |
| python3 -m evaluator.cli samples | A–F 六组判定样例全部复现 |

总命令和四个子命令退出码均为 0。上一次 78297c3 的四个子命令也全部通过，外层脚本的只读变量赋值错误在本次复跑前已排除。

#204 把开发配方移至 doc/algorithms/recipes/。已核对 18 份 JSON 逐字节相等，七个搜索空间与迁移前完全一致。重新执行九组签名示例、三个快照分支及匹配演练，结果一致。用本机开发锁构建代码包，经 tools.offline.verify 验证，227 个交付文件均与 Git 对象逐字节相符。开发样例未进入交付包。

新原生搜索只在受监督合成 CPU 开发演练里自动派发。多窗是同一训练窗配两个时间外判定期。快照依赖由 rsi.transfer 生成并通过原启动器逐任务运行，搜索卡的两臂仍分别重训。真实数据服务沿用原登记范围。跨窗、跨域、多级或不能逐接收方核验的共享权重均拒绝。

无独占昇腾设备和 torch_npu，未执行目标机冒烟、双跑复现与 700 列峰值验收。CPU 峰值内存不能作为显存证据。正式环境隔离、真实业务效果和实际 LUM 集成未验证。
