# M9 算法管线第一阶段验收记录

本页记录 #200 和 #201 当时的范围。后续原生搜索、跨任务快照和最新回归见[逐项验收](acceptance.md)。

开发基线为 `7f9f7be`，冻结的合成记录见 `c46d1a2` 的 [before.json](before.json)。完整验收覆盖 `64df1e8`，接续第一份 PR 后的 `a434151` 与它的 Git 树一致。下列数字来自本地开发环境，没有正式判定资格。

## 四组重构前后对照

在仓库根目录运行。对比命令列出每处差异，任一非资源字段变化都会使其失败。

```bash
mkdir -p tmp
OMP_NUM_THREADS=1 python3 -m experiments.algorithms.replay > tmp/replay.json
python3 -m experiments.algorithms.compare doc/algorithms/before.json tmp/replay.json
```

CPU 单线程，合成面板 107 人、7 个数值列，数据种子 13，训练种子 17，监督阶段批量 16、两轮，训练 51 人、验证 20 人。用原有面板视图、启动器及独立推理进程，逐次验签。每臂另外沿原入口提取初始化、拟合后状态、遍历批次及输入层输出摘要。训练报告保留用户集合与读取顺序指纹、数据使用、参数量、逐轮损失、验证指标和原有阶段记录。核对最终权重的排序键与张量字节，以及完整预测 CSV 字节。

[串行对照](comparison.json) 的四组 `changed` 均为空。只归一化临时路径，时间与资源单列，排除新增的 pipeline 和 artifact 元数据。相同环境下旧字段和张量摘要零容差。新增的冻结、继承、配置与拟合状态约束由 [管线测试](../../tests/test_algorithm_pipeline.py) 单独验证。

| 配方 | 参数量 | 总秒数，前 → 后 | 子进程峰值 RSS 字节，前 → 后 |
| --- | ---: | ---: | ---: |
| baseline | 5,354 | 1.306 → 1.210 | 388300800 → 389267456 |
| pwm_next_joint | 5,203,169 | 2.269 → 1.981 | 823967744 → 692387840 |
| pwm_next_full | 5,319,073 | 2.670 → 2.562 | 825032704 → 943095808 |
| pwm_next_random | 5,203,169 | 1.775 → 1.731 | 825032704 → 943095808 |

总秒数取训练报告。macOS 的 RUSAGE_CHILDREN.ru_maxrss 为截至该臂的已结束子进程累计最大值。full 后的峰值上升约 14.3%，random 行沿用该峰值，无法归因到单一模型。单次观察不能证明吞吐改善或内存稳定。CPU 无单卡显存数据。

## 插件与迁移

按已有管线和组件库上的增量统计，公共实现和测试不重复计入各配方。A–C 各登记一个具名变体，共用同一个 catalog.py。若仅使用已有选项，三项均可直接修改 JSON。首次实现这些选项的代码位置一并列出。

| 任务 | 增量文件 | 干预及验证 |
| --- | --- | --- |
| A | 新增 focal_loss.json，修改目录 1 份 | objectives.py 的 Focal 替换微调损失，保留基线模型 |
| B | 新增 next_huber.json，修改目录 1 份 | next_history.py 的 Huber 替换历史目标，保留 NEXT 主干 |
| C | 新增 last_pool.json，修改目录 1 份 | catalog.py 的 last 替换池化，复用默认训练步骤 |
| D | 新增 combined.json，修改 0 份 | 组合 last 和 focal |
| E | 新增覆盖文件 3 份，修改 0 份 | tokenizer、objective、freeze_epochs 各自对 next 只改一个因素 |
| F | 新增 4 份，修改核心 0 份 | portable.py、next.json、golden.json 和隔离测试，复用 7 个核心模块 |

```bash
OMP_NUM_THREADS=1 python3 -m experiments.algorithms.verify_examples > tmp/examples.jsonl
diff doc/algorithms/examples.jsonl tmp/examples.jsonl
OMP_NUM_THREADS=1 python3 -m experiments.algorithms.matrix --recipe doc/algorithms/recipes/next.json \
  --task primary --out tmp/matrix --smoke
python3 -m pytest tests/test_algorithm_pipeline.py tests/test_algorithm_portable.py
```

[九组签名开发运行摘要](examples.jsonl) 覆盖两组基线、A–D 和三份 E。每次检查启动器读取记录、训练自报、预测父链。相同模型族的初始化摘要一致。next_huber 与 objective 覆盖生成的权重及预测逐字节相同。另对三种分词、两种注意力、两种历史目标、两种微调损失的 24 个不同配置逐一预检，每臂跑一批预训练和一批微调，检查损失、梯度和重载推理有限。矩阵只验证计算链路，未进行 24 次正式评测。

隔离测试仅带走清单内核心和合成输入，用外部训练循环独立执行。浮点量按 [清单](next.json) 使用绝对及相对容差各 1e-5，容纳 float32 归约与算子实现的末位差异。跨框架真实数据和实际 LUM 接入仍未验证。

## 仓库验收和边界

| 命令 | 结果 |
| --- | --- |
| `python3 -m tools.doctor` | 开发档通过。缺少正式双清单、ENV_LOCK 和 torch_npu，契约目录可写 |
| `python3 -m pytest tests/ --require-full-suite` | 3,713 通过，0 失败，0 跳过，581.88 秒 |
| `python3 -m tools.selftest` | 八项通过 |
| `python3 -m evaluator.cli samples` | 02 §8 样例全部复现 |
| `python3 -m tools.ascend_check --limit-gb <单卡总容量GiB>` | 未执行。当前环境没有可核验的独占昇腾卡，单卡、同种子复现和 700 列峰值均未验证 |

保留原有正式服务配方范围与签发条件。未启用跨窗、跨任务、跨域上游权重复用。生产隔离、目标机性能与独立评测仍须在对应环境完成。
