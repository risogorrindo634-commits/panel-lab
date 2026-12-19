# 用户状态演化 · 待验证的问题

[方向与进度](https://risogorrindo634-commits.github.io/panel-lab/#pwm/agenda) · [跨周传递的配对结果](yambda-02.md) · [字段组的预登记](grouping.md)

**优先检查字段压缩。** 第二轮 M − S 在三个种子上都改善，但限制跨周注意力的 Lm − Ls 仍有同样量级的差值。保留组均值后，改变跨周消息来源的 B − R 也没有一致优势。第三轮先把同一批字段分成十个语义组、十个均衡组或一个组。不根据某个已经跑完的种子提前决定接下来的结构。

后续候选均以同一历史截止、监督人群和任务为前提。它们没有占用第三轮名额。每个新批次须在真实执行前固定比较方向、等容量参照、成本与停止条件。平均训练内指标，不平均预测。跨期问题须走独立判定。

| 问题 | 借鉴来源 | 对照与否定方式 |
| --- | --- | --- |
| 短期突降和长期下滑是否相同 | [Spotify 的多时间尺度表示](https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/case-studies/spotify/README.md#L601-L604) | 固定字段分组和原任务头，比较一周与四周的相邻水平、差分及其交互。若水平对照也能解释提升，就停止差分归因。 |
| 稀疏列是否浪费分段 | [数值嵌入研究](https://arxiv.org/abs/2203.05556) | 训练侧分位数、标准化固定点与按列回退保持相同段数。标量投影另外记容量差异。没有一致改善就不调分段数量。 |
| 历史先压到字段还是组 | [iTransformer](https://arxiv.org/abs/2310.06625) | 现有逐列卷积已经利用局部时间信息。用相同容量检验在字段聚合前增加全历史摘要，不能只把新增参数带来的效果计入。 |
| 快、慢状态是否互补 | [Pinterest 的长期和短期兴趣](https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/case-studies/pinterest/README.md#L464-L468) | 两条不同遗忘速度的通道与两条同速通道使用相同参数。若没有稳定优势，保留单一时间尺度。 |
| 当前状态与旧状态的相似程度是否有用 | [阿里的相似度分布与增量状态](https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/case-studies/alibaba/README.md#L500-L502) | 在单用户已见历史上比较相似度与单纯时距。第一周没有严格更早的周，必须有合法空状态。相似度若没有额外价值就不扩大检索。 |
| 未来窗口信号能否缓解监督稀疏 | [Netflix 的窗口预测及时间边界](https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/case-studies/netflix/README.md#L619-L620) | 暂列工程提案。只容许已经在锚点内揭晓的历史目标，必须有同等训练步数的无辅助损失对照、遮蔽与未来泄漏反例。不通过现有入口发起。 |

## 从字段分组结果产生的新问题

[第三轮](yambda-03.md)的两个多组方案都优于单组。均分字段没有稳定胜过语义分组。这个结果仍不能回答每组内部是否需要按输入分配权重。保留语义组，分别测试动态列权重、静态偏好和整组缩放，可以把调整相对贡献与简单的幅度变化分开。

[TabNet](https://arxiv.org/abs/1908.07442)研究每个样本的字段选择，[Temporal Fusion Transformer](https://arxiv.org/abs/1912.09363)讨论时序变量选择。这里只把问题缩到组内加权。若动态方案不能在配对种子的 AUC、AP 上一致胜过另两种解释，就不扩大权重网络。能否进入训练须看前序结果和实际登记。

还可以把分组保留到跨周注意力阶段。原配方 N 在跨周前又把十个组压成一个均值。仅交换两个组在早期各周的向量，这个均值完全相同。借鉴[轴向注意力](https://arxiv.org/abs/1912.12180)和[多通道共享参数](https://arxiv.org/abs/2211.14730)，让每组复用同一套参数，分别改变选择历史周的权重和传递的内容。将全组均值复制到每一组，可控制增加计算和改变随机丢弃的影响。主方案若不能在三个配对种子的两项指标上同时超过原配方和复制对照，就不再扩大计算。此处仅列研究问题。

## 同一个字段组投影会隐藏哪些差异

当前模型将十个语义组各自的 8 维向量通过同一个 8 到 64 维的线性层。若此时直接合并，它们最多只能占用 8 个线性独立方向。可以不增加参数，按规范组号循环移动输出通道，另用全组统一移动控制仅仅改变坐标的影响。[FT-Transformer](https://arxiv.org/pdf/2106.11959#page=9)的特征偏置消融和[TabTransformer](https://arxiv.org/pdf/2012.06678#page=10)的列嵌入研究提示需要区分内容和偏置。这里拟比较仅移动内容、仅移动偏置和同时移动。如果正反两种移动不能同时在配对种子的 AUC 和 AP 上超过原结构及统一移动，就不继续增加通道方案。

下例以单位向量作输入并使用零偏置。相同的投影权重，在各组不同位置上能保留不同方向。每组移动都是可逆的。原有网络另有注意力与非线性，例子只讨论刚投影就求平均的情形。两列若在同一组内先被平均抵消，后面的移动也不能把它们恢复。

```python
import numpy as np

x = np.eye(80).reshape(80, 10, 8)
y = x @ np.eye(8, 64)
moved = np.stack([np.roll(y[:, g], 64 * g // 10, axis=1) for g in range(10)], axis=1)
assert np.linalg.matrix_rank(y.mean(1)) == 8
assert np.linalg.matrix_rank(moved.mean(1)) == 64
assert np.array_equal(y.mean(1)[0], y.mean(1)[8])
assert not np.array_equal(moved.mean(1)[0], moved.mean(1)[8])
```

## 同样的短期变化，对不同用户意味着什么

[第四轮](yambda-04.md)中，相邻两周的水平 A1 在三次训练中都高于 N。但该项是事后补充比较，增加了 11,072 个参数。把 A1 列为显式对照，再问相同变化出现在平稳或起伏的历史上时，模型能否从个人基准获益。

[RevIN](https://github.com/ts-kim/RevIN)逐序列、逐变量计算均值和标准差。[Non-stationary Transformers](https://arxiv.org/abs/2205.14415)讨论了平稳化容易抹掉有用差异的风险。这里保留原有数值路径，在各期只用此前四周内已出席的记录，分别切换减去个人均值和按波动缩放。没有使用全序列统计或对预测做逆变换。假如当期水平更有利，额外校正可能损失信息。

举例使用训练侧标准化之后的两段人工历史。四个值都是零，或依次为 −2、2、0、0。两段的均值与上一周取值都是零，本周均为 2。令 d 为本周减去历史均值，v 为历史总体方差。计算 d / (√(1 + v) + |d|)。前者 v 为零，得到约 0.667。后者 v 为 2，得到约 0.536。二者都是输入编码，与分类指标无关。

主候选同时做两项校正，只在同种子 AUC 和 AP 均高于分别做一项、两项都不做、相邻两周水平与原配方时继续。如果全面低于容量参照 J，停止追加。是否进入真实训练取决于前序结果和登记。此处仅列假设。

## 人工检查能回答什么

在隔离开发副本中，5 种相邻窗口表示已通过昇腾前向、反传、分块和因果检查。单个模型为 115,769 个参数。每个分支的优化器更新次数为 0。后续若更换聚合方案，须重新检查实际提交。人工输入不能判定任何一个结构在真实数据上更好。

数值列的人工反例基于[分位数实现](../../model/norm.py)。在 98% 为零且非零部分连续的人工列上，8 段中有 7 段被撑到最小宽度。在均匀分布的连续列上为 0。二值稀疏列即使换分段，也只有两种输入值。不能据此推断 Yambda 里的稀疏列比例或者分类表现。

下面的复算使用已有模型代码，不生成监督标签，不拟合业务数据。宽度容差仅吸收单精度舍入。

```python
import torch
from model.norm import MIN_BIN_WIDTH, QuantileBins

for x in (torch.cat((torch.zeros(9800), torch.linspace(0.02, 2, 200))),
          torch.linspace(-1, 1, 10000)):
    x = x.reshape(-1, 1, 1)
    z = (x - x.mean()) / x.std(unbiased=False)
    bins = QuantileBins(1, 8)
    bins.accumulate(z, torch.ones_like(z))
    bins.finalize()
    print(int((bins.edges.diff() <= MIN_BIN_WIDTH + 2e-6).sum()))
```

这些问题只借用调研中的机制线索。跨公司或其他任务的收益不作为本项目的证据。[实验编排调研](https://github.com/risogorrindo634-commits/AIResearch/blob/1b7dca7eb805c935cd0eae8cbd74213585c6f9af/recsys/rsi-framework/design.md#L106-L113)给出实验卡的设计思路。现场的验签、计费、数据边界和判定仍以本仓契约为准。
