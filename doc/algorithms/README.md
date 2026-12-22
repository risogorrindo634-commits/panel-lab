# 开发一个可复用的算法

同一快照的多种微调、匹配随机对照和规模配对见 [v2 研究计划](research.md#v2-多路微调与预登记)。新增自监督目标先看[算法开发模板与科研操作指南](research.md)。对照 [multiscale 模块](../../model/multiscale.py)、[独立张量算子](../../model/multiscale_core.py)和[完整计划](multiscale-study.json)逐项实现。

NEXT 是仓库已有的[用户状态演化模型（PWM）的一条研究路线](../pwm/next_transfer.md)。例如，给模型看 12 周历史，让它用前几周猜历史里随后一两周的特征，再用训练标签学习判断接下来四周活动量会不会减半。预训练只用观察窗内已可见的数据。也可以跳过预训练，直接做监督对照。这里用它检验两阶段训练能否拆开复用，其他算法不需要依赖它。

先看[改造前的调用链](design.md)、[NEXT 移植规范](transfer.md)、[原生搜索](search.md)和[逐项验收](acceptance.md)。仓库根目录执行以下命令，输入为合成开发配置。预检不打开面板、不授权训练，也不发起评测。

```bash
python3 -m tools.algorithms
python3 -m tools.algorithms --task primary --recipe doc/algorithms/recipes/next.json
python3 -m tools.algorithms --task primary --recipe doc/algorithms/recipes/next.json \
  --overlay doc/algorithms/recipes/overlays/objective.json --out tmp/huber
python3 -m experiments.algorithms.matrix --task primary --recipe doc/algorithms/recipes/next.json \
  --out tmp/matrix --smoke
```

第一条输出算法目录、参数类型、默认值、范围与执行限制。第二条输出实际配置及摘要。第三条将预检记录和运行配方分别写入 `plan.json`、`recipe.json`，同名不同内容拒绝覆盖。第四条展开 24 臂并做纯张量检查。每臂目录名等于生效配置摘要。实际任务还要绑定用户、输入、模型代码、环境、种子和证据，不能仅凭配方摘要复用产物。

按 [07 §1](../../contracts/07_engineering_reference.md)，合成样例及覆盖文件与本文一起保存在 [recipes/](recipes/)，不随正式代码包交付。仓库顶层 `recipes/` 中的交付配方仅限直接放在该层的 JSON。实际训练使用启动器核验的登记配方。

## 先判断改动的粒度

| 目的 | 修改位置 | 当前可运行的例子 |
| --- | --- | --- |
| 换参数或已有组件 | JSON 配方或差异文件 | [池化加 Focal](recipes/combined.json) |
| 换目标 | 增加张量函数并在目录登记一个声明 | [Focal](recipes/focal_loss.json)、[NEXT 秩回归](recipes/next_huber.json) |
| 换模型组件 | 用工厂组合现有部件，保持参数名和形状清晰 | [最后在场期池化](recipes/last_pool.json) |
| 换阶段 | 注册预训练步骤、统计器或微调步骤 | [NEXT 适配](../../model/catalog.py) |
| 换整网 | 自己实现配置、构建、拟合、计算和迁移映射 | [极小整网测试](../../tests/test_algorithm_pipeline.py) 的 test_custom_stages_share_the_same_platform |

代码放在已打包的 `model/` 内，采用扁平模块，避免另建需要修改发布清单的顶层包。简单实现加一个模块和 [catalog.py](../../model/catalog.py) 的一条静态登记。禁止从用户字符串选择导入路径。新声明按正常代码采纳流程进入下一版。

## 算法接口

`train / predict → UsageLedger 与视图核对 → Pipeline → 算法适配 → 张量核心`。部署中两个入口继续由 launcher 调用。对照树保持独立进程，评测口径只来自 evaluator。模型不拥有密钥、路径、读取器、授权或账本。

[AlgorithmSpec](../../model/algorithm.py) 固定名称、版本、配置类型、支持阶段和覆盖项。注册名唯一，版本精确匹配。未覆盖普通组件沿用默认实现。关闭预训练时仅写 `{"enabled":false}` 或省略。请求不支持的阶段、启用后缺少步骤、缺少 required 列表中的可调用组件均报错。一次运行只创建自己的配置与模块，不改全局符号。

例如已有基线只需更换损失时，在独立模块定义如下声明，并把它加入 registry 的显式元组。

```python
from model.algorithm import AlgorithmSpec
from model.algorithm_config import Baseline
from model.objectives import focal

ALGORITHM = AlgorithmSpec("example_focal", 1, Baseline, loss=focal, objective="focal")
```

新损失使用独有名称时，派生一个 Finetune 配置，用 rule 声明自己的 objective 选项，通过 finetune_schema 登记，提供 loss 或 finetune_step。新的自监督方法同理使用 pretrain_schema 与 pretrain_step。复用 NEXT 时用 dataclasses.replace 复制其声明。改变子项名称和分母时一并更换 totals，避免把自定义损失记作 V1/V2/C。通用步骤只需返回 Step，省略 totals 时按有效数量加权。未实现实际操作的字段不应加入配置。

| 扩展点 | 输入和责任 |
| --- | --- |
| config_schema | 冻结数据类。使用 rule 说明类型与范围。layout(enabled) 返回平台兼容的输入布局配置，专有参数留在 settings.model。 |
| factory / inference_factory | 接收 RuntimeContext、Layout 和布局配置。训练时根据 stage 创建共享或预训练模型。推理未另设工厂时调用同一工厂。必须完整恢复已登记的权重键和拟合状态。 |
| panel_parts | 在默认网络上只替换部分构造器，不能与独立整网工厂同时指定。训练与重载均按当前实例创建部件。 |
| fit / transform | fit 只收训练特征张量迭代器，返回 norm_stats、bins 两种扫描批数。transform 在每阶段收无标签 Batch 和上下文。改变拟合坐标时同时提供 fit，避免训练统计与推理变换错位。 |
| pretrain_step / finetune_step | 参数为模型、匿名批次、上下文，返回 Step(loss, count, main, pairs, terms)。主任务只在损失中接收标签。主损失诊断仍报 BCE。平台负责跳过零有效批、反向和更新。 |
| optimizer / scheduler / update | 构造器收模型和上下文。调度器收阶段配置与从 1 开始的轮次，返回基础学习率，参数组可带 lr_scale。特殊 update 收优化器、Step 与上下文，承担本批反向与更新。 |
| transfer / freeze | 前者在同次预训练后返回模型及继承记录。后者在每轮 train() 后切换梯度与 dropout。跨阶段换网时在 transfer 构建下游、显式拷贝可继承组并保留目标设备、布局指纹和必需统计。 |
| prediction_step | 只接收模型、无标签批次和上下文，返回每用户一个 logit。平台统一执行 sigmoid、去补位、覆盖核对、概率检查和六位小数导出。 |

批次保留原来的数值、枚举、历史值及其已知位、在场标志、静态数值和枚举、补位位。预训练和推理 label 均为空。历史已知值属于获准特征，不能拿当前标签补全。模型只看到张量，用户 ID 由平台保留。原始事件、稀疏字段等扩展需在适配层声明相应布局与可见性，现有事件路径使用已有投影。通用协议未引入任意事件源。

### 只换基线的任务头

[PanelParts](../../model/panel_parts.py) 将列选择、编码、混合、投影、主干、池化、读出、任务头和事件分支分别交给构造器。以下例子给任务头增加非线性，保留默认主干和当前配置选用的池化。

```python
from dataclasses import replace
from model.algorithm import AlgorithmSpec
from model.algorithm_config import Baseline
from model.catalog import panel_parts

def parts(ctx):
    from torch import nn
    def head(width, outputs):
        return nn.Sequential(nn.Tanh(), nn.Linear(width, outputs))
    return replace(panel_parts(ctx), head=head)

ALGORITHM = AlgorithmSpec("nonlinear_head", 1, Baseline, panel_parts=parts)
```

将声明加入 catalog.registry 的静态清单。模型构建时才导入张量依赖，预检阶段可解析配置。改变参数名或形状后不能沿用旧权重。历史事件、首周、会话、曲库、序数与辅助监督仍走原有域规则。布局核验、参数创建顺序和执行顺序分别保留，防止改变随机初始化和归约次序。

## 配方和实验

[严格配置](../../model/algorithm_config.py) 将新配方的 model、pretrain、finetune 和 inference 分开。新字段按 schema 校验。原配方的 model/train 仍按旧规则解码，再映射到同一管线，保留原始摘要。新旧语法不混用。两阶段可分别设置轮次、批量、学习率、Adam/AdamW、权重衰减、固定或余弦调度和 dropout。NEXT 共享宽度、层数、列序和分组。微调可额外设置 freeze_epochs、body_lr_scale 与 history_aux。冻结轮数等于总轮数时不允许配置无效的主干学习率比例或历史辅助。余弦调度从原学习率降至十分之一，单轮保持原值。

[覆盖规则](../../rsi/overlay.py) 对对象递归合并，数组和标量整体替换。null 仅在该字段本身允许时合法。关闭预训练清除整节，须同步将初始化改成 random、去掉非零历史辅助，并登记所有生效叶子变化。每份 overlay 要有 base_sha256、factors 与 patch。先按原配方展开默认值，核对基线摘要，再合并并重新解码，逐一核对所有差异。空变更、漏报因素、多报因素和隐式预算变化均拒绝。原生 recipe 携带基线、差异与任务，训练和推理重算。此记录供审计，正式因子仍由独立计划核验。

| 流程 | 支持范围 |
| --- | --- |
| 随机监督、同窗预训练和随机匹配对照 | baseline、next 的 supervised 与 matched。matched 开启预训练要求 pretrained，关闭时用 random。 |
| 上游初始化 | 启动器核对成功产物签名与父链。当前接收同任务、同训练窗、同切分和兼容结构的一级来源。通过 --init 显式传入。此处为基线 upstream 路径，NEXT 使用下行的快照协议。 |
| 一个主干分配给不同下游 | NEXT 可在第一次监督更新前保存主干。每个接收任务独立核验签名链、来源、截止期、特征、训练与留出用户、拟合坐标。[复现一个上游与三个下游](checkpoints.md)。 |
| 比较历史目标、冻结或组件 | 可从同一快照只改微调方式。比较不同预训练目标时两臂分别完整重训。 |

[rsi.propose](../../rsi/propose.py) 的既有候选共用覆盖与单因素检查。多种子、窗口、配对、依赖、失败与重试继续走 rsi.plan、dag_ledger 与 launcher 原路径。开发预检不改变正式计划白名单。受保护的 NEXT 同窗训练仍只接受 [history_training.profiles](../../launcher/history_training.py) 核对的旧登记配方。新 JSON 可走开发启动器与[原生 RSI 演练](search.md)，不能直接送入正式服务。资源峰值、签名、金丝雀和独立评测须另行验收。
