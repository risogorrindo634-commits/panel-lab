# 一次预训练，主任务推理与独立微调

[上游配方](recipes/search/export.json) 在最后一个预训练更新与第一个监督更新之间，导出 `backbone.safetensors`。原训练随后照常完成微调。启动器把快照、配置、报告、最终权重一起签名封存。上游失败时整份产物无效。下游只读取快照里的 mix、body 参数，重新拟合训练统计并核对一致性，重新构造读出、任务头和优化器。上游最终监督权重不用于初始化。记账仍继承全部上游用量，包括上游可见的监督。

[接收方声明](recipes/search/recipients.json) 中，same 先冻结一轮再解冻，frozen 仅把冻结轮数改成两轮。another 切换到另一个任务、全程冻结并用 Focal，演示接收能力，不作单因素对照。每个任务分别运行无标签推理。

## 直接使用主任务的最终模型

一次导出已经完成了主任务的监督微调。如果只想用这份模型推理，可以在交给 `rsi.transfer_flow.advance` 的计划中显式登记 `predict_primary`。以[上游配方](recipes/search/export.json)为基础的单任务示例如下。

```python
from pathlib import Path
from rsi.schema import read

recipe = read(Path("doc/algorithms/recipes/search/export.json"))
recipe["pretrain"].update(epochs=2, weight_decay=.0001)
recipe["finetune"].update(epochs=10, batch_size=32, scheduler="cosine",
                          weight_decay=.0001, history_aux=.1)
spec = dict(task="primary", seed=17, export=recipe, targets={}, predict_primary=True)
```

| 节点 | 等待什么 | 使用的产物 |
| --- | --- | --- |
| `export` | 主任务训练输入、配方和预训练范围核验 | 预训练结束冻结共享快照，再在同次训练中完成微调 |
| `primary-predict` | `export` 成功并封存 | 导出任务最终模型与主任务无标签推理视图 |
| `sft-任务` | `export` 成功并封存 | 预训练快照与该接收方的训练视图 |
| `predict-任务` | 本路微调成功并封存 | 本路微调的最终模型与对应无标签推理视图 |

接收方为空时只发前两项。保留接收方时，主任务推理与各路微调可以并行。任何已发任务失败都停止新派发，排空并核对其余已发任务。旧计划未登记该开关时，仍只为接收方推理，已有请求不能补开。

执行端必须另行核验推理权限和签名。宿主只做请求编排和结果核对，不读取用户预测。真实训练内服务仍限定末轮留出验证，禁止将这里的推理请求送往该服务。独立推理的合成验收只检查执行顺序、继承、分支隔离与重放，不能产生真实算法结论。

```bash
python3 -m pytest -q tests/test_backbone_checkpoint.py tests/test_transfer_recovery.py
```

[单任务用例](../../tests/test_backbone_checkpoint.py)用 64 个合成用户，先做两轮历史学习，再做十轮主任务微调，首轮冻结。训练与推理两次模拟收件延迟，恢复时只查原请求。多路用例还核对主任务直接推理与相同配方重做后半段的合成预测文件摘要。

## 从合成数据复现

[自动编排](windows.md#一份预训练快照的下游任务)提供一次导出、并列微调和逐项推理。在同一组测试中，实际调用受保护启动器并检查恢复不会重复发起训练。下面保留手动分解命令供逐步核对。

断线后用同一计划和工作目录再次调用 `rsi.transfer_flow.advance`。宿主先查询所有已发请求，再派发就绪任务。正常情况下，一路微调完成即可推理，不用等其他路。若任一路失败，不再提交新任务，仍核对其他已发请求。此时 `failed` 列出失败任务，有在途任务时 `state` 仍为 `waiting`。待 `waiting` 列表清空才返回终态 `failed`。请求消失、父结果缺失或验签失败都不能通过重新提交解决。此接口不会重试，也不代替执行端结算。

在仓库根目录中使用 Bash，已安装开发依赖。以下临时密钥仅用于这个合成例子，不能用于部署。两个合成任务故意采用同一特征、用户和时间窗，检查切换任务标识及各自标签视图的行为。验证数值与拒绝路径可直接执行 `python3 -m pytest tests/test_backbone_checkpoint.py`。

```bash
set -eu
export OMP_NUM_THREADS=1
run=$(mktemp -d)
run=$(cd "$run" && pwd -P)
python3 - "$run" <<'PY'
import os
import sys
from pathlib import Path
from data_tools.synth import SynthConfig, make_panel
from panel_io.views import export_view
root = Path(sys.argv[1])
key = root / "key"
key.write_bytes(os.urandom(32))
key.chmod(0o600)
for task in ("primary", "other"):
    folder = root / task
    cfg = SynthConfig(n_users=107, n_numeric=7, n_enum=0, n_hist=0, n_static_numeric=0,
                      n_static_enum=0, tasks=(task,), seed=13, test_share=.25)
    make_panel(cfg).write(folder / "source")
    for role in ("train", "predict"):
        export_view(folder / "source", folder / role, training=role == "train")
PY
common=(--key "$run/key" --registry "$run/registry")
python3 -m launcher train "${common[@]}" --task primary --seed 17 \
  --panel "$run/primary/train" --recipe doc/algorithms/recipes/search/export.json \
  --out "$run/parent" -- --quiet
python3 -m rsi.transfer --init "$run/parent" \
  --targets doc/algorithms/recipes/search/recipients.json --out "$run/plans"
for name in same frozen another; do
  task=primary
  if [ "$name" = another ]; then task=other; fi
  python3 -m launcher train "${common[@]}" --task "$task" --seed 17 \
    --panel "$run/$task/train" --recipe "$run/plans/$name/recipe.json" \
    --init "$run/parent" --out "$run/ft-$name" -- --quiet
  python3 -m launcher predict "${common[@]}" --task "$task" \
    --model "$run/ft-$name" --panel "$run/$task/predict" \
    --out "$run/pred-$name" -- --quiet
done
printf '%s\n' "$run"
```

## 如何核对

1. 查看 `plans/dependencies.json`。每个接收方都绑定原任务、接收任务、父记录摘要、配方及生效摘要。计划端校验附件，不接触签名密钥，`execution_authorized` 固定为 false。示例循环逐一调用既有启动器，未接入正式服务自动派发。
2. 启动器核验签名、登记副本、父链及文件。训练再核对来源与配方、任务、种子、单窗、特征内容、可见期、训练和验证用户摘要、拟合坐标及参数组。任一条件不能核验时拒绝。只支持一级上游，禁止额外上游、跨窗、跨域和任意权重文件。
3. 查看每个 `ft-*/train_report.json`。没有再次预训练，`pipeline.transfer.upstream` 指向同一份快照。same 与上游一体训练的最终参数逐张量一致，阶段标识缓冲 mix.signature 单独核验。全程冻结的两个分支共享参数与快照逐张量一致。`pred-*/access_log.json` 分别追溯微调与预训练来源。

约束见 00 §5.3、01 §8–9、03 §1.1 及 05 §3。跨任务的合成例子只验证证据完整时的代码路径。真实任务还须满足各自的数据授权、上游范围及独立服务核验。

## Yambda 首窗的训练内迁移验收

受保护版本 15 增加单独登记的 `next-yambda-holdout-v1`。旧训练批次仍拒绝独立推理。
本轮只回答一个问题，三项业务任务能否共享同一份预训练参数、分开训练并各自覆盖训练内留出人群。
不比较模型优劣，不动测试或锁定窗口，不用这一轮选择种子或训练轮数。

| 任务 | 过去四周入组 | 未来四周正例 |
| --- | --- | --- |
| `drop_50` | 至少 20 次有效收听 | 有效次数严格低于历史的一半 |
| `drop_75` | 同上 | 有效次数严格低于历史的四分之一 |
| `drop_days_50` | 同上 | 有有效收听的天数严格低于历史的一半 |

窗口为 W0–11。结果来自 W12–15，仅在 W15 已完整揭晓时使用。三个任务复用
`adapters.panels` 的标签函数。前两项存在包含关系，第三项衡量活跃天数，
三项跑通本身不能证明跨域泛化。预训练和统计拟合均排除留出用户。

1. 在已采纳主干的外网安装上，由独立准备进程调用
   `adapters.transfer_export.prepare(trust=..., inputs=..., source=..., plan=..., output=...)`。
   参数均为绝对 Path，沿用已登记 Yambda 周表、来源登记和只选 W11 的训练计划，输出使用新目录。
   准备端复验版本、周表文件摘要、训练人群和生成期间的稳定性。按 ladder 哈希选取 1%，
   用不同的 val_split 哈希留出四分之一。每个任务各交一份训练投影和仅有留出特征与名单的推理投影。
   迁移面板标识为 T11。六份投影按任务表顺序、先训练后推理计算摘要，共同绑定 W11 交付。
2. 部署端用原设备账本和 `pwm-public-v1` 入口，将本批 export 指向新交付。冻结、签发和执行
   都要核验新增的 transfer 声明与六份投影。原批次在途记录须先结清。原来的训练视图、单任务配方
   或单独的宿主意向均不能用来签发这个图。任何一份额外名单、标签、不同人群或特征均停止派发。
3. [普通研究配方](../../recipes/next_transfer.json) 登记假设、停止条件、种子、分块和训练参数。
   修改这些参数只需更新配方，按新批次重新冻结。目标、数据范围、读数权限、父链和计量不能由配方改写。
   本次只用种子 17。原生 NEXT 的宽度为 256、六层、八头、32 箱，按两块处理字段。预训练两轮，
   学习率 0.0003，在首个监督更新前保存主干。主任务同一进程继续微调。两项接收任务只从
   `backbone.safetensors` 读取共享参数，独立拟合并核对统计量、重建任务头。三路微调各两轮，
   首轮冻结，次轮解冻，学习率 0.0001。各阶段批量 32，权重衰减 0.0001。为让三路的
   微调条件一致，本次流程验证均关闭历史辅助损失。E、J 仍是原研究的参考定义，本次不训练对照。
4. 上游封存后，主任务推理和两路微调可并发。接收任务完成后，只能用本路的最终模型推理。
   每次启动均经独占设备与沙箱，父记录由受保护登记目录校验。按节点核对签名、实际用量、
   任务和名单。训练计三次，推理计三次，六项都计卡时，评测查询为零。失败时停止新派发，
   已发任务继续结算。研究端只接收任务、角色、回执摘要和消耗。任何一项不全均不得标记完成。

本地反例和合成流程用 `python3 -m pytest -q tests/test_yambda_transfer.py`。
合成数据与测试密钥只用于检验程序，实际执行仍须经外网安装和独立执行服务。

### 在单个完整训练窗扩大人群

在独立准备端的只读计划中增加整数 `transfer_percent`，允许 1、10、100，省略沿用 1。对应的 `transfer` 分别是 `next-yambda-holdout-v1`、`next-yambda-holdout-p10-v1` 和 `next-yambda-holdout-p100-v1`。仅适用于经过核验的 Yambda 三任务训练内研究。大档必须使用登记的配对研究配方。研究 Agent 和模型不能通过配方改变人群。

训练分片、监督名单要求截止周及前三周至少 20 次合格播放、固定 ladder 哈希与单独的 25% 留出哈希不变。训练人群随档位嵌套，旧留出用户不会进入新档的拟合。每档独立准备六个视图，重新登记输入、目标、随机对照及试验消耗。执行端验证每位用户属于指定档位，并拒绝将低档原样改名。完整性依赖准备端对全量训练来源和生成清单的核验。不能凭训练人数比例反推已通过核验。

先在 10% 档检验方向预测与分解注意力，再按设备实测和剩余预算决定是否扩到 100%。每档内匹配模型、种子、批量和步数，分开报告相对随机组的差值。固定轮数下扩量也增加更新次数，另做等步数比较才能区分数据和计算量的贡献。跨档不续用快照，不把重叠人群当作独立复验。扩大档位没有开启测试查询、晋级或生产发布。

#### 只扩大无标签历史

要识别预训练人群的作用，使用只读准备计划中的 `"transfer_percent": 10, "supervised_percent": 1`。也支持 100 与 1。省略监督比例时两者相同。U11 表示扩大历史的独立投影，T11 保留同档口径。U11 外圈留出用户不写入任何视图，新增非留出用户只写锚点及之前共 12 周的特征，三份标签表、应评名单、留出特征与 1% 对照保持一致。统计量仍在原监督训练用户拟合。上游预训练报告和快照接收方各自通过读取账本重建历史用户摘要，同时独立核对监督用户、留出、冻结特征和统计量。接收方的历史名册核对不产生额外预训练更新。

先固定预训练批量、轮数和微调配方做规模实验，再按实际步数核对等更新对照。按各档内的随机初始化比较，分别记录预训练和监督的用户数、更新数、耗时与峰值显存。该比较没有独立锁定数据，不能当作跨域或挑战结论。

#### 低活跃历史与独立后移窗

只读计划中设置 `"include_sparse": true, "transfer_percent": 10, "supervised_percent": 1` 可生成 V 类视图。预训练比例也可为 1 或 100。观察窗至少有一周出现记录、未达到监督门槛的用户只贡献可见历史。全窗从未出现、额外留出和测试用户不参与。比较 V 与同档 U（1% 时为 T），固定监督名单、统计量与标签。执行端用匿名周计数复原资格，检查投影和登记人群，拒绝没有新增低活跃用户的 V。

各类投影的截止周 e 从完整 12 周历史和已揭晓四周结果推导，当前为 11 至 19。只准备一个 `train_ends: [e]`，可用时点为 e+4。源清单必须证实连续覆盖、可观测负例和训练截止，不完整就不派发。物理周 e−11 至 e 为输入，标签只用后四周。锚点不是月末时只给金丝雀补零。T、U、V 加截止周标识投影，同一配方后移也必须绑定新的登记与目录，不能借用已投递的旧视图。重叠训练窗仅用于稳健性检查，不能充当独立锁定。

## NEXT 周行为迁移验收

训练来源决定用户切分、采样档位、列定义和可用任务。仅更改数据集名无法复用旧凭据。Yambda 视图继续保留三项任务，v2 [起始研究](../../recipes/README.md#next-研究配方)只训练 `drop_50`。VK-LSVD 的周计数视图提供 `drop_50` 和 `drop_75`，不推算活跃天数。两个任务使用同一批最近四周有效行为至少 20 次的用户，分别检验未来四周有效次数是否严格低于历史的二分之一、四分之一。

VK 初始研究在 [入口索引](../../recipes/transfer_starts.json) 中按完整研究摘要定位。来源清单将 W11 至 W20 各窗监督的可用期都登记为 W24。首发选 W20，观测 W9 至 W20，监督 W21 至 W24。W15 的结果不能提前当作 W19 已知。准备端、执行端与研究声明分别复核时点和投影。

运行 `python3 -m pytest tests/test_vk_transfer.py tests/test_yambda_transfer.py tests/test_g0_short_transfer.py` 可验证双任务图、父快照、独立推理、同输入树配置和原有报告精度。样例用合成数据，不产生真实收益结论。训练内留出不能作为跨期证据，观看时长可见期问题见[基准说明](../research/benchmark.md)。

VK 大规模来源准备可向 `adapters.transfer_export.prepare` 显式传入正整数
`workers`，默认 1。先并行核对来源摘要，再按周并行聚合，按周序交付。
结束前再次核对来源。并行度由准备端按内存和存储带宽设置，不改变训练抽样或 NPU 并发。
