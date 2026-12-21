# 一次预训练，独立微调三次

[上游配方](recipes/search/export.json) 在最后一个预训练更新与第一个监督更新之间，导出 `backbone.safetensors`。原训练随后照常完成微调。启动器把快照、配置、报告、最终权重一起签名封存。上游失败时整份产物无效。下游只读取快照里的 mix、body 参数，重新拟合训练统计并核对一致性，重新构造读出、任务头和优化器。上游最终监督权重不用于初始化。记账仍继承全部上游用量，包括上游可见的监督。

[接收方声明](recipes/search/recipients.json) 中，same 先冻结一轮再解冻，frozen 仅把冻结轮数改成两轮。another 切换到另一个任务、全程冻结并用 Focal，演示接收能力，不作单因素对照。每个任务分别运行无标签推理。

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
from panel_io.synth import SynthConfig, make_panel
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
