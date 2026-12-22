"""04 §2。单因素合成对照共用用户划分。只验证改动与成本，不据此选择业务模型。"""

import argparse
import json
from pathlib import Path
import time

from experiments.pwm.next_config import Options, check
from experiments.pwm.next_smoke import smoke


# 改初始化只能与同样关闭辅助项的配方比较，不能把两个因素合并归因。
CONTROLS = (
    ("full", None, "默认基线", Options(), False),
    ("no_aux", "full", "解冻时保留历史辅助任务是否有增益", Options(auxiliary=0), True),
    ("random", "no_aux", "保持分位数边界，预训练权重是否有增益", Options(init="random", auxiliary=0), True),
    ("last", "full", "查询相对最后有效状态是否有增益", Options(readout="last_state"), True),
    ("mean", "full", "查询相对有效状态均值是否有增益", Options(readout="mean_state"), True),
    ("single", "full", "多个字段组是否值得额外的同期交互", Options(grouping="single"), False),
    ("no_mask", "full", "联合人工遮蔽与重建是否有增益", Options(mask_prob=0, mcm_weight=0), False),
    ("factored", "full", "仅跨期传递状态能否保留历史信息", Options(attention="factored"), False),
)


def controls(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, parent, question, options, share in CONTROLS:
        start = time.perf_counter()
        result = smoke(options, out/name, shared_core=out/"full"/"pretrain" if share else None)
        elapsed = time.perf_counter() - start
        steps = lambda stage: sum(len(r["batches"]) for r in result[stage])
        rows.append(dict(key=name, parent=parent, question=question, config=options.document(),
                         initialization=result["initialization"], pre_steps=steps("pretrain"), sft_steps=steps("sft"),
                         parameters=result["total_parameters"], reload_error=result["max_reload_error"],
                         elapsed_seconds=round(elapsed, 4), final_validation_loss=result["sft"][-1]["validation"]["loss"]))
    data = dict(synthetic=True, registrable=False, controls=rows)
    (out/"controls.json").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n",
                                     encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(Options.load(args.config) == Options(), "对照实验要求原始 next_full 配置")
    for r in controls(args.out):
        print(r["key"], r["pre_steps"], r["sft_steps"], r["parameters"], r["elapsed_seconds"],
              f"{r['final_validation_loss']:.7f}", r["reload_error"])


if __name__ == "__main__":
    main()
