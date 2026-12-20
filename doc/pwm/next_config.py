"""04 §2、01 §8–10。独立的 next_full 张量实验，描述输入语义，不读取业务表。

前缀是本实验合成列的声明。正式匿名面板须另行证明语义分组和事件可见时间，
不能从原业务列名推断输入，也不能把未来任务标签用作历史事件。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path


def check(condition, reason):
    if not condition:
        raise ValueError("01 §8–10、04 §2：next_full " + reason)


def _unique(pairs):
    check(len(dict(pairs)) == len(pairs), "配置含重复字段")
    return dict(pairs)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def _name(value):
    return type(value) is str and value.strip() == value and bool(value)


def _weight(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


@dataclass(frozen=True)
class Event:
    """available_offset 相对于所在周期末。延迟结果必须先在上游移到可见期。"""

    name: str
    binary: bool
    available_offset: int
    pos_weight: float = 1.0
    label_weight: float = 1.0

    def __post_init__(self):
        check(_name(self.name) and type(self.binary) is bool, "事件名称或类型无效")
        check(type(self.available_offset) is int and self.available_offset <= 0, f"事件 {self.name} 尚不可见")
        check(_weight(self.pos_weight) and _weight(self.label_weight), f"事件 {self.name} 权重无效")


@dataclass(frozen=True)
class Task:
    name: str
    weights: tuple[float, float] = (1.0, 1.0)
    mission_weight: float = 1.0
    focal: bool = False

    def __post_init__(self):
        check(_name(self.name) and type(self.focal) is bool, "任务名称或损失类型无效")
        check(isinstance(self.weights, tuple) and len(self.weights) == 2 and all(map(_weight, self.weights))
              and _weight(self.mission_weight), f"任务 {self.name} 权重无效")


@dataclass(frozen=True)
class Panel:
    columns: tuple[str, ...]
    events: tuple[Event, ...]
    tasks: tuple[Task, ...]
    unit: str = "week"

    def __post_init__(self):
        check(self.unit in ("week", "month"), "周期只接受周或月")
        check(all(isinstance(x, tuple) for x in (self.columns, self.events, self.tasks))
              and self.columns and all(map(_name, self.columns)), "需要非空有序的数值列")
        check(all(isinstance(e, Event) for e in self.events), "缺少历史事件定义")
        check(self.tasks and all(isinstance(t, Task) for t in self.tasks)
              and sum(t.mission_weight for t in self.tasks) > 0, "任务权重总和必须为正")
        names = (*self.columns, *(e.name for e in self.events), *(t.name for t in self.tasks))
        check(len(names) == len(set(names)), "列、事件或标签重名")


def groups_for(columns, *, single=False):
    """按前缀初次出现顺序分组，先分块，再合并最小相邻对。完全相等时选最左边。"""
    check(columns and len(columns) == len(set(columns)) and all(map(_name, columns)), "列名重复或为空")
    if single:
        return [list(range(len(columns)))]
    mapping = {}
    for index, col in enumerate(columns):
        prefix, mark, _ = col.partition("__")
        mapping.setdefault(prefix if mark else "_misc", []).append(index)
    groups = [g[i:i+32] for g in mapping.values() for i in range(0, len(g), 32)]
    while len(groups) > 24:
        j = min(range(len(groups)-1), key=lambda k: len(groups[k]) + len(groups[k+1]))
        groups[j:j+2] = [groups[j] + groups[j+1]]
    check(sorted(c for g in groups for c in g) == list(range(len(columns))), "分组没有覆盖每列恰好一次")
    return groups


@dataclass(frozen=True)
class Options:
    """基线之外，只开放有独立验收的单因素对照。"""

    drop_columns: tuple[str, ...] = ()
    grouping: str = "prefix"
    chunk_size: int = 16
    mask_prob: float = 0.15
    mcm_weight: float = 0.5
    readout: str = "query"
    init: str = "pretrained"
    auxiliary: float = 0.1
    attention: str = "joint"

    def __post_init__(self):
        check(isinstance(self.drop_columns, tuple) and all(map(_name, self.drop_columns))
              and len(set(self.drop_columns)) == len(self.drop_columns), "剔除列须为不重复的列名")
        check(self.grouping in ("prefix", "single"), "不支持 arch.grouping")
        check(self.attention in ("joint", "factored"), "不支持 arch.attention")
        check(type(self.chunk_size) is int and self.chunk_size > 0, "arch.chunk_size 必须为正整数")
        check(_weight(self.mask_prob) and self.mask_prob <= 1 and _weight(self.mcm_weight), "遮蔽参数不合法")
        check(self.readout in ("query", "last_state", "mean_state"), "不支持 sft.readout")
        check(self.init in ("pretrained", "random") and _weight(self.auxiliary), "初始化或辅助损失权重无效")

    def document(self):
        return {
            "arch": dict(d_model=256, layers=6, heads=8, ffn_mult=2.6667, dropout=0.1, numeric="ple",
                         num_bins=32, field_dim=16, grouping=self.grouping, max_group_size=32, max_groups=24,
                         chunk_size=self.chunk_size, value_target="binned", max_horizon=2, max_periods=64,
                         calendar=False, missing_value=-101, drop_columns=list(self.drop_columns), attention=self.attention,
                         label_embed="linear", label_classes=64, temporal_contrast="none", zero_row_embed=False),
            "pretrain": dict(horizons=[1, 2], w_value=1, w_event=1, w_horizon=0.5,
                             field_mask_prob=self.mask_prob, w_mcm=self.mcm_weight, hl_gauss_sigma=0.75,
                             w_jepa=0, sigreg_weight=1, sigreg_projections=64),
            "sft": dict(readout=self.readout, aux_pretrain_weight=self.auxiliary, rank_weight=0, init=self.init,
                        supervision="last", decomp_mode="none", num_factors=0, decomp_weight=0.5, aux_cont_dim=0,
                        aux_cont_weight=0.2, aux_cont_delta=1, ple_adapt="none"),
            "train": dict(layer_decay=1, head_lr_mult=1, bf16=False, step_chunks=1),
        }

    @classmethod
    def load(cls, path: Path):
        doc = read_json(path)
        template = cls().document()
        check(type(doc) is dict and doc.keys() == template.keys(), "配置分区不完整或多余")
        for section, defaults in template.items():
            row = doc[section]
            check(type(row) is dict and row.keys() == defaults.keys(), f"{section} 存在缺失或多余参数")
        a, p, s = doc["arch"], doc["pretrain"], doc["sft"]
        check(type(a["drop_columns"]) is list, "arch.drop_columns 须为列表")
        parsed = cls(tuple(a["drop_columns"]), a["grouping"], a["chunk_size"], p["field_mask_prob"],
                     p["w_mcm"], s["readout"], s["init"], s["aux_pretrain_weight"], a["attention"])
        for section, options in parsed.document().items():
            for key, expected in options.items():
                actual = doc[section][key]
                check(json.dumps(actual) == json.dumps(expected),
                      f"不支持 {section}.{key}={actual!r}，要求 {expected!r}")
        return parsed
