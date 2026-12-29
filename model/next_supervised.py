"""04 §2、01 §6、§8。NEXT 同窗共享输入与骨干，主任务只在锚点输出。

只接收匿名、全数值的周期面板。01 §6 的有限数值没有缺失哨兵，不能把合法的 -101
改成缺失。周期缺席与补位靠两个上游掩码处理。真实全零期参与分位数校准与建模。
训练与推理共享列序和周期定义。只在显式的历史目标路径提供未遮蔽分箱坐标。
"""
from __future__ import annotations

from model.config import recipe_sha256
from model.errors import ModelError
from model.next_core import NumericMixer, SAMPLE_SIZE, SAMPLE_SEED, present, sample_rows
from model.next_fields import PERIODS, field_groups
from model.pwm import _layout
from panel_io.reader import chunk_slices


class NextMixer(NumericMixer):
    """布局与签名属于平台适配。核心只接收排列和分组。"""

    def __init__(self, raw, cfg, depth=6, *, dim=256, group_size=0, event_token=False,
                 trajectory="off", absence_state="off", tokenizer="piecewise", interaction="off"):
        self.options = dict(dim=dim, group_size=group_size, event_token=event_token,
                            **({"trajectory": trajectory} if trajectory != "off" else {}),
                            **({"absence_state": absence_state} if absence_state != "off" else {}),
                            **({"tokenizer": tokenizer} if tokenizer == "plr" else {}),
                            **({"interaction": interaction} if interaction != "off" else {}))
        self.depth = depth
        if (not raw.n_numeric or raw.n_enum or raw.n_hist or raw.n_static_numeric
                or raw.static_enum_n_values or not 1 <= raw.n_periods <= PERIODS):
            raise ModelError("01 §6、§10：NEXT 仅支持 1 至 64 期纯数值面板，不得遗漏历史、枚举或静态列")
        plan, order = _layout(raw)
        self.cfg, self.plan, self.raw = cfg, plan, raw
        attention = "joint" if cfg.pwm == "block" else "factored"
        self.groups = field_groups(plan.numeric_group_ids, group_size)
        self.attention, self.order = attention, order["numeric"]
        signature = bytes.fromhex(recipe_sha256(self.audit()))
        super().__init__(plan.numeric_group_ids, plan.n_periods, self.order,
                         chunk_slices(plan.n_numeric, cfg.column_chunks), attention,
                         cfg.pwm_backbone == "next_full", signature, **self.options)

    def audit(self):
        ids = [None]*self.plan.n_numeric
        for group, members in enumerate(self.groups):
            for i in members:
                ids[i] = group
        options = self.options if self.options != dict(dim=256, group_size=0, event_token=False) else {}
        return dict(**options, **({} if self.depth == 6 else dict(depth=self.depth)),
                    backbone=self.cfg.pwm_backbone, attention=self.attention, input=self.raw.to_json(),
                    order=list(self.order), group_ids=ids, members=self.groups, tasks=list(self.cfg.tasks),
                    readout="query_last_valid", activation="present_and_pad", statistic="observed_training_rows",
                    limit=SAMPLE_SIZE, seed=SAMPLE_SEED, pretraining=self.cfg.pwm_backbone == "next_full")
