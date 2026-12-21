"""04 §2、01 §6、§8。NEXT 同窗共享输入与骨干，主任务只在锚点输出。

只接收匿名、全数值的周期面板。01 §6 的有限数值没有缺失哨兵，不能把合法的 -101
改成缺失。周期缺席与补位靠两个上游掩码处理。真实全零期参与分位数校准与建模。
训练与推理共享列序和周期定义。只在显式的历史目标路径提供未遮蔽分箱坐标。
"""
from __future__ import annotations

import numpy as np
import torch

from model.config import recipe_sha256
from model.errors import ModelError
from model.next_attention import Backbone, HEADS, INNER
from model.next_fields import D, PERIODS, FieldProjection, field_groups, quantile_stats, validate_stats
from model.pwm import _layout
from panel_io.reader import chunk_slices


SAMPLE_SIZE = 65536
SAMPLE_SEED = 6


def present(batch):
    """[B, P]。不用数值大小代替有效性，尤其是合法的零行为。"""
    return (batch.present[..., 0] > 0.5) & (batch.pad_mask[:, None] > 0.5)


def sample_rows(batches, width, limit=SAMPLE_SIZE):
    """01 §8。在有效的训练用户期上等概率选最小的随机优先级。所有列共享同一组行。

    仅使用 norm_stats 的特征读取器。保留至多两倍上限加一个批次再压缩，
    避免反复搬运整张蓄水池。随样本流顺序产生随机数，分批边界不影响结果。
    """
    rng = np.random.default_rng(SAMPLE_SEED)
    values, priorities, size, threshold, steps = [], [], 0, 1., 0
    for batch in batches:
        if batch.label is not None or batch.numeric.device.type != "cpu" or batch.numeric.shape[-1] != width:
            raise ModelError("01 §8：NEXT 校准只接受训练人群的无标签同宽特征")
        steps += 1
        active = np.flatnonzero(present(batch).numpy())
        ranks = rng.random(len(active))
        take = ranks < threshold
        if not take.any():
            continue
        rows = batch.numeric.numpy().reshape(-1, width)[active[take]]
        values.append(rows)
        priorities.append(ranks[take])
        size += len(rows)
        if size >= 2*limit:
            pool = np.concatenate(priorities)
            idx = np.argpartition(pool, limit-1)[:limit]
            values = [np.concatenate(values)[idx]]
            priorities = [pool[idx]]
            size, threshold = limit, priorities[0].max()
    if not steps:
        raise ModelError("01 §8：NEXT 缺少训练统计批次")
    if not size:
        return torch.empty((0, width)), steps
    selected = np.argsort(np.concatenate(priorities), kind="stable")[:limit]
    return torch.from_numpy(np.concatenate(values)[selected]), steps


class NextMixer(FieldProjection):
    """声明组按匿名标识的规范顺序分块。原始列序和分组均受权重指纹约束。"""

    def __init__(self, raw, cfg):
        if (not raw.n_numeric or raw.n_enum or raw.n_hist or raw.n_static_numeric
                or raw.static_enum_n_values or not 1 <= raw.n_periods <= PERIODS):
            raise ModelError("01 §6、§10：NEXT 仅支持 1 至 64 期纯数值面板，不得遗漏历史、枚举或静态列")
        plan, order = _layout(raw)
        super().__init__(field_groups(plan.numeric_group_ids), plan.n_numeric)
        self.cfg, self.plan, self.raw = cfg, plan, raw
        self.chunks = chunk_slices(plan.n_numeric, cfg.column_chunks)
        self.attention = "joint" if cfg.pwm == "block" else "factored"
        self.order = order["numeric"]
        idx = None if self.order == tuple(range(raw.n_numeric)) else torch.tensor(self.order, dtype=torch.long)
        self.register_buffer("numeric_order", idx, persistent=False)
        self.register_buffer("signature", torch.tensor(list(bytes.fromhex(recipe_sha256(self.audit()))),
                                                       dtype=torch.uint8))
        self.mask_embed.requires_grad_(cfg.pwm_backbone == "next_full")
        self.missing_embed.requires_grad_(False)
        self.ready = False

    def audit(self):
        ids = [None]*self.plan.n_numeric
        for group, members in enumerate(self.groups):
            for i in members:
                ids[i] = group
        return dict(backbone=self.cfg.pwm_backbone, attention=self.attention, input=self.raw.to_json(),
                    order=list(self.order), group_ids=ids, members=self.groups, tasks=list(self.cfg.tasks),
                    readout="query_last_valid", activation="present_and_pad", statistic="observed_training_rows",
                    limit=SAMPLE_SIZE, seed=SAMPLE_SEED, pretraining=self.cfg.pwm_backbone == "next_full")

    def numeric(self, values):
        return values if self.numeric_order is None else values.index_select(-1, self.numeric_order)

    @torch.no_grad()
    def fit(self, batches):
        if self.ready:
            raise ModelError("01 §8：NEXT 不得重拟合分位数")
        values, steps = sample_rows(batches, self.raw.n_numeric)
        values = self.numeric(values)
        if not torch.isfinite(values).all():
            raise ModelError("01 §6：NEXT 观测到非有限面板数值")
        self.set_stats(*quantile_stats(values, torch.ones_like(values, dtype=torch.bool)))
        self.ready = True
        return dict(norm_stats=steps, bins=steps)

    def _load_from_state_dict(self, state, prefix, *args):
        # 逐项校验后再接受校准标志，避免每个 NPU 批次在前向时回读标量。
        self.ready = False
        for name in ("signature", "perm", "inverse", "dropped"):
            actual = state.get(prefix + name)
            ref = getattr(self, name)
            if actual is None or actual.dtype != ref.dtype or not torch.equal(actual.cpu(), ref.cpu()):
                raise ModelError(f"03 §1：NEXT 列顺序、投影分组或骨干与配方不符（{name}）")
        flag = state.get(prefix + "calibrated")
        if flag is None or flag.dtype != torch.bool or flag.ndim or not flag.item():
            raise ModelError("01 §8：NEXT 缺少已校准的训练统计量")
        try:
            validate_stats(state[prefix+"edges"], state[prefix+"bin_count"], self.plan.n_numeric)
        except (KeyError, ValueError) as exc:
            raise ModelError(f"03 §1：NEXT 统计边界核对失败，{exc}") from exc
        super()._load_from_state_dict(state, prefix, *args)
        self.ready = True

    def encode(self, batch, *, supervise=False, mask=False):
        """01 §8。遮蔽只影响历史预训练的输入；无效期、原始坐标和分位点不随掩码改变。"""
        if batch.label is not None:
            raise ModelError("01 §8：NEXT 编码器只接受无标签输入")
        if mask and (not supervise or not self.training or self.cfg.pwm_backbone != "next_full"):
            raise ModelError("04 §2：仅 next_full 训练中的历史预训练阶段可以人工遮蔽")
        if not self.ready:
            raise ModelError("01 §8：NEXT 尚未完成训练分位数校准")
        x = self.numeric(batch.numeric)
        if x.shape[1:] != (self.plan.n_periods, self.plan.n_numeric):
            raise ModelError("01 §6：NEXT 输入期数或列数变化")
        valid = present(batch)
        missing = ~valid[..., None].expand_as(x)
        masked = (torch.rand_like(x) < 0.15) & ~missing if mask else None
        tokens, u = self.project(x.masked_fill(missing, 0), missing, valid, chunks=self.chunks,
                                 masked=masked, supervise=supervise)
        return tokens, valid, u, masked

    def forward(self, batch):
        return self.encode(batch._replace(label=None))[0]


class NextBody(Backbone):
    def __init__(self, mixer):
        super().__init__(mixer.attention)
        self.periods, self.slots = mixer.plan.n_periods, mixer.slots

    def cost(self, batch_size):
        """03 §4.1。只计骨干前向乘加，非设备峰值。"""
        p, s = self.periods, self.slots
        length = p*s if self.attention == "joint" else s+p
        entries = p*s*length
        macs = p*s*(4*D*D + 3*D*INNER) + 2*D*entries
        return dict(tokens_per_period=s, bridge_length=length, body_macs_per_user=len(self.layers)*macs,
                    score_bytes_per_layer=batch_size*HEADS*entries*4,
                    note="每层按实际构造的分数矩阵计。乘加不含分词、查询读出、归一化和反向。")
