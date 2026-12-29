"""05 §2。NEXT 的纯张量实现。调用方提供匿名列排列、分组、物理期数及分块。"""
import numpy as np
import torch
from torch import nn

from model.errors import ModelError
from model.next_attention import Backbone, HEADS, MultiQueryReadout, QueryReadout, TaskHead, TemporalContrastReadout
from model.next_fields import D, FieldProjection, field_groups, quantile_stats, validate_stats
from model.next_history import HistoryHeads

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


class NumericMixer(FieldProjection):
    def __init__(self, group_ids, periods, order, chunks, attention, history, signature=(), *,
                 dim=D, group_size=0, event_token=False, trajectory="off", absence_state="off",
                 tokenizer="piecewise", interaction="off"):
        width = len(group_ids)
        if sorted(order) != list(range(width)) or attention not in ("joint", "factored"):
            raise ModelError("05 §2：NEXT 字段排列或注意力类型无效")
        super().__init__(field_groups(group_ids, group_size), width, 3 if event_token else 0,
                         dim=dim, trajectory=trajectory, absence_state=absence_state,
                         tokenizer=tokenizer, interaction=interaction)
        self.dim = dim
        self.mask_unit = "cell"
        ids = [0] * width
        for i, group in enumerate(self.groups):
            for j in group:
                ids[j] = i
        self.register_buffer("mask_groups", torch.tensor(ids), persistent=False)
        self.periods, self.width, self.order = periods, width, tuple(order)
        self.chunks, self.attention, self.history = chunks, attention, history
        self.mask_ratio = .15
        self.period_mask = False
        idx = None if self.order == tuple(range(width)) else torch.tensor(order, dtype=torch.long)
        self.register_buffer("numeric_order", idx, persistent=False)
        self.register_buffer("signature", torch.tensor(list(signature), dtype=torch.uint8))
        self.mask_embed.requires_grad_(history)
        self.missing_embed.requires_grad_(False)
        self.ready = False

    def numeric(self, values):
        return values if self.numeric_order is None else values.index_select(-1, self.numeric_order)

    @torch.no_grad()
    def fit(self, batches):
        if self.ready:
            raise ModelError("01 §8：NEXT 不得重拟合分位数")
        values, steps = sample_rows(batches, self.width)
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
            validate_stats(state[prefix+"edges"], state[prefix+"bin_count"], self.width)
        except (KeyError, ValueError) as exc:
            raise ModelError(f"03 §1：NEXT 统计边界核对失败，{exc}") from exc
        super()._load_from_state_dict(state, prefix, *args)
        self.ready = True

    def state_valid(self, batch):
        """04 §2。连续缺席演化开启时，覆盖窗内全部物理期状态槽保持激活；关闭时返回 None。"""
        if self.absence_state != "continuous":
            return None
        return (batch.pad_mask[:, None] > 0.5).expand_as(present(batch))

    def encode(self, batch, *, supervise=False, mask=False):
        """01 §8。遮蔽只影响历史预训练的输入；无效期、原始坐标和分位点不随掩码改变。"""
        if batch.label is not None:
            raise ModelError("01 §8：NEXT 编码器只接受无标签输入")
        if mask and (not supervise or not self.training or not self.history):
            raise ModelError("04 §2：仅 next_full 训练中的历史预训练阶段可以人工遮蔽")
        if not self.ready:
            raise ModelError("01 §8：NEXT 尚未完成训练分位数校准")
        x = self.numeric(batch.numeric)
        if x.shape[1:] != (self.periods, self.width):
            raise ModelError("01 §6：NEXT 输入期数或列数变化")
        valid = present(batch)
        coverage = (batch.pad_mask[:, None] > .5).expand_as(valid)
        missing = ~valid[..., None].expand_as(x)
        # 04 §2。整期联合遮蔽避免同一原值从滚动均值、最大值等列被直接复制。
        masked = None
        if mask:
            if self.mask_unit == "group_mask":
                draws = torch.rand_like(x[..., :len(self.groups)])
                sample = draws.index_select(-1, self.mask_groups)
            elif self.mask_unit == "block_mask":
                # 相邻两期共用一次伯努利抽样，尾部单期仍保持相同边际概率。
                sample = torch.rand_like(x[:, ::2, :1]).repeat_interleave(2, 1)[:, :self.periods]
            else:
                sample = torch.rand_like(x[..., :1] if self.period_mask else x)
            masked = (sample < self.mask_ratio) & ~missing
        events = None
        if self.event_proj is not None:
            from model.next_dynamics import transitions
            events = transitions(valid, coverage).to(x.dtype)
        tokens, u = self.project(x.masked_fill(missing, 0), missing, valid, chunks=self.chunks,
                                 masked=masked, supervise=supervise, events=events, coverage=coverage)
        return tokens, valid, u, masked

    def forward(self, batch):
        return self.encode(batch._replace(label=None))[0]


class NextBody(Backbone):
    def __init__(self, mixer, depth=6):
        super().__init__(mixer.attention, depth, mixer.dim)
        self.periods, self.slots = mixer.periods, mixer.slots

    def cost(self, batch_size):
        """03 §4.1。只计骨干前向乘加，非设备峰值。"""
        p, s = self.periods, self.slots
        length = p*s if self.attention == "joint" else s+p
        entries = p*s*length
        dim = self.norm.scale.numel()
        macs = p*s*(4*dim*dim + 3*dim*self.layers[0].down.in_features) + 2*dim*entries
        return dict(tokens_per_period=s, bridge_length=length, body_macs_per_user=len(self.layers)*macs,
                    score_bytes_per_layer=batch_size*HEADS*entries*4,
                    note="每层按实际构造的分数矩阵计。乘加不含分词、查询读出、归一化和反向。")

class NextCore(nn.Module):
    """共享部分先初始化。历史头追加在最后，保证与随机对照的读出逐元素一致。"""

    def __init__(self, mixer, depth=6, *, readout="default"):
        super().__init__()
        if readout not in ("default", "contrast", "pma4"):
            raise ModelError(f"04 §2：未登记的 NEXT 读出结构 {readout!r}")
        self.mix = mixer
        self.body = NextBody(mixer, depth)
        if readout == "contrast":
            self.readout = TemporalContrastReadout(1, mixer.dim)
        elif readout == "pma4":
            self.readout = MultiQueryReadout(1, mixer.dim)
        else:
            self.readout = QueryReadout(1, mixer.dim)
        self.head = TaskHead(mixer.dim)
        if mixer.history:
            self.pretext = HistoryHeads(mixer.groups, mixer.dim)

    def input_stage(self, batch):
        return self.mix(batch)

    def representation(self, batch):
        valid = present(batch)
        sv = self.mix.state_valid(batch)
        return self.readout(self.body(self.input_stage(batch), valid, state_valid=sv), valid, state_valid=sv)[:, 0]

    def forward(self, batch):
        return self.head(self.representation(batch)).squeeze(-1) + torch.zeros_like(batch.pad_mask)
