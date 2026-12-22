"""01 §8–10。独立张量原型的哨兵、事件定义与遮蔽。投影与正式面板共用实现。"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from experiments.pwm.next_config import Options, Panel, check, groups_for
from model.next_fields import (
    D, K, FIELD, PERIODS, FieldProjection, embedding, quantile_stats, ramps, validate_stats,
)


@dataclass
class Tokens:
    tokens: torch.Tensor   # [B,T,S,256]
    valid: torch.Tensor    # [B,T] 布尔
    missing: torch.Tensor  # [B,T,F] 布尔
    masked: torch.Tensor   # [B,T,F] 布尔
    u: torch.Tensor        # [B,T,F] float32，未遮蔽的分箱坐标


class FieldTokenizer(FieldProjection):
    def __init__(self, panel: Panel, options: Options = Options()):
        check(set(options.drop_columns) <= set(panel.columns), "剔除列不在列定义中")
        groups = groups_for(panel.columns, single=options.grouping == "single")
        super().__init__(groups, len(panel.columns), len(panel.events),
                         dropped=[name in options.drop_columns for name in panel.columns])
        self.panel, self.options = panel, options

    def _features(self, X, mask):
        check(X.ndim == 3 and X.shape[-1] == len(self.panel.columns) and X.is_floating_point(),
              "数值张量须为 [B,T,F] 浮点数，列数与配置一致")
        B, T, _ = X.shape
        check(B > 0 and 1 <= T <= PERIODS, "需 B > 0 且 1 ≤ T ≤ 64")
        check(mask.shape == (B, T) and mask.device == X.device == self.edges.device
              and not mask.is_complex() and torch.isfinite(mask).all(), "有效标志形状、设备或数值错误")
        # 在原精度识别哨兵，防止邻近的合法数四舍五入成 -101。
        missing = (X == -101) | ~torch.isfinite(X) | self.dropped
        x = X.float()
        check((torch.isfinite(x) | missing).all(), "观测值超出 fp32 表示范围")
        valid = (mask > 0.5) & (~missing).any(-1)
        return x.masked_fill(missing, 0), missing, valid

    @torch.no_grad()
    def fit_stats(self, X, mask):
        """仅为调用者已划分的训练用户做全量统计。不给接口传入标签或验证用户。"""
        check(not self.calibrated.item(), "已有统计量，禁止重拟合")
        x, missing, valid = self._features(X, mask)
        self.set_stats(*quantile_stats(x, valid[..., None] & ~missing))

    def _events(self, E, shape):
        L = len(self.panel.events)
        if E is None:
            check(L == 0, "缺少声明的历史事件")
            return None
        check(E.shape == (*shape, L) and E.device == self.edges.device and not E.is_complex()
              and torch.isfinite(E.float()).all(), "历史事件形状或设备不符，或含非有限值")
        for col, event in enumerate(self.panel.events):
            if event.binary:
                check(((E[..., col] == 0) | (E[..., col] == 1)).all(),
                      f"二值事件 {event.name} 出现非法取值")
        return E.float()

    def tokenize(self, X, E, mask, *, pretraining=False, masked=None):
        check(self.calibrated.item(), "未校准分位数边界")
        x, missing, valid = self._features(X, mask)
        B, T, F = x.shape
        events = self._events(E, (B, T))
        observed = valid[..., None] & ~missing
        if masked is not None:
            check(self.training and pretraining and masked.shape == X.shape and masked.device == x.device
                  and masked.dtype == torch.bool and not (masked & ~observed).any(), "固定遮蔽超出合法训练单元")
        elif self.training and pretraining and self.options.mask_prob:
            masked = (torch.rand(x.shape, device=x.device) < self.options.mask_prob) & observed
        else:
            masked = torch.zeros_like(missing)

        tokens, u = self.project(x, missing, valid, self.options.chunk_size,
                                 events=events, masked=masked, supervise=True)
        return Tokens(tokens, valid, missing, masked, u)

    def forward(self, X, E, mask):
        return self.tokenize(X, E, mask).tokens
