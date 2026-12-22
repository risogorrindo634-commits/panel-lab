"""04 §2、03 §1。next_full 的独立合成实验接口，不连接面板、训练服务或评测器。

X、E、mask 的轴为 [用户,物理期,字段]、[用户,物理期,事件]、[用户,物理期]。
Y 只出现在 sft_loss 的监督路径。统计量、输入投影、损失与验证均按 fp32 执行。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from experiments.pwm.next_attention import Backbone, QueryReadout, TaskHead, last_valid
from experiments.pwm.next_config import Options, Panel, check
from experiments.pwm.next_losses import Loss, MaskedCellHead, ValueHead, auxiliary, supervision
from experiments.pwm.next_tokens import D, FieldTokenizer


@dataclass
class Encoded:
    hidden: torch.Tensor   # [B,T,S,D]，STATE 始终在最后一个槽
    valid: torch.Tensor    # [B,T]
    missing: torch.Tensor  # [B,T,F]
    masked: torch.Tensor   # [B,T,F]
    u: torch.Tensor        # [B,T,F]

    @property
    def states(self):
        return self.hidden[:, :, -1, :]


class Core(nn.Module):
    """只在已知的历史上校准与预训练。数值头共享两个视野，省略未启用的 JEPA。"""

    def __init__(self, panel: Panel, options: Options = Options()):
        super().__init__()
        self.panel, self.options = panel, options
        self.tokenizer = FieldTokenizer(panel, options)
        self.backbone = Backbone(options.attention)
        self.value_head = ValueHead(len(panel.columns))
        self.cell_head = MaskedCellHead(self.tokenizer.groups)
        self.event_head = nn.Linear(D, len(panel.events)) if panel.events else None

    def fit_stats(self, X, mask):
        self.tokenizer.fit_stats(X, mask)

    def encode(self, X, E, mask, *, pretraining=False, masked=None):
        t = self.tokenizer.tokenize(X, E, mask, pretraining=pretraining, masked=masked)
        hidden = self.backbone(t.tokens, t.valid)
        return Encoded(hidden, t.valid, t.missing, t.masked, t.u)

    def pretrain_loss(self, X, E, mask, *, masked=None):
        result = self.encode(X, E, mask, pretraining=True, masked=masked)
        return auxiliary(self, result, E, mcm=self.training)


class StateReadout(nn.Module):
    """读出消融。每个任务使用同一用户状态，分类头仍各自独立。"""

    def __init__(self, tasks, mode):
        super().__init__()
        self.tasks, self.mode = tasks, mode

    def forward(self, hidden, valid):
        states = hidden[:, :, -1, :]
        if self.mode == "last_state":
            rep = last_valid(states, valid)
        else:
            check(self.mode == "mean_state", "未支持的状态读出")
            rep = states.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        return rep[:, None, :].expand(-1, self.tasks, -1)


class NextFull(nn.Module):
    """从已校准的核心建立微调模型，读出层和任务头在这一步才构造。"""

    def __init__(self, core: Core):
        super().__init__()
        check(core.tokenizer.calibrated.item(), "微调前须载入训练统计量")
        self.core = core
        self.panel, self.options = core.panel, core.options
        tasks = len(self.panel.tasks)
        self.readout = (QueryReadout(tasks) if self.options.readout == "query"
                        else StateReadout(tasks, self.options.readout))
        self.heads = nn.ModuleList(TaskHead() for _ in self.panel.tasks)
        self.to(core.tokenizer.edges.device)
        self.train()

    @classmethod
    def initialize(cls, trained: Core, options: Options):
        """训练后切换消融只允许修改读出、初始化和辅助权重。复用边界，绝不重拟合。"""
        check(trained.tokenizer.calibrated.item(), "需要已校准的核心")
        old, new = trained.options.document(), options.document()
        check(all(old[k] == new[k] for k in ("arch", "pretrain", "train")), "初始化与预训练核心定义不一致")
        core = Core(trained.panel, options).to(trained.tokenizer.edges.device)
        if options.init == "pretrained":
            core.load_state_dict(trained.state_dict(), strict=True)
        else:
            core.tokenizer.set_stats(trained.tokenizer.edges, trained.tokenizer.bin_count)
        return cls(core)

    @property
    def core_trainable(self):
        return any(p.requires_grad for p in self.core.parameters())

    def freeze_core(self, frozen=True):
        self.core.requires_grad_(not frozen)
        for p in self.core.parameters():
            p.grad = None
        self.core.train(self.training and not frozen)

    def train(self, mode=True):
        super().train(mode)
        if not self.core_trainable:
            self.core.eval()
        return self

    def _shared(self, X, E, mask):
        encoded = self.core.encode(X, E, mask)
        rep = self.readout(encoded.hidden, encoded.valid)
        logits = torch.cat([head(rep[:, j]) for j, head in enumerate(self.heads)], dim=1)
        return encoded, rep, logits

    def forward(self, X, E, mask):
        return self._shared(X, E, mask)[2]

    def sft_loss(self, X, E, mask, Y):
        encoded, _, logits = self._shared(X, E, mask)
        task = supervision(logits, Y, self.panel.tasks, X.shape[1])
        terms = dict(task.terms, L_task=task.loss)
        counts = dict(task.counts)
        loss = task.loss
        if self.training and self.options.auxiliary and self.core_trainable:
            # 与任务头共享同一次未遮蔽的编码。验证和冻结阶段都不计算辅助目标。
            aux = auxiliary(self.core, encoded, E, mcm=False)
            terms.update(aux.terms, L_pre=aux.loss)
            counts.update(aux.counts)
            loss = loss + self.options.auxiliary * aux.loss
        return Loss(loss, terms, counts)

    @torch.inference_mode()
    def predict(self, X, E, mask, *, representations="none"):
        """默认返回 [B,M] 独立概率。按需同时返回全部任务或第一个任务的表征。"""
        check(representations in ("none", "all", "first"), "未知的表征导出模式")
        was_training = self.training
        try:
            self.eval()
            _, rep, logits = self._shared(X, E, mask)
            probability = torch.sigmoid(logits)
            if representations == "none":
                return probability
            return probability, rep if representations == "all" else rep[:, 0, :]
        finally:
            self.train(was_training)
