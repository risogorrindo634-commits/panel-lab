"""01 §3、§6、03 §3。面板网络的可替换部件与历史配方适配。

分支在创建参数时按登记顺序绑定。执行顺序与创建顺序分开，保持原有 RNG 消耗、
权重键、加法顺序以及各分支能看见的列范围。模块直接挂到模型，路由只存名称和函数。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import torch
from torch import nn

from model.batch import masked_mean
from model.config import ModelConfig
from model.activity import Activity, WindowEncoder
from model.return_days import ReturnDays
from model.weekalign import WeekAlign
from model.analog import AnalogReadout
from model.group_query import GroupQuery
from model.columns import ColumnPlan
from model.encoder import ColumnTokenEncoder
from model.errors import ModelError
from model.hierarchy import WeeklyHierarchy
from model.intraweek import DailyEncoder
from model.joint import SegmentExperts
from model.listens import ListenEncoder
from model.mixer import ColumnMixer, SingleProjection
from model.pwm import PwmBody
from model.ordinal import ordered
from model.first_week import FirstWeek, threshold_logits
from model.repertoire import Repertoire
from model.direct import Direct
from model.taste import Taste
from panel_io import taste
from panel_io.repertoire import INTERVAL_WIDTH
from model.residual import HingeProjection, ResidualBlock
from model.session import BehaviorEncoder
from panel_io.item_context import BASE, WIDTH
from panel_io.listens import CARDINALITIES, NUMERIC
from panel_io.repertoire import EXTRA
from panel_io.repertoire import WIDTH as REPERTOIRE_WIDTH
from panel_io.session import WIDTH as SESSION_WIDTH



def shared_columns(cfg: ModelConfig, plan: ColumnPlan) -> ColumnPlan:
    """01 §3、§6：先校验完整布局，再为通用输入层摘取列，事件路径单独接入。

    共享层不能给消融组开旁路。保留完整列清单供归一化、布局校验和权重重载使用。
    """
    if cfg.taste != "off" and (cfg.direct != "fine" or cfg.taste not in taste.MODES
                               or cfg.input_layer != "projection"):
        raise ModelError("01 §3：早期曲目只适用于带完整时距的投影网络")
    if cfg.direct != "off" and cfg.repertoire != "observed":
        raise ModelError("01 §3：时距模式必须和复听历史同时启用")
    modes = (cfg.repertoire, cfg.behavior, cfg.hierarchy, cfg.listen_mode)
    count = sum(mode != "off" for mode in modes)
    if not count:
        return plan
    if count != 1:
        raise ModelError("01 §3：不同事件分支的完整面板布局不能混用")
    if cfg.listen_mode != "off":
        if plan.n_periods != 12 or plan.n_numeric != NUMERIC or plan.enum_n_values != CARDINALITIES:
            raise ModelError("01 §6：收听模式需要完整的十二周事件与曲目列")
        if cfg.input_layer == "projection":
            # 旧投影的平铺数值含事件列。保持既有输入和参数形状。
            return replace(plan, enum=(), enum_n_values=(), enum_group_ids=())
        if plan.enum != tuple(f"c_{i:03}" for i in range(NUMERIC, NUMERIC + len(CARDINALITIES))):
            raise ModelError("01 §6：列轴要求曲目枚举列按槽位排列")
        width = NUMERIC
    else:
        if plan.n_enum or (cfg.input_layer == "projection" and cfg.use_shortcut):
            raise ModelError("01 §3：会话模式、曲库和分层布局不接受枚举列或投影捷径")
        if cfg.repertoire != "off":
            width = REPERTOIRE_WIDTH if cfg.direct == "off" else INTERVAL_WIDTH
            if cfg.taste != "off":
                width = taste.WIDTH
        elif cfg.behavior != "off":
            width = SESSION_WIDTH
        else:
            width = WIDTH if cfg.hierarchy == "context" else BASE
    if (plan.n_periods != 12 or plan.n_hist
            or plan.numeric != tuple(f"c_{i:03}" for i in range(width))):
        raise ModelError("01 §3：会话模式、曲库或分层编码器要求对应的十二周完整事件布局")
    return replace(
        plan, numeric=plan.numeric[:BASE], numeric_group_ids=plan.numeric_group_ids[:BASE],
        enum=(), enum_n_values=(), enum_group_ids=(),
    )


def listen_projection(cfg):
    return nn.Linear(NUMERIC - BASE, cfg.d_model, bias=False)


def add_listens(layer, normalized):
    return layer(normalized[:, :, BASE:NUMERIC])


def standard_body(cfg, plan, mixer):
    if cfg.pwm != "off":
        return PwmBody(cfg, plan.n_periods, mixer.groups)
    from model.net import PanelBody
    return PanelBody(cfg.d_model, plan.n_periods, n_layers=cfg.n_layers,
                     n_heads=cfg.n_heads, dropout=cfg.dropout)


def _numeric(layer, batch, tokens):
    return layer(batch.numeric, batch.present)


def _groups(layer, batch, tokens):
    return layer(tokens, batch.present)


def _repertoire(layer, batch, tokens):
    return layer(batch.numeric[:, :, :REPERTOIRE_WIDTH], batch.present)


def _intervals(layer, batch, tokens):
    return layer(batch.numeric[:, :, :INTERVAL_WIDTH], batch.present)


@dataclass(frozen=True)
class Routes:
    events: tuple
    signals: tuple


# 仅按原配方的字段语义组合，不从配置字符串导入类。
EVENTS = ("listens", "hierarchy", "behavior")
SIGNALS = (("activity", _numeric), ("returns", _numeric), ("weekalign", _numeric), ("analog", _numeric),
           ("group_query", _groups), ("daily", _numeric), ("window", _numeric),
           ("repertoire", _repertoire), ("direct", _intervals), ("taste", _numeric))


def _isolated(enabled, factory, *args):
    if enabled:
        # 新增通路不影响其他参数初值与后续训练随机序列。
        with torch.random.fork_rng(devices=[]):
            return factory(*args)
    return None


def branches(net, cfg, plan):
    d, drop = cfg.d_model, cfg.dropout
    if cfg.activity != "off" and (plan.n_periods != 12 or plan.numeric[:3] != ("c_000", "c_001", "c_002")):
        raise ModelError("01 §3：活动分支要求十二周和三列计数")
    if cfg.window_encoder and cfg.activity != "qualified":
        raise ModelError("01 §3：四周编码器要求有效观看历史分支")
    if cfg.daily_encoder and (cfg.activity != "qualified" or plan.n_periods != 12
                              or plan.numeric != tuple(f"c_{i:03}" for i in range(85))):
        raise ModelError("01 §3：日序列编码器需要十二周完整会话面板")
    if cfg.residual not in ("off", "plain", "gated"):
        raise ModelError("03 §1：残差层类型未知")
    if cfg.hinge and cfg.input_layer != "projection":
        raise ModelError("03 §1：折线特征只能配合投影输入层")
    if cfg.moe and cfg.activity != "qualified":
        raise ModelError("01 §3：分群专家需要十二周有效收听计数")
    net.activity = Activity(cfg.activity, d, drop, view=cfg.pwm_volume, plan=plan) if cfg.activity != "off" else None
    net.daily = DailyEncoder(d, drop) if cfg.daily_encoder else None
    net.window = WindowEncoder(d) if cfg.window_encoder else None
    net.residual = nn.Sequential(*(ResidualBlock(d, drop, cfg.residual == "gated")
                                   for _ in range(2 if cfg.residual != "off" else 0)))
    net.hinge = HingeProjection(net.base_width, d) if cfg.hinge else None
    net.behavior = BehaviorEncoder(d, drop, cfg.behavior) if cfg.behavior != "off" else None
    net.hierarchy = WeeklyHierarchy(d, drop, cfg.hierarchy == "context") if cfg.hierarchy != "off" else None
    net.listens = ListenEncoder(d, drop, cfg.listen_mode) if cfg.listen_mode in ("sequence", "item", "compact") else None
    net.moe = SegmentExperts(d, drop) if cfg.moe else None
    n_aux = 3 if cfg.ordinal != "off" else len(cfg.tasks) - 1
    net.aux_head = nn.Linear(d, n_aux) if n_aux > 0 else None
    net.cuts = _isolated(cfg.ordinal != "off", nn.Linear, d, len(EXTRA))
    net.repertoire = _isolated(cfg.repertoire == "observed", Repertoire, d, drop)
    net.direct = _isolated(cfg.direct not in ("off", "masked"), Direct, d, cfg.direct)
    net.taste = _isolated(cfg.taste not in ("off", "masked"), Taste, d, cfg.taste)
    net.first_week = _isolated(cfg.first_week != "off", FirstWeek, d, cfg.first_week)
    net.returns = _isolated(cfg.pwm_return != "off", ReturnDays, plan, d, cfg.pwm_return)
    net.weekalign = _isolated(cfg.pwm_align != "off", WeekAlign, plan, d, cfg.pwm_align)
    net.analog = _isolated(cfg.pwm_analog != "off", AnalogReadout, plan, d, cfg.pwm_analog)
    net.group_query = _isolated(cfg.pwm_query != "off", GroupQuery, d, cfg.n_heads, cfg.pwm_query)
    return Routes(tuple(k for k in EVENTS if getattr(net, k) is not None),
                  tuple((k, fn) for k, fn in SIGNALS if getattr(net, k) is not None))


def outputs(net, batch, *, all_tasks, week_terms):
    if week_terms and (not all_tasks or net.first_week is None):
        raise ModelError("03 §1：只有启用首周分支的联合训练可取档位参数")
    state = net.representation(batch)
    logit = net.head(state).squeeze(-1) + net.shortcut(batch)
    if net.first_week is not None:
        logit, terms = net.first_week(state, logit)
    if all_tasks:
        if net.aux_head is None:
            raise ModelError("03 §1：未配置辅助任务头")
        scores = torch.cat((logit[:, None], net.aux_head(state)), 1)
        if net.cuts is not None:
            scores = torch.cat((scores, net.cuts(state)), 1)
            if net.cfg.ordinal == "mass":
                scores = ordered(scores)
        if net.first_week is not None:
            if week_terms:
                return scores, terms
            return torch.cat((scores, threshold_logits(terms[0])), dim=1)
        return scores
    return logit


@dataclass(frozen=True)
class PanelParts:
    """可单独注入的基线构造器。用 replace 在当前实例上选择，不改模块符号。"""
    columns: Callable = shared_columns
    encoder: Callable = ColumnTokenEncoder
    mixer: Callable = ColumnMixer
    projection: Callable = SingleProjection
    backbone: Callable = standard_body
    pool: Callable = masked_mean
    readout: Callable = nn.Linear
    head: Callable = nn.Linear
    branches: Callable = branches
    outputs: Callable = outputs

    def __post_init__(self):
        for name, value in vars(self).items():
            if not callable(value):
                raise ModelError(f"03 §5：面板部件 {name} 缺少构造器或计算函数")
