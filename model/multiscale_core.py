"""05 §2。纯张量多尺度状态目标，时间不压缩，外部运行无需模型注册表。"""


def future(u, valid, horizon):
    """坐标是各列分位箱秩。缺席不能补零或跳期，完整连续窗才有平均状态目标。"""
    if not 1 <= horizon < u.shape[1]:
        raise ValueError("01 §9：历史长度不足")
    values = u.detach()[:, 1:].unfold(1, horizon, 1).mean(-1)
    eligible = valid.unfold(1, horizon + 1, 1).all(-1)
    return values, eligible[..., None]


def objective(model, batch, horizon, loss_type):
    from model.next_history import _term
    tokens, valid, u, masked = model.mix.encode(batch, supervise=True, mask=True)
    hidden = model.body(tokens, valid)
    states = hidden[:, :, -1]
    heads, bins = model.pretext, model.mix.bin_count
    terms = {"C": _term(heads.cell(hidden), u, masked, bins, loss_type)}
    for name, h, slot in (("V1", 1, 1), ("mean", horizon, 2)):
        if name == "mean" and h == 1:
            terms[name] = (states.sum()*0, valid.new_zeros((), dtype=terms["C"][1].dtype))
            continue
        target, use = future(u, valid, h)
        # 第二个视野只借用原有查询参数，输出截到最后一个完整窗口的起点。
        logits = heads.value(states[:, :states.size(1)-h+slot], slot)
        terms[name] = _term(logits, target, use, bins, loss_type)
    loss = terms["V1"][0] + .5*terms["mean"][0] + .5*terms["C"][0]
    return loss, terms
