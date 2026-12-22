"""03 §3、§4.1：用户状态演化的单卡算子反例。仅使用人工张量，不训练或访问数据。"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch

from experiments.pwm.pilot import _geometry
from model.batch import TensorBatch
from model.columns import return_indices
from model.config import BOUNDARY_VIEWS, parse_recipe
from model.loop import peak_memory, resolve_device
from model.net import PanelNet
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot
from rsi.schema import canonical, digest, require


def _batch(n, plan):
    """全缺席、隔期缺席和真实零值都放入人工样本，不填任何标签。"""
    p = plan.n_periods
    empty = torch.empty(n, p, 0)
    static = torch.empty(n, 0)
    x = torch.rand(n, p, plan.n_numeric)
    seen = torch.ones(n, p, 1)
    seen[0] = 0
    seen[1:4, ::2] = 0
    x[2, :, 0] = 0
    return TensorBatch(np.arange(n).astype(str), x * seen, empty.long(), empty, empty, seen,
                       static, static.long(), None, torch.ones(n))


def _cadence_batch(n, plan):
    """04 §4。连续随机数会让每天都有回访。另放进恰好等于、超过和短于已等待天数的间隔。"""
    batch = _batch(n, plan)
    values = batch.numeric
    ids = list(return_indices(plan))
    logs = values[:, :, ids].reshape(n, 84)
    logs[logs < .6] = 0
    logs[4] = 0
    logs[4, [72, 75, 79, 81]] = 1
    logs[5] = 0
    values[:, :, ids] = logs.view(n, 12, 7)
    return batch


def _boundary_batch(n, plan):
    """04 §4。人工例只改变前八周四周段内顺序，AV 分支原有的六个量相同。"""
    batch = _batch(n, plan)
    values = torch.randint(0, 21, (n, 12)).float()
    values[4:6] = torch.tensor([
        [1, 1, 1, 17, 17, 1, 1, 1, 10, 10, 10, 10],
        [17, 1, 1, 1, 1, 1, 1, 17, 10, 10, 10, 10]])
    batch.numeric[:, :, 2] = torch.log1p(values) * batch.present[:, :, 0]
    return batch


def _gradients(net, batch):
    net.zero_grad(set_to_none=True)
    scores = net(batch)
    scores.mean().backward()
    grads = {k: v.grad.detach().cpu() for k, v in net.named_parameters() if v.grad is not None}
    require(scores.shape == (len(batch.user_id),) and torch.isfinite(scores).all().item()
            and grads and all(torch.isfinite(t).all().item() for t in grads.values()),
            "03 §3：人工样本的输出或梯度无效")
    return scores.detach().cpu(), grads


def _check(net, other, batch):
    """比较分块和非分块路径。用中间隐状态检查因果性，末端业务读出可读取全部历史。"""
    net.eval()
    other.eval()
    ref, grads = _gradients(net, batch)
    actual, changed = _gradients(other, batch)
    require(grads.keys() == changed.keys(), "03 §3：反向路径遗漏参数")
    dy = (ref - actual).abs().max().item()
    dg = max((g - changed[k]).abs().max().item() for k, g in grads.items() if g.numel())
    require(max(dy, dg) <= 1e-4, "03 §3：分块改变结果或梯度")
    split = batch.numeric.shape[1] // 2
    x = batch.numeric.detach().requires_grad_()
    def body(tokens):
        if net.cfg.pwm_backbone == "next_supervised":
            from model.next_supervised import present
            return net.body(tokens, present(batch))
        return net.body(tokens)

    states = body(net.input_stage(batch._replace(numeric=x)))
    future = x.detach().clone()
    future[:, split:] = 1 - future[:, split:]
    with torch.no_grad():
        altered = body(net.input_stage(batch._replace(numeric=future)))
    require(torch.equal(states[:, :split], altered[:, :split])
            and not torch.equal(states[:, split:], altered[:, split:]),
            "01 §9：未来值影响了前缀，或反例未扰动后缀")
    sequence = states[:, :, -1] if states.ndim == 4 else states
    grad, = torch.autograd.grad(sequence[:, split - 1, 0].sum(), x)
    require(torch.isfinite(grad).all().item() and grad[:, split:].abs().max().item() == 0
            and grad[:, split - 1].abs().sum().item() > 0, "01 §9：未来梯度泄漏或当期无响应")
    # 单独看状态主体。真实配方的逐列卷积也能读取过去，不能对原始输入要求同期臂没有历史梯度。
    groups = net.input_stage(batch).detach().requires_grad_()
    last = body(groups)
    final = last[:, -1, -1, 0] if last.ndim == 4 else last[:, -1, 0]
    gradient, = torch.autograd.grad(final.sum(), groups)
    history = gradient[:, :-1].abs().max().item()
    scope = net.cfg.pwm_paths
    local = net.cfg.pwm == "local" or scope in ("self", "self_point")
    require(torch.isfinite(gradient).all().item() and (history == 0) == local
            and gradient[:, -1].abs().max().item() > 0, "04 §2：状态主体的历史通路与配方不符")
    if net.cfg.pwm_backbone == "next_supervised":
        require(not states[0].any().item(), "01 §6：全缺席用户的逐期表示不为零")
        return dict(output_error=dy, gradient_error=dg, active_gradients=len(grads),
                    future_gradient=0, prefix_unchanged=True, body_history_visible=history > 0,
                    slots=net.mix.slots)
    checks = {}
    if net.cfg.pwm_volume in BOUNDARY_VIEWS:
        # 用整数构造的独立参照同时核对严格等号和两个相对位置。
        view = net.cfg.pwm_volume
        with torch.no_grad():
            features = net.activity.features(batch.numeric, batch.present).cpu()
        counts = torch.tensor([[20, 36, 36, 36, 20], [20, 4, 4, 4, 20]]).float()
        ref = counts * (2 if view.startswith("boundary_half") else 1)
        gap = (40 - ref) / (41 + ref) if view != "boundary_windows" else torch.zeros_like(ref)
        step = (40 > ref).float() if view.endswith("_step") else torch.zeros_like(ref)
        expected = torch.cat((torch.ones_like(ref), counts.log1p(), gap, step, torch.zeros(2, 10)), dim=1)
        error = (features[4:6, 6:] - expected).abs().max().item()
        require(error <= 1e-5 and not features[:4, 6:].any().item()
                and grads["activity.project.0.weight"][:, 6:16].abs().sum().item() > 0,
                "04 §4：历史参照、减半边界、缺席遮罩或读出梯度不符")
        checks["boundary_error"] = error
    if net.activity is not None and net.activity.wait is not None:
        # 人工样本 4 中三个间隔为 3、4、2 天，等待 2 天。相等的一项已经结束。
        with torch.no_grad():
            f = net.activity.features(batch.numeric, batch.present)
            target = 2/3 if net.activity.wait.empirical else 4/9
            error = (f[4, 9] - target).abs().item()
        require(error <= 1e-6 and not f[[0, 5], 6:].any().item() and not f[:, 10:].any().item()
                and grads["activity.project.0.weight"][:, 9].abs().sum().item() > 0,
                "04 §4：回访间隔的严格界线、不可估计情况或任务梯度不符")
        checks["survival_error"] = error
    if net.group_query is not None:
        layer = net.group_query
        with torch.no_grad():
            _, tokens = net.body(net.input_stage(batch), with_tokens=True)
            weights, _ = layer.attention(tokens, batch.present)
            spread = (weights - weights.mean(2, keepdim=True)).abs().max().item()
            signal = layer(tokens, batch.present)
        require(not weights[0].any().item() and not signal[0].any().item()
                and (weights[5].sum((0, 1)) - 1).abs().max().item() <= 1e-5
                and (spread <= 1e-6 if layer.mode == "mean" else spread > 1e-6)
                and grads["group_query.query"].abs().sum().item() > 0,
                "04 §4：组查询的出席掩码、组内权重或主任务梯度异常")
        checks["query_groups"] = weights.shape[2]
    if net.analog is not None:
        layer = net.analog
        with torch.no_grad():
            q, keys, values, valid = layer.features(batch.numeric, batch.present)
            _, _, weights = layer.attend(q, keys, values, valid)
            signal = layer(batch.numeric, batch.present)
        # 第一行缺席，第六行全零但有效，后者十五个键距离一样。逐头检查屏蔽行。
        require(not valid[0].any().item() and not weights[0].any().item() and not signal[0].any().item()
                and valid[5].all().item() and (weights[5] - 1/15).abs().max().item() <= 1e-5
                and signal[5].abs().sum().item() > 0 and grads["analog.metric.weight"].abs().sum().item() > 0,
                "04 §4：片段缺席、全零或后续检索梯度异常")
        checks["analog_spans"] = int(valid[5].sum().item())
    if net.weekalign is not None:
        layer = net.weekalign
        with torch.no_grad():
            _, valid = layer.features(batch.numeric, batch.present)
            signal = layer(batch.numeric, batch.present)
        # 04 §4。第零行全部缺席。第 5 行是出席但全零，不能把这一行也屏蔽。
        mode = layer.mode
        first = [w * 7 + (-(1 + w % 6) % 7 if mode in ("shift", "binary_shift") else 0)
                 for w in range(8)]
        expected = list(range(56)) if mode == "all" else first
        require(not valid[0].any().item() and not signal[0].any().item()
                and valid[5, 0].cpu().nonzero().flatten().tolist() == expected
                and signal[5].abs().sum().item() > 0 and grads["weekalign.query.weight"].abs().sum().item() > 0,
                "04 §4：周内对齐、出席掩码或查询梯度不符")
        checks["aligned_keys"] = len(expected)
    if net.mix.field_projection is not None:
        # 04 §4：用相同输入与权重复算分组值，检验原组、均值和错位的分派。
        with torch.no_grad():
            proj = net.mix.field_projection
            mode = proj.mode
            z = torch.where(batch.present > 0, net.normalized(batch).clamp(-8, 8), 0.)
            if mode in ("magnitude", "magnitude_shared"):
                z = z.abs()
            parts = []
            for group in range(net.mix.groups):
                coefficients = proj.routing[:, group]
                parts.append((z * coefficients) @ proj.weight)
            expected = torch.stack(parts, dim=2)
            if mode in ("shared", "magnitude_shared"):
                expected = expected.mean(2, keepdim=True).expand_as(expected)
            elif mode == "rotated":
                expected = torch.roll(expected, shifts=1, dims=2)
            actual_map = proj(net.normalized(batch), batch.present)
            error = (actual_map - expected).abs().max().item()
            require(error <= 1e-4 and actual_map.abs().max().item() > 0
                    and grads["mix.field_projection.weight"].abs().max().item() > 0,
                    "04 §4：逐列投影偏离原分派或未实际训练")
            checks["field_error"] = error
    if net.cfg.pwm_refine != "off":
        # 04 §4：从第二次同期注意力的两组输入直接复算。逐一排除只改配方名或仍执行一次。
        with torch.no_grad():
            mode = net.cfg.pwm_refine
            layer = net.body.blocks[0]
            before = groups.detach() + net.body.position[None, :, None, :]
            after = layer(before, net.body.blocked)
            shared = before + (after - before).mean(dim=2, keepdim=True)
            key = shared if mode == "global" else before if mode in ("values", "neither") else after
            value = shared if mode == "global" else before if mode in ("keys", "neither") else after
            expected = layer.field(key.flatten(0, 1), values=value.flatten(0, 1)).reshape_as(after)
            delta = (expected - layer._second_field(after, before)).abs().max().item()
            single = net.body.final(after.mean(dim=2))
            require(delta <= 1e-5 and not torch.equal(single, net.body(groups.detach())),
                    "04 §4：二次交互的输入有误或重复计算没有生效")
            checks["refine_error"] = delta
    if net.cfg.pwm_contrast != "off":
        # 04 §4：用全零打分核对本轮的符号、支持位置与前四周回退。先构造独立的解析参照。
        mode = net.cfg.pwm_contrast
        size = groups.size(1)
        side = net.cfg.n_heads // 2
        zero = groups.new_zeros((1, 2 * side, size, size))
        baseline = torch.softmax(zero.masked_fill(net.body.blocked, float("-inf")), dim=-1)
        ref_weights = baseline.cpu().clone()
        for end in range(4, size):
            near = {i * end // 3 for i in range(4)} if mode == "spaced" else set(range(end - 3, end + 1))
            for i in range(end + 1):
                weight = 1 / 8 if i in near else (1 if mode.endswith("_mean") else -1) / (2 * (end - 3))
                ref_weights[:, side:, end, i] = weight
        measured = net.body.blocks[0].bridge.contrast(zero, baseline)
        error = (measured.cpu() - ref_weights).abs().max().item()
        require(error <= 1e-5, "04 §4：跨周差分的系数与预登记位置或符号不同")
        checks["contrast_error"] = error
    if scope != "off":
        # 04 §4：抽出第一条路径，单独查前一期是否还能改变当期组。整网末端仍会汇总所有周。
        column = net.input_stage(batch._replace(numeric=x))
        g, = torch.autograd.grad(column[:, split - 1, :, 0].sum(), x)
        visible = g[:, :split - 1].abs().max().item() > 0
        require(torch.isfinite(g).all().item() and g[:, split:].abs().max().item() == 0
                and g[:, split - 1].abs().max().item() > 0 and visible != scope.endswith("_point"),
                "04 §4：列卷积中可见的历史与配方不符")
        checks["column_history_visible"] = visible
    return dict(output_error=dy, gradient_error=dg, active_gradients=len(grads), **checks,
                future_gradient=0, prefix_unchanged=True, body_history_visible=history > 0)


def _reference_inputs(net, plan, sample):
    """仅在合成设备反例中激活零起步层。NEXT 没有这些附加层或旧式归一化。"""
    if net.cfg.pwm_backbone == "next_supervised":
        net.mix.fit([sample(72, plan)])
        return
    # 01 §9：新增投影按零初始化。合成反例单独激活它，否则未来泄漏的路径可能被零权重遮住。
    # 不保存人工权重，不进入真实训练、推理或登记。
    if net.mix.field_projection is not None:
        # 参数以零初始化。人工输入检查须先扰动，否则可能遗漏发生在新增路径的错误。
        with torch.no_grad():
            net.mix.field_projection.weight.normal_(std=.025)
    if net.mix.window is not None:
        with torch.no_grad():
            net.mix.window.weight.normal_(std=.12)
    if net.mix.change is not None:
        with torch.no_grad():
            net.mix.change.weight.normal_(std=.12)
    if net.mix.memory is not None:
        with torch.no_grad():
            net.mix.memory.out.normal_(std=.12)
    if net.mix.match is not None:
        with torch.no_grad():
            net.mix.match.projection.normal_(std=.12)
    if net.mix.pool is not None:
        with torch.no_grad():
            net.mix.pool.slope.normal_(std=.3)
    if net.returns is not None:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            net.returns.readout[-1].weight.normal_(std=.02)
    if net.weekalign is not None:
        # 新增层初始为零。主动激活后再检验分块和梯度，避免把恒零误判为一致。
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            net.weekalign.output.weight.normal_(std=.02)
    if net.analog is not None:
        # 只在合成探针中将零起步残差激活，避免未训练的输出掩盖检索路径错误。
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            net.analog.output.weight.normal_(std=.02)
    if net.group_query is not None:
        # 只在不更新权重的人工探针激活残差，核查查询和骨干之间的梯度。
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            net.group_query.output.weight.normal_(std=.02)
    ref = sample(72, plan)
    ref = ref._replace(numeric=net.numeric_columns(ref.numeric))
    net.norm.fit_from_batches([ref])
    net.norm.fit_bins_from_batches([ref])


def probe(directory, arm, *, grouping=False, windows=False, grid=False, history=False, memory=False, match=False, pool=False, axis=False, volume=False, paths=False, contrast=False, refine=False, weekpair=False, rhythm=False, cadence=False, projection=False, weekalign=False, boundary=False, analog=False, query=False, survival=False, next_supervised=False):
    """两条路径同一初始化、同一输入。计时不含初始化和向主机复制。"""
    # 04 §4：只接受所选计划内的状态模型。历史配方名称不能替代本轮实物。
    require(sum((windows, grouping, grid, history, memory, match, pool, axis, volume, paths, contrast, refine, weekpair, rhythm, cadence, projection, weekalign, boundary, analog, query, survival, next_supervised)) <= 1, "04 §4：一次只能检查一份计划")
    if projection:
        pair = pwm_pilot.projection_proposal(directory)["pair"]
    elif next_supervised:
        pair = pwm_pilot.next_supervised_proposal(directory)["pair"]
    elif survival:
        pair = pwm_pilot.survival_proposal(directory)["pair"]
    elif query:
        pair = pwm_pilot.query_proposal(directory)["pair"]
    elif analog:
        pair = pwm_pilot.analog_proposal(directory)["pair"]
    elif boundary:
        pair = pwm_pilot.boundary_proposal(directory)["pair"]
    elif weekalign:
        pair = pwm_pilot.weekalign_proposal(directory)["pair"]
    elif cadence:
        pair = pwm_pilot.cadence_proposal(directory)["pair"]
    elif rhythm:
        pair = pwm_pilot.rhythm_proposal(directory)["pair"]
    elif weekpair:
        pair = pwm_pilot.weekpair_proposal(directory)["pair"]
    elif refine:
        pair = pwm_pilot.refine_proposal(directory)["pair"]
    elif contrast:
        pair = pwm_pilot.contrast_proposal(directory)["pair"]
    elif paths:
        pair = pwm_pilot.paths_proposal(directory)["pair"]
    elif volume:
        pair = pwm_pilot.volume_proposal(directory)["pair"]
    elif axis:
        pair = pwm_pilot.axis_proposal(directory)["pair"]
    elif pool:
        pair = pwm_pilot.pool_proposal(directory)["pair"]
    elif match:
        pair = pwm_pilot.match_proposal(directory)["pair"]
    elif memory:
        pair = pwm_pilot.memory_proposal(directory)["pair"]
    elif history:
        pair = pwm_pilot.history_proposal(directory)["pair"]
    elif grid:
        pair = pwm_pilot.grid_proposal(directory)["pair"]
    elif windows:
        pair = pwm_pilot.window_proposal(directory)["pair"]
    elif grouping:
        pair = pwm_pilot.grouping_proposal(directory)["pair"]
    else:
        pair = pwm_pilot.recipes(directory)
    require(arm in pair and arm not in pwm_pilot.BASELINES, "04 §4：所选方案中没有该状态模型")
    raw = pair[arm]
    cfg = parse_recipe(raw, path=None, tasks=("drop_50",))
    require(cfg.model.pwm in ("local", "factored") or cfg.model.pwm_backbone == "next_supervised", "04 §2：只核对本轮状态模型")
    device = resolve_device(1)
    require(device.type == "npu" and torch.npu.device_count() == 1, "03 §4：须独占单张昇腾卡")
    torch.npu.set_device(0)
    metas, plan = _geometry()
    torch.manual_seed(17)
    net = PanelNet(cfg.model, meta_fingerprint(metas[0]), plan=plan)
    sample = _boundary_batch if boundary else (_cadence_batch if cadence or weekalign or analog or query or survival else _batch)
    _reference_inputs(net, plan, sample)
    batch = sample(cfg.train.batch_size, plan)
    batch = TensorBatch(*(v.to(device) if torch.is_tensor(v) else v for v in batch))
    is_next = cfg.model.pwm_backbone == "next_supervised"
    chunks = replace(cfg.model, column_chunks=1 if is_next else 8, recompute_chunks=not is_next)
    other = PanelNet(chunks, meta_fingerprint(metas[0]), plan=plan)
    other.load_state_dict(net.state_dict())
    # 03 §4.1。双份梯度图用小批次验等，后面的计时和显存仍按实际训练批量。
    example = TensorBatch(*(v[:8] if v is not None else None for v in batch)) if is_next else batch
    checks = _check(net.to(device), other.to(device), example)
    del other
    net.zero_grad(set_to_none=True)
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(device)
    torch.manual_seed(17)
    net.train()
    times = []
    for step in range(16):
        start = time.perf_counter()
        net.zero_grad(set_to_none=True)
        net(batch).mean().backward()
        torch.npu.synchronize()
        if step >= 4:
            times.append(time.perf_counter() - start)
    elapsed = median(times)
    peak = peak_memory(device)["peak_bytes"]
    if not is_next and net.returns is not None:
        layer = net.returns
        with torch.no_grad():
            summary, _, _, sides = layer.features(batch.numeric, batch.present)
            actual = sides[4].cpu()[[72, 75, 79, 81]].tolist()
            expected = [0, 1, 1, -1] if layer.mode in ("both", "risk") else [0]*4
            outputs = layer(batch.numeric, batch.present)
        require(actual == expected and torch.isfinite(summary).all().item()
                and not outputs[5].any().item() and outputs[4].abs().sum().item() > 0
                and layer.query.weight.grad.abs().sum().item() > 0,
                "04 §4：回访反例、有效查询或空白用户核对失败")
    require(peak and elapsed > 0, "03 §4：未取得有效计时或显存读数")
    forward = []
    net.eval()
    with torch.no_grad():
        for step in range(16):
            start = time.perf_counter()
            values = net(batch)
            torch.npu.synchronize()
            if step >= 4:
                forward.append(time.perf_counter() - start)
    require(torch.isfinite(values).all().item() and median(forward) > 0, "03 §4：前向检查失败")
    return dict(arm=arm, recipe_sha256=digest(raw), parameters=net.n_params, **checks,
                forward_rows_per_second=cfg.train.batch_size / median(forward),
                batch_size=cfg.train.batch_size, median_step_ms=1000 * elapsed, peak_bytes=peak,
                labels=0, optimizer_steps=0, registrable=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes", type=Path, required=True)
    parser.add_argument("--arm", required=True, help="所选计划内的状态模型名称")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--survival", action="store_true", help="比较个人回访间隔与固定日回访率")
    version.add_argument("--next-supervised", action="store_true", help="比较 NEXT 随机初始化的联合与分解图")
    version.add_argument("--query", action="store_true", help="比较末窗查询的独立组键与组均值键")
    version.add_argument("--analog", action="store_true", help="比较相似两周和它之后已见的四周")
    version.add_argument("--boundary", action="store_true", help="比较历史四周分布和严格减半界线")
    version.add_argument("--weekalign", action="store_true", help="跨周同一日位注意力")
    version.add_argument("--projection", action="store_true", help="逐列投影与语义组对齐")
    version.add_argument("--cadence", action="store_true", help="日级回访间隔与截止日读出")
    version.add_argument("--rhythm", action="store_true", help="个人历史水平与波动尺度对照")
    version.add_argument("--weekpair", action="store_true", help="单周分窗与总量读出配对")
    version.add_argument("--refine", action="store_true", help="复用因果层的二次字段交互")
    version.add_argument("--contrast", action="store_true", help="长期水平与短期突变注意力对照")
    version.add_argument("--paths", action="store_true", help="逐列时间编码与跨周注意力对照")
    version.add_argument("--volume", action="store_true", help="锚点计数读出对照")
    version.add_argument("--axis", action="store_true", help="分组跨周注意力对照")
    version.add_argument("--pool", action="store_true", help="核对组内动态与静态加权对照")
    version.add_argument("--match", action="store_true", help="核对相似周与邻近周对照")
    version.add_argument("--memory", action="store_true", help="核对双通道的周距权重")
    version.add_argument("--history", action="store_true", help="核对列内与组内的变化幅度")
    version.add_argument("--grid", action="store_true", help="核对分段刻度对照")
    version.add_argument("--windows", action="store_true", help="核对相邻分窗的对照")
    version.add_argument("--grouping", action="store_true", help="核对分组对照，默认核对第二轮")
    args = parser.parse_args()
    print(canonical(probe(args.recipes, args.arm, grouping=args.grouping,
                    windows=args.windows, grid=args.grid, history=args.history, memory=args.memory, match=args.match, pool=args.pool, axis=args.axis, volume=args.volume, paths=args.paths, contrast=args.contrast, refine=args.refine, weekpair=args.weekpair, rhythm=args.rhythm, cadence=args.cadence, projection=args.projection, weekalign=args.weekalign, boundary=args.boundary, analog=args.analog, query=args.query, survival=args.survival, next_supervised=args.next_supervised)).decode())
