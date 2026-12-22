"""03 §3、§4.1。只用人工张量核对 NEXT 历史目标、解冻辅助和推理。无标签、无参数更新。"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
import time

import torch

from experiments.pwm.bridge_probe import _batch
from experiments.pwm.pilot import _geometry
from model.batch import TensorBatch
from model.config import parse_recipe
from model.loop import peak_memory, resolve_device, seed_everything
from model.net import PanelNet
from model.next_steps import freeze, historical_forward
from panel_io.meta import meta_fingerprint
from rsi.pwm_pilot import FULL, next_full_proposal
from rsi.schema import canonical, digest, require


def history_step(net, batch, *, pretrain):
    net.zero_grad(set_to_none=True)
    loss, terms, logits = historical_forward(net, batch, pretrain=pretrain)
    if not pretrain:
        # 探针不使用标签。让任务头、查询和历史头同时反向，检验解冻后的显存。
        loss = .1*loss + logits.mean()
    loss.backward()
    return loss.detach(), {key: n for key, (_, n) in terms.items()}


def probe(directory):
    """只有单卡可见时进行登记配方的等批量核验。不能把步骤计时当成真实数据的训练成本。"""
    raw = next_full_proposal(directory)["pair"][FULL]
    cfg = parse_recipe(raw, path=None, tasks=("drop_50",))
    device = resolve_device(1)
    require(device.type == "npu" and torch.npu.device_count() == 1, "03 §4：须独占单张昇腾卡")
    torch.npu.set_device(0)
    seed_everything(17)
    metas, plan = _geometry()
    net = PanelNet(cfg.model, meta_fingerprint(metas[0]), plan=plan)
    sample = _batch(cfg.train.batch_size, plan)
    net.mix.fit([sample])
    net.to(device)
    batch = TensorBatch(*(v.to(device) if torch.is_tensor(v) else v for v in sample))
    results = {}
    for stage in ("history", "auxiliary", "inference"):
        net.zero_grad(set_to_none=True)
        net.train(stage != "inference")
        if stage == "auxiliary":
            freeze(net, False)
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(device)
        durations = []
        for i in range(6):
            start = time.perf_counter()
            if stage == "inference":
                with torch.inference_mode():
                    value = net(batch)
            else:
                value, counts = history_step(net, batch, pretrain=stage == "history")
            torch.npu.synchronize()
            if i >= 2:
                durations.append(time.perf_counter()-start)
            require(torch.isfinite(value).all().item(), "03 §3：NEXT 在人工输入上出现非有限值")
        peak = peak_memory(device)["peak_bytes"]
        require(peak and median(durations) > 0, "03 §4：缺少有效计时或峰值")
        row = dict(median_step_ms=median(durations)*1000, peak_bytes=peak)
        if stage != "inference":
            row["counts"] = {k: int(v.item()) for k, v in counts.items()}
            require(row["counts"]["V1"] and row["counts"]["V2"]
                    and (row["counts"]["C"] > 0) == (stage == "history"),
                    "01 §8：预测或重建目标不符")
            gradients = [p.grad for p in net.parameters() if p.grad is not None]
            require(torch.stack([g.isfinite().all() for g in gradients]).all().item()
                    and net.pretext.value.output.weight.grad.abs().sum().item() > 0
                    and (net.pretext.cell.outputs[0].weight.grad is None) == (stage == "auxiliary")
                    and (net.readout.queries.grad is None) == (stage == "history"),
                    "03 §3：历史目标、任务查询梯度范围或有限性无效")
        results[stage] = row
    return dict(arm=FULL, recipe_sha256=digest(raw), parameters=net.n_params, batch_size=cfg.train.batch_size,
                labels=0, optimizer_steps=0, registrable=False, stages=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes", type=Path, required=True)
    print(canonical(probe(parser.parse_args().recipes)).decode())
