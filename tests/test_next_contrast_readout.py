"""01 §6、§8、03 §1、§3、§5、04 §2、§4。NEXT 多尺度时序对比读出（TemporalContrastReadout）正反例测试。"""
from __future__ import annotations

from copy import deepcopy
import os

import pytest
import torch

from adapters import transfer_export
from launcher import core
from model.algorithm import Batch, Stage
from model.config import ConfigError, parse_recipe
from model.errors import ModelError
from model.next_attention import QueryReadout, TemporalContrastReadout
from model.next_core import NextCore
from model.next_steps import layer_optimizer
from rsi import research, schema
from test_next_boundaries import net
from test_research_learning import ROOT, current
from test_yambda_transfer import candidate, example


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    former = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(former)


def _contrast_recipe(readout="contrast", *, micro_batch=0, scheduler="constant", epochs=2, freeze_epochs=1):
    row = deepcopy(current()["recipe"])
    row["model"].update(width=256, backbone="block4", group_size=32, event_token=True, micro_batch=micro_batch)
    row["pretrain"].update(objective="events", epochs=1, dropout=0.0, batch_size=8)
    row["finetune"].update(
        epochs=epochs, freeze_epochs=freeze_epochs, dropout=0.0, batch_size=8,
        history_aux=0.0, aux_objective="both", aux_init="inherit",
        scheduler=scheduler, readout=readout,
    )
    return row


@pytest.mark.parametrize("periods", (1, 3, 4, 8, 12, 64))
def test_contrast_readout_isolates_absent_nans_and_preserves_zero_rows(periods):
    """缺席期置 NaN、有效零值保留、全缺席行输出与梯度精确归零，覆盖短/中/长物理窗。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        layer = TemporalContrastReadout(1, dim=32)
        with torch.no_grad():
            # 开启残差出口，检验完整对比路径在极端掩码下的前向与反向数值稳定性。
            layer.contrast_out.weight.normal_(std=0.05)
        valid = torch.zeros(5, periods, dtype=torch.bool)
        valid[0] = False                        # 全缺席
        valid[1] = True                         # 全在场
        valid[2, 0] = True                      # 仅首期在场
        valid[3, -1] = True                     # 仅末期在场
        valid[4, ::2] = True                    # 隔期在场
        values = torch.randn(5, periods, 3, 32)
        values[1, :, :, :] = 0.0                # 合法零行为（01 §6）
        values[~valid] = float("nan")           # 缺席期注入 NaN（01 §8 反例）
        hidden = values.clone().detach().requires_grad_(True)
        out = layer(hidden, valid)
        assert out.shape == (5, 1, 32)
        assert torch.isfinite(out).all()
        assert out[0].count_nonzero() == 0

        out.sum().backward()
        grad = hidden.grad
        assert torch.isfinite(grad).all()
        assert grad[~valid].count_nonzero() == 0
        assert grad[0].count_nonzero() == 0
        assert grad[1:].abs().sum() > 0


def test_zero_init_alignment_and_first_step_contrast_activation():
    """初始前向与默认 QueryReadout 逐元素一致，且首步反向即给 contrast_out 注入非零梯度。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        base = QueryReadout(1, dim=32)
        contrast = TemporalContrastReadout(1, dim=32)
        contrast.load_state_dict(base.state_dict(), strict=False)
        assert contrast.contrast_out.weight.count_nonzero() == 0

        hidden = torch.randn(4, 12, 3, 32, requires_grad=True)
        valid = torch.ones(4, 12, dtype=torch.bool)
        valid[0, :4] = False
        valid[1, 6:] = False
        out_base = base(hidden.detach(), valid)
        out_con = contrast(hidden, valid)
        torch.testing.assert_close(out_con, out_base)

        out_con.square().mean().backward()
        assert contrast.contrast_out.weight.grad is not None
        assert contrast.contrast_out.weight.grad.abs().sum() > 0
        assert torch.isfinite(hidden.grad).all()


def test_legacy_recipe_compat_and_invalid_readout_rejected():
    """旧配方不含 readout 键时不自动补键；非法 readout 取值在配置层与核心层均拒绝。"""
    old_payload = deepcopy(current()["recipe"])
    old_payload["finetune"].pop("readout", None)
    parsed = parse_recipe(old_payload, path=None, tasks=("drop_50",))
    assert "readout" not in parsed.settings.effective()["finetune"]
    _, old_model, _ = net(old_payload)
    assert type(old_model.readout) is QueryReadout

    bad_payload = _contrast_recipe(readout="contrast")
    bad_payload["finetune"]["readout"] = "unknown_head"
    with pytest.raises(ConfigError, match="03 §5"):
        parse_recipe(bad_payload, path=None, tasks=("drop_50",))

    _, good_model, _ = net(_contrast_recipe(readout="contrast"))
    assert isinstance(good_model.readout, TemporalContrastReadout)
    with pytest.raises(ModelError, match="04 §2"):
        NextCore(good_model.mix, depth=4, readout="unknown_head")


def test_freeze_layerwise_optimizer_and_reproducibility():
    """验证冻结期读出保持可训、layer_optimizer 归入 lr_scale=1.0，且同种子微批复现一致。"""
    recipe = _contrast_recipe(readout="contrast", scheduler="layerwise", epochs=3, freeze_epochs=1, micro_batch=2)
    flow, model, raw = net(recipe)
    batch = Batch.features(raw)._replace(label=torch.tensor([1.0, 0.0, 1.0, 0.0]))
    opt = flow.start(model, Stage.FINETUNE)

    # 核对 layer_optimizer：readout.*（含 contrast_*）均在 lr_scale == 1.0 组。
    readout_ids = {id(p) for p in model.readout.parameters()}
    scaled_one = {id(p) for g in opt.param_groups if g.get("lr_scale") == 1.0 for p in g["params"]}
    assert readout_ids <= scaled_one

    # 冻结期：骨干冻结，TemporalContrastReadout 全部参数可训练。
    flow.epoch(model, opt, Stage.FINETUNE, 1)
    assert not any(p.requires_grad for p in model.body.parameters())
    assert all(p.requires_grad for p in model.readout.parameters())

    # 同种子两次训练步骤严格复现（03 §3）。
    def run_once(micro_batch):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(99)
            fl, md, rw = net(_contrast_recipe(readout="contrast", micro_batch=micro_batch))
            bt = Batch.features(rw)._replace(label=torch.tensor([1.0, 0.0, 1.0, 0.0]))
            op = fl.start(md, Stage.FINETUNE)
            ctx = fl.epoch(md, op, Stage.FINETUNE, 1)
            step = fl.step(md, bt, 1)
            op.zero_grad(set_to_none=True)
            fl.update(op, step, ctx)
            return step.loss.detach().clone(), md.readout.contrast_out.weight.detach().clone()

    loss_a, w_a = run_once(0)
    loss_b, w_b = run_once(0)
    loss_m, w_m = run_once(2)
    assert torch.equal(loss_a, loss_b) and torch.equal(w_a, w_b)
    torch.testing.assert_close(loss_a, loss_m, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_a, w_m, atol=1e-5, rtol=1e-5)


def test_shared_checkpoint_contrast_vs_default_and_v2_compile(tmp_path):
    """经签名启动器验证一次预训练快照被 contrast 与 default 共同继承并完成无标签推理，且 v2 编译通过。"""
    export_dir = tmp_path / "data"
    transfer_export.project(
        [example()],
        dict(candidate(15), dataset="yambda_5b"),
        dict(name="item_context", max_period=11, sha256="1" * 64),
        export_dir,
    )
    view = export_dir / "views/W11/drop_50"
    key = tmp_path / "key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    registry = tmp_path / "registry"

    def run_launch(name, recipe, *, init=None):
        rpath = tmp_path / f"{name}.json"
        schema.save(rpath, recipe)
        out = tmp_path / name
        log = core.launch(core.LaunchRequest(
            role="train", panels=[view / "train"], task="drop_50", seed=17,
            key=key, registry=registry, out=out, recipe=rpath, init=init, extra_args=["--quiet"],
        ))
        return out, log

    parent = _contrast_recipe(readout="contrast", micro_batch=4)
    parent["checkpoint"] = dict(export=True, source_task="", recipient="", source_sha256="")
    p_out, p_log = run_launch("parent_contrast", parent)
    assert p_log["exit_code"] == 0
    parent_sha = schema.file_hash(p_out / "access_log.json")

    # 同一份预训练快照分别被 contrast 与 default 读出继承并各自完成无标签推理。
    for mode in ("contrast", "default"):
        child = deepcopy(parent)
        child["pretrain"] = {"enabled": False}
        child["finetune"].update(initialization="checkpoint", readout=mode)
        child["checkpoint"] = dict(export=False, source_sha256=parent_sha,
                                   source_task="drop_50", recipient="drop_50")
        c_out, c_log = run_launch(f"child_{mode}", child, init=p_out)
        assert c_log["exit_code"] == 0
        pred_out = tmp_path / f"pred_{mode}"
        plog = core.launch(core.LaunchRequest(
            role="predict", panels=[view / "inference"], task="drop_50",
            key=key, registry=registry, out=pred_out, model=c_out,
            extra_args=["--quiet", "--batch-size", "8"],
        ))
        assert plog["exit_code"] == 0 and (pred_out / "result_0.csv").is_file()

    # 验证 rsi.research 编译器对 finetune.readout 单因素 L2 研究计划的展开（共享快照，1 预训练 + 4 微调 + 4 推理）。
    base_study = deepcopy(schema.read(ROOT / "recipes/next_transfer.json")["study"])
    base_study["level"] = "L2"
    base_study["seeds"] = [143]
    base_study["factor"] = "finetune.readout"
    base_study["recipe"]["finetune"]["readout"] = "contrast"
    base_study["ablation"] = {"finetune": {"readout": "default"}}
    base_study["search"] = {"finetune.readout": ["contrast", "default"]}
    base_study["question"] = dict(
        hypothesis="同快照固定四轮微调下，多尺度时序对比读出能否提升主任务 AUC 并缩小对同输入强树差距？",
        direction="increase",
        counterexample="多尺度时序对比读出对默认查询读出的配对 AUC 差为负或 AP 下降。",
        stop="固定四轮末轮判定；单种子仅初筛，正向信号需多种子复验并与同输入强树配对。",
    )
    reg = research.register(base_study, cards=4)
    study_path = tmp_path / "contrast_study.json"
    schema.save(study_path, reg)
    preview = research.preview(ROOT, study_path)
    assert preview["pretraining_runs"] == 1
    assert preview["network_trainings"] == 4
    assert preview["checkpoint_reuses"] == 1
    assert preview["predictions"] == 4
