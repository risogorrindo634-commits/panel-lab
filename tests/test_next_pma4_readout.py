"""01 §6、§8、03 §1、§3、§5、04 §2、§4。NEXT 轻量多查询注意力池化读出（finetune.readout=pma4）正反例测试。"""
from __future__ import annotations

from copy import deepcopy
import os

import pytest
import torch

from adapters import transfer_export
from launcher import core
from model.algorithm import Batch, Stage
from model.config import ConfigError, parse_recipe, recipe_sha256
from model.errors import ModelError
from model.next_attention import MultiQueryReadout, QueryReadout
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


def _pma4_recipe(readout="pma4", *, tokenizer="plr", trajectory="causal_delta",
                 absence_state="continuous", objective="decay4",
                 micro_batch=0, freeze_epochs=1, epochs=2):
    row = deepcopy(current()["recipe"])
    row["model"].update(
        width=256, backbone="block4", group_size=32, event_token=True,
        tokenizer=tokenizer, trajectory=trajectory, absence_state=absence_state,
        micro_batch=micro_batch, column_chunks=1,
    )
    row["pretrain"].update(objective=objective, epochs=1, dropout=0.0, batch_size=8)
    row["finetune"].update(
        epochs=epochs, freeze_epochs=freeze_epochs, dropout=0.0, batch_size=8,
        history_aux=0.0, aux_objective="both", aux_init="inherit",
        scheduler="layerwise_cosine", readout=readout, objective="bce_aucm",
        ema_samples=0, drop_path=0.0,
    )
    return row


def test_pma4_zero_init_equivalence_param_budget_and_gradient_flow():
    """零初始化出口与 default 精确一致、512 维增量参数轻量化（<350k），首两步全链路梯度贯通。"""
    base_512 = QueryReadout(1, 512)
    pma_512 = MultiQueryReadout(1, 512)
    extra_params = sum(p.numel() for p in pma_512.parameters()) - sum(p.numel() for p in base_512.parameters())
    assert 200_000 < extra_params < 350_000

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        _, md_def, rw = net(_pma4_recipe("default"))
        torch.manual_seed(17)
        _, md_pma, _ = net(_pma4_recipe("pma4"))
        assert isinstance(md_pma.readout, MultiQueryReadout)
        assert md_pma.readout.pma_out.weight.count_nonzero() == 0

        with torch.no_grad():
            shared = {k: v for k, v in md_def.state_dict().items() if k in md_pma.state_dict()}
            md_pma.load_state_dict({**md_pma.state_dict(), **shared}, strict=True)
        md_def.eval()
        md_pma.eval()
        bt = Batch.features(rw)
        torch.testing.assert_close(md_pma(bt), md_def(bt), atol=0.0, rtol=0.0)

        md_pma.train()
        opt = torch.optim.SGD(md_pma.parameters(), lr=0.1)
        target = torch.tensor([1.0, 0.0, 1.0, 0.0])

        opt.zero_grad(set_to_none=True)
        loss1 = torch.nn.functional.binary_cross_entropy_with_logits(md_pma(bt), target)
        loss1.backward()
        assert md_pma.readout.pma_out.weight.grad is not None
        assert torch.isfinite(md_pma.readout.pma_out.weight.grad).all()
        assert md_pma.readout.pma_out.weight.grad.abs().sum() > 0
        opt.step()

        opt.zero_grad(set_to_none=True)
        loss2 = torch.nn.functional.binary_cross_entropy_with_logits(md_pma(bt), target)
        loss2.backward()
        for name in ("extra_queries", "pma_norm.scale", "pma_in.weight", "pma_mid.scale", "pma_out.weight"):
            param = dict(md_pma.readout.named_parameters())[name]
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
            assert param.grad.abs().sum() > 0, name


def test_pma4_nan_isolation_state_valid_and_empty_row_exact_zero():
    """01 §6、§8：缺席槽与补位行注入 NaN 不污染输出和梯度，全空行精确归零。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        ro = MultiQueryReadout(1, 32)
        with torch.no_grad():
            ro.pma_out.weight.normal_(std=0.2)
            ro.pma_in.bias.fill_(0.5)
        ro.eval()

        # batch=3: 样本0正常，样本1中间缺席，样本2全空（补位行）。
        hidden = torch.randn(3, 4, 3, 32, requires_grad=True)
        valid = torch.tensor([
            [True, True, True, True],
            [True, False, True, False],
            [False, False, False, False],
        ])
        state_valid = torch.tensor([
            [True, True, True, True],
            [True, True, True, True],
            [False, False, False, False],
        ])
        # 在无效字段槽与补位行注入 NaN。
        dirty = torch.where(valid[:, :, None, None].expand(-1, -1, 2, 32), hidden[:, :, :2, :], float("nan"))
        state_col = torch.where(state_valid[:, :, None, None], hidden[:, :, -1:, :], float("nan"))
        full_dirty = torch.cat((dirty, state_col), dim=2)

        for sv in (None, state_valid):
            out = ro(full_dirty, valid, state_valid=sv)
            assert torch.isfinite(out).all()
            torch.testing.assert_close(out[2], torch.zeros_like(out[2]), atol=0.0, rtol=0.0)
            out.sum().backward(retain_graph=True)
            assert torch.isfinite(hidden.grad).all()
            hidden.grad.zero_()


def test_pma4_micro_batch_reproducibility_freeze_and_layerwise_lr():
    """03 §3、§4.1：micro_batch 与同种子复现一致，冻结期保留读出可训，逐层学习率倍率正确为 1.0。"""
    def run_step(micro_batch):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            fl, md, rw = net(_pma4_recipe("pma4", micro_batch=micro_batch, freeze_epochs=0))
            with torch.no_grad():
                md.readout.pma_out.weight.normal_(std=0.05)
            bt = Batch.features(rw)._replace(label=torch.tensor([1.0, 0.0, 1.0, 0.0]))
            op = fl.start(md, Stage.FINETUNE)
            ctx = fl.epoch(md, op, Stage.FINETUNE, 1)
            step = fl.step(md, bt, 1)
            op.zero_grad(set_to_none=True)
            fl.update(op, step, ctx)
            return step.loss.detach().clone(), md.readout.pma_out.weight.detach().clone()

    la, wa = run_step(0)
    lb, wb = run_step(0)
    lm, wm = run_step(2)
    torch.testing.assert_close(la, lb, atol=0.0, rtol=0.0)
    torch.testing.assert_close(wa, wb, atol=0.0, rtol=0.0)
    torch.testing.assert_close(la, lm, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wa, wm, atol=1e-5, rtol=1e-5)

    fl, md, _ = net(_pma4_recipe("pma4", freeze_epochs=1, epochs=2))
    op = layer_optimizer(md, 1e-4, 1e-3)
    for name, expected_wd in (
        ("extra_queries", 1e-3),
        ("pma_in.weight", 1e-3),
        ("pma_out.weight", 1e-3),
        ("pma_norm.scale", 0.0),
        ("pma_mid.scale", 0.0),
        ("pma_in.bias", 0.0),
    ):
        param = dict(md.readout.named_parameters())[name]
        matched = [g for g in op.param_groups if any(p is param for p in g["params"])]
        assert len(matched) == 1, name
        assert matched[0]["lr_scale"] == pytest.approx(1.0), name
        assert matched[0]["weight_decay"] == pytest.approx(expected_wd), name

    fl.epoch(md, op, Stage.FINETUNE, 1)
    assert not md.mix.weight.requires_grad and not md.body.norm.scale.requires_grad
    assert all(p.requires_grad for p in md.readout.parameters())


def test_pma4_schema_rejects_invalid_and_preserves_legacy_digest():
    """03 §5：非法读出值立即被拒，旧配方无 readout 键时保持原 schema 与摘要。"""
    bad = _pma4_recipe("pma8")
    with pytest.raises(ConfigError, match="readout"):
        parse_recipe(bad, path=None, tasks=("drop_50",))

    _, md, _ = net(_pma4_recipe("default"))
    with pytest.raises(ModelError, match="读出结构"):
        NextCore(md.mix, 4, readout="pma8")

    legacy = deepcopy(current()["recipe"])
    assert "readout" not in legacy["finetune"]
    parsed = parse_recipe(legacy, path=None, tasks=("drop_50",))
    assert "readout" not in parsed.settings.effective()["finetune"]
    assert parsed.sha256 == recipe_sha256(legacy)


def test_launcher_pma4_wave2_stack_checkpoint_predict_and_v2_compile(tmp_path):
    """经签名启动器跑通 plr + causal_delta + continuous + pma4 + decay4 + layerwise_cosine + drop_path + EMA + bce_aucm。"""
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
            role="train", panels=[view / "train"], task="drop_50", seed=41,
            key=key, registry=registry, out=out, recipe=rpath, init=init, extra_args=["--quiet"],
        ))
        return out, log

    parent = _pma4_recipe("pma4", micro_batch=4)
    parent["finetune"].update(ema_samples=8, drop_path=0.1)
    parent["checkpoint"] = dict(export=True, source_task="", recipient="", source_sha256="")
    p_out, p_log = run_launch("parent_pma4", parent)
    assert p_log["exit_code"] == 0
    parent_sha = schema.file_hash(p_out / "access_log.json")

    child = deepcopy(parent)
    child["pretrain"] = {"enabled": False}
    child["finetune"].update(initialization="checkpoint")
    child["checkpoint"] = dict(export=False, source_sha256=parent_sha,
                               source_task="drop_50", recipient="drop_50")
    c_out, c_log = run_launch("child_pma4", child, init=p_out)
    assert c_log["exit_code"] == 0
    pred_out = tmp_path / "pred_pma4"
    plog = core.launch(core.LaunchRequest(
        role="predict", panels=[view / "inference"], task="drop_50",
        key=key, registry=registry, out=pred_out, model=c_out,
        extra_args=["--quiet", "--batch-size", "8"],
    ))
    assert plog["exit_code"] == 0 and (pred_out / "result_0.csv").is_file()

    # v2 单因素研究编译（finetune.readout: pma4 vs default）。
    base_study = deepcopy(schema.read(ROOT / "recipes/next_transfer.json")["study"])
    base_study["level"] = "L2"
    base_study["seeds"] = [151]
    base_study["factor"] = "finetune.readout"
    base_study["recipe"]["model"].update(tokenizer="plr", trajectory="causal_delta", absence_state="continuous")
    base_study["recipe"]["finetune"]["readout"] = "pma4"
    base_study["ablation"] = {"finetune": {"readout": "default"}}
    base_study["search"] = {"finetune.readout": ["pma4", "default"]}
    base_study["question"] = dict(
        hypothesis="轻量多查询注意力池化读出（readout=pma4）能否在不损伤 AP 的前提下同时提升 AUC 与 AP？",
        direction="increase",
        counterexample="pma4 相对 default 的配对 AUC 或 AP 差为负。",
        stop="固定末轮判定；单种子仅初筛，正向信号需多种子复验并与同输入强树配对。",
    )
    reg = research.register(base_study, cards=4)
    study_path = tmp_path / "pma4_study.json"
    schema.save(study_path, reg)
    preview = research.preview(ROOT, study_path)
    assert preview["pretraining_runs"] == 1
    assert preview["network_trainings"] == 4
    assert preview["predictions"] == 4
