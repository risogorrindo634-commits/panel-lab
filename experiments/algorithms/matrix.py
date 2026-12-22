"""03 §5.1。生成 NEXT 组件笛卡尔积，逐臂冻结。可选的张量冒烟无面板、无试验调度。"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from model.config import recipe_payload
from rsi.schema import save
from tools.algorithms import preview


def arms(base, task):
    baseline = preview(base, task)
    space = {"model.tokenizer": ("piecewise", "sqrt", "threshold"),
             "model.backbone": ("block", "factored"),
             "pretrain.objective": ("distribution", "huber"),
             "finetune.objective": ("bce", "focal")}
    for sequence in product(*space.values()):
        patch = {}
        factors = []
        for key, value in zip(space, sequence, strict=True):
            section, field = key.split(".")
            if baseline["effective"][section][field] != value:
                patch.setdefault(section, {})[field] = value
                factors.append(key)
        if not factors:
            yield baseline
        else:
            yield preview(base, task, dict(base_sha256=baseline["effective_sha256"], factors=factors, patch=patch))


def smoke(arm):
    """05 §2。小型纯张量反向检查，避免把接口兼容误作数值可用。"""
    import torch
    from experiments.algorithms.portable import inputs
    from model.algorithm import Batch, Stage
    from model.columns import ColumnPlan
    from model.config import parse_recipe
    from model.pipeline import Pipeline

    torch.set_num_threads(1)
    torch.manual_seed(17)
    cfg = parse_recipe(arm["recipe"], path=None, tasks=(arm["task"],))
    flow = Pipeline.resolve(cfg)
    layout = ColumnPlan(numeric=("c", "a", "b"), groups=("x", "y"), numeric_group_ids=(0, 0, 1), n_periods=4)
    raw = inputs()
    batch = Batch(raw.numeric, None, None, None, raw.present, None, None, raw.pad_mask)
    model = flow.build(layout, "合成")
    model.mix.fit([batch])
    for stage in (Stage.PRETRAIN, Stage.FINETUNE):
        opt = flow.start(model, stage)
        ctx = flow.epoch(model, opt, stage, 1)
        if stage == Stage.PRETRAIN:
            step = flow.spec.pretrain_step(model, flow.features(batch, ctx), ctx)
        else:
            step = flow.step(model, batch._replace(label=torch.tensor([1., 0., float("nan"), 1.])), 1)
        assert step.count > 0 and torch.isfinite(step.loss)
        flow.update(opt, step, ctx)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        opt.zero_grad(set_to_none=True)
        if stage == Stage.PRETRAIN:
            model, _ = flow.transition(model)
    restored = flow.build(layout, "合成", inference=True)
    restored.load_state_dict(model.state_dict())
    restored.eval()
    with torch.no_grad():
        assert torch.isfinite(flow.predict(restored, batch)).all()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    digests = []
    for arm in arms(recipe_payload(args.recipe), args.task):
        if args.smoke:
            smoke(arm)
        digest = arm["effective_sha256"]
        digests.append(digest)
        save(args.out/digest/"recipe.json", arm["recipe"])
        save(args.out/digest/"plan.json", arm)
    assert len(set(digests)) == 24
    save(args.out/"matrix.json", dict(arms=digests, tensor_smoke=args.smoke, execution_authorized=False))


if __name__ == "__main__":
    main()
