"""00 §5.3、03 §1.1。生成依赖同一预训练快照的下游配方。计划不产生签名，也不派发。"""
import argparse
from pathlib import Path

from rsi import guard
from rsi.native import resolve
from rsi.schema import canonical, digest, fields, file_hash, identifier, read, require, save


def exported(directory):
    """03 §1.1。即使只推理导出任务，也要先核实预训练快照和最终模型。"""
    log = directory / "access_log.json"
    record = read(log)
    require(record.get("role") == "train" and record.get("exit_code") == 0 and record.get("signature")
            and record.get("parents") == [] and record.get("inherited") == [],
            "03 §1.1：需要单级成功上游，执行前仍须由启动器核验签名")
    for name in ("backbone.safetensors", "config.json", "train_report.json", "model.safetensors"):
        require(file_hash(directory / name) == record["artifacts"][name], "03 §1.1：上游附件摘要不符")
    parent = read(directory / "config.json")["pipeline"]
    require(parent["effective"].get("checkpoint", {}).get("export") is True
            and parent["transfer"]["checkpoint"]["sha256"] == record["artifacts"]["backbone.safetensors"],
            "03 §1.1：上游未导出预训练主干")
    return record, parent, file_hash(log)


def downstream(directory, targets, *, code=guard.SOURCE):
    record, parent, source = exported(directory)
    from rsi.schema import decode
    identity = parent["effective"]["algorithm"]
    catalog = decode(guard._capture(guard.argv("tools.algorithms"), code))
    entry, = [a for a in catalog["algorithms"] if (a["name"], a["version"]) ==
              (identity["name"], identity["version"])]
    recipient = entry["constraints"]["checkpoint"]["recipient_algorithm"]
    plans = {}
    require(isinstance(targets, dict) and targets, "04 §4：接收方不能为空")
    for name, target in targets.items():
        identifier(name)
        fields(target, "task finetune")
        task = identifier(target["task"])
        require(isinstance(target["finetune"], dict) and "initialization" not in target["finetune"],
                "03 §5.1：接收方不能替换初始化来源")
        algorithm = dict(identity, name=recipient)
        recipe = dict(algorithm=algorithm, model=parent["effective"]["model"],
                      checkpoint=dict(source_sha256=source, source_task=record["task"], recipient=task),
                      finetune=dict(target["finetune"], initialization="checkpoint"))
        effective, = resolve(code, task, [recipe])
        plans[name] = dict(task=task, recipe=recipe, recipe_sha256=digest(recipe), effective_sha256=digest(effective))
    return dict(parent=record["run_id"], source_sha256=source, seed=record["seed"], recipients=plans,
                execution_authorized=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("init", "targets", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = downstream(args.init, read(args.targets))
    for name, plan in result["recipients"].items():
        save(args.out / name / "recipe.json", plan["recipe"])
    save(args.out / "dependencies.json", result)
    print(canonical(dict(recipients=list(result["recipients"]), execution_authorized=False)).decode())


if __name__ == "__main__":
    main()
