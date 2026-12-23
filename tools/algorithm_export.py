"""03 §5、05 §3。导出无 RSI 的开发复现实例。绝不携带数据、凭据、权重或正式判定。"""
import argparse
from importlib.metadata import version
from pathlib import Path
import platform

from rsi import experience, guard, research, station
from rsi.schema import digest, file_hash, plain, read, require, save
from tools.algorithms import capabilities
from model.catalog import registry


def export(study, target, feedback=()):
    code = guard.SOURCE
    plan = research.compile_plan(code, study)
    path = plain(target)
    require(not path.exists() and code not in path.parents, "03 §1：迁移包须写入仓库外新目录")
    spec = registry().get(study["recipe"]["algorithm"])
    reports = []
    for inbox in feedback:
        require(station.phase(inbox) != "stopped", "04 §4：中止批次不能作为迁移消融证据")
        record = experience.load(inbox)
        require(record["provenance"] and record["provenance"]["source"] == plan["frozen"]["source"]
                and digest(record["study"]) == digest(study), "04 §4：消融与导出的研究不一致")
        reports.append(dict(evidence=record["evidence"], provenance=record["provenance"], findings=record["findings"], status="open"))
    files = [code/"train.py", code/"predict.py"]
    for package in ("model", "panel_io", "ledger", "evaluator", "gbdt"):
        files.extend(sorted((code/package).glob("*.py")))
    path.mkdir(parents=True)
    hashes = {}
    for src in files:
        name = src.relative_to(code).as_posix()
        save(path/name, plain(src).read_bytes())
        hashes[name] = file_hash(path/name)
    require(guard.code_digest(code) == plan["frozen"]["source"], "00 §5：导出过程中实现漂移")
    save(path/"recipe.json", study["recipe"])
    save(path/"study.json", study)
    result = dict(schema="algorithm-export-v1", implementation=hashes, python=platform.python_version(),
                  dependencies={k:version(k) for k in ("numpy","pandas","pyarrow","torch","safetensors")},
                  declaration=capabilities(spec), source=plan["frozen"]["source"],
                  recipe_sha256=digest(study["recipe"]), study_sha256=digest(study),
                  data=study["data"], stages=study["stages"], seeds=study["seeds"],
                  controls=study["ablation"], observations=reports, registrable=False,
                  execution_authorized=False)
    save(path/"manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, action="append", default=[])
    args = parser.parse_args()
    export(read(args.study), args.out, args.feedback)


if __name__ == "__main__":
    main()
