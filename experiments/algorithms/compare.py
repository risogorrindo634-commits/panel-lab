"""03 §3、§5.1。按冻结环境逐项核对回放结果；资源只列观察值，不能替代单卡验收。"""
from argparse import ArgumentParser
import json
from pathlib import Path

from model.config import recipe_sha256


def differences(left, right, path=""):
    if type(left) is not type(right):
        yield path
    elif isinstance(left, dict):
        for name in sorted(left.keys() | right.keys()):
            child = f"{path}.{name}"
            if name not in left or name not in right:
                yield child
            else:
                yield from differences(left[name], right[name], child)
    elif isinstance(left, list):
        if len(left) != len(right):
            yield path
        for i, (a, b) in enumerate(zip(left, right)):
            yield from differences(a, b, f"{path}[{i}]")
    elif left != right:
        yield path


def compare(before, after):
    if set(before) != set(after) or not before:
        raise ValueError("03 §5.1：实验臂不同或为空")
    summary = {}
    for name in before:
        a, b = before[name].copy(), after[name].copy()
        old, new = a.pop("resources"), b.pop("resources")
        changed = list(differences(a, b))
        summary[name] = dict(changed=changed, before_sha256=recipe_sha256(a), after_sha256=recipe_sha256(b),
                             seconds=[v["timing"]["total_seconds"] for v in (old, new)],
                             child_peak_rss=[v["rss"] for v in (old, new)])
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    summary = compare(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.before, args.after)))
    print(json.dumps(summary, indent=2))
    raise SystemExit(int(any(row["changed"] for row in summary.values())))
