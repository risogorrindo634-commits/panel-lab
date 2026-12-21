"""03 §5.1。只操作规范 JSON。独立编排端不导入训练包或运行配方里的代码。"""
from copy import deepcopy

from rsi.schema import digest, require


def merge(base, patch):
    """对象递归合并，数组与标量整体替换。关闭预训练原子移除该阶段所有默认参数。"""
    require(isinstance(patch, dict), "03 §5：覆盖必须是对象")
    result = deepcopy(base)
    for key, value in patch.items():
        if key == "pretrain" and isinstance(value, dict) and value.get("enabled") is False:
            require(set(value) == {"enabled"}, "03 §5：关闭预训练时不得附带其他字段")
            result[key] = {"enabled": False}
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def differences(before, after, prefix=""):
    changes = {}
    for key in sorted(before.keys() | after.keys()):
        path = prefix + key
        x, y = before.get(key), after.get(key)
        if isinstance(x, dict) and isinstance(y, dict):
            changes.update(differences(x, y, path + "."))
        elif key not in before or key not in after or digest(x) != digest(y):
            changes[path] = dict(before=x, after=y, added=key not in before, removed=key not in after)
    return changes


def freeze(before, after, factors):
    """因子来自预登记计划，不能由候选差异反推。"""
    changes = differences(before, after)
    require(isinstance(factors, list) and all(isinstance(k, str) for k in factors)
            and bool(changes) and sorted(changes) == sorted(factors),
            f"03 §5.1：实际变化与登记因素不符 {sorted(changes)}")
    return dict(baseline=before, baseline_sha256=digest(before), effective=after,
                effective_sha256=digest(after), changes=changes)
