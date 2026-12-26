"""04 §3：只复用已经清账的训练内强树。不签发、不训练、不查询标签、不增加执行或用量。"""
import ast
from datetime import datetime, timezone
from functools import cache

from rsi import guard, handoff, public_feed, register, registry, registry_import, same_input, station, window_controls
from rsi.schema import digest, file_hash, require


def _scope(book, x):
    """先用登记的身份筛选。相同只说明值得复查，不能代替对原件的逐行核验。"""
    run = book.records["execution"][x]
    d = book.records["design"][run["design"]]
    return d["dataset"], d["anchor"], d["span"], tuple(d["seeds"]), run["inputs"], run["environment"]


def _entry(path):
    """只排除在树返回之后才调用的网络函数体。入口改写、分支不明或另有引用时按整文件核对。"""
    module = ast.parse(path.read_bytes())
    entry = [f for f in module.body if isinstance(f, ast.FunctionDef) and f.name == "main"]
    branch = ast.parse('if "estimator" in payload: return _train_trees(args, panels, ledger, payload, started)').body[0]
    cuts = [i for f in entry for i, stmt in enumerate(f.body) if ast.dump(stmt) == ast.dump(branch)]
    if len(entry) != 1 or len(cuts) != 1:
        return file_hash(path)
    names = {"_prepare", "_open_data", "_fit_and_train"}
    # 同时保留函数签名、默认值、所有顶层语句和整个 main。只认主入口后半段的直接调用。
    refs = {n for n in ast.walk(module) if isinstance(n, ast.Name) and n.id in names}
    calls = {n.func for stmt in entry[0].body[cuts[0]+1:] for n in ast.walk(stmt)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names}
    if refs != calls or {n.id for n in calls} != names:
        return file_hash(path)
    for f in module.body:
        if isinstance(f, ast.FunctionDef) and f.name in names and not f.decorator_list:
            f.body = []
    return digest(ast.dump(module))


def _read(folder, repo, run, design):
    """核对原签收、清账、交付代码和当时的网格。不同网络不要求模型代码相同。"""
    ack = handoff._input(folder, "research-accepted.json")
    event = handoff._input(folder, "round-1.json")
    separate = design["role"] == "tree"
    with register.accepted_code(folder, repo) as code:
        result = station.inspect(folder, ack["budget_id"], tree_code=code if separate else None)
        require(result and result["status"] == "closed" and result["accepted"] == ack
                and result["study"] == design["study"] and result["evidence"] == run["evidence"] == digest(event["packet"])
                and public_feed.batch_number(folder) == run["batch"] and guard.code_digest(code) == ack["source"]
                and register._identity(result["provenance"]) == {k: run[k] for k in registry.IDENTITY},
                "03 §4.2：签收、清账、交付代码或执行身份不符")
        search = window_controls._search(code, [design["anchor"]])
        search["trials"] = len(search["grid"])*len(design["seeds"])
        # 这里只判断已清账的结果能否比较，不产生、替换或放宽执行端的工作量身份。
        files = sorted((code/"gbdt").rglob("*.py"))
        require(files, "04 §3：缺少强树实现")
        implementation = {p.relative_to(code).as_posix(): file_hash(p) for p in files}
        implementation["train.py"] = _entry(code/"train.py")
        tree = same_input.verify(code, event) if separate else None
    return event, search, implementation, tree


def _effect(pair, metric):
    return {k: pair["val_"+metric]["tree_delta"][k] for k in ("mean", "deltas")}


def _pair(candidate, original, control, src):
    """先重现原配对，再用原网格、原顺序和所有种子对齐新候选。不得逐种子换树。"""
    event, search, code, record = candidate
    old, _, _, previous = original
    donor, grid, tree_code, tree = control
    require(grid == donor["summary"]["proposal"]["classes"]["tree_search"],
            "04 §3：签收提交的搜索方案与实际网格不符")
    if code != tree_code or search != grid:
        return None, "训练入口、树实现或完整搜索网格不同"
    prior = same_input.compare(old, donor, tree) if tree else previous["same_input"]
    require(prior["network"] == previous["evidence"] == digest(old["packet"])
            and prior["control"] == src["basis"]["evidence"] == digest(donor["packet"])
            and src["control"]["arm"] == "tree-"+prior["selected"]
            and all(_effect(prior, k) == src[k] for k in ("auc", "ap")),
            "04 §3：原始强树配对无法复现")
    doc, source = record["study"], previous["study"]
    data, tune = doc["data"], doc["recipe"]["finetune"]
    goal, frozen = (e["summary"]["proposal"]["goal"] for e in (event, donor))
    require(goal["labels"] == "train" and not goal["test_queries"] and not goal["promoted"] and not event["promoted"]
            and not record.get("same_input") and record["evidence"] == digest(event["packet"]),
            "01 §8：只接受尚无强树的训练内回传")
    if not (event["budget_id"] == donor["budget_id"] and data == source["data"] and data["split"] == "train"
            and goal["task"] == registry.PRIMARY == prior["task"] and registry.PRIMARY in data["tasks"]
            and goal["seeds"] == doc["seeds"] == prior["seeds"] and data["anchors"] == [prior["anchor"]]
            and data["anchors"] == goal["train_ends"] and data["dataset"] == goal["dataset"]
            and all(goal[k] == frozen[k] for k in ("dataset", "transfer", "inputs_sha256", "evidence_sha256", "train_ends"))
            and record["provenance"]["env"] == previous["provenance"]["env"]
            and tune["val_fraction"] == search["fraction"]
            and tune.get("label_fraction", 1) == source["recipe"]["finetune"].get("label_fraction", 1) == 1):
        return None, "训练人群、输入范围、标签、种子或留出不同"
    arms = {g["arm"] for g in grid["grid"]}
    controls = [r for r in donor["packet"]["rows"] if r["arm"] in arms]
    require(len(controls) == grid["trials"] and {(r["arm"], r["seed"]) for r in controls}
            == {(a, s) for a in arms for s in prior["seeds"]}, "04 §3：原始强树网格缺臂或重复")
    pair = same_input._paired(record, event, prior["task"], prior["seeds"], prior["anchor"],
                              grid["grid"], controls, prior["control"])
    require(pair["selected"] == prior["selected"], "04 §3：复用不能改变原选树结果")
    return pair, None


def review(root, repo, *, apply=False):
    """默认只读。核验错误整次拒绝，不能通过调用参数挑选批次、臂或结果。"""
    book = registry.load(register.folder(root))
    runs, designs, comparisons = (book.records[k] for k in ("execution", "design", "comparison"))
    feed, items, _ = public_feed.gather(root)
    archives = register.tree_folders(root)

    @cache
    def read(x):
        run = runs[x]
        design = designs[run["design"]]
        if design["role"] == "tree":
            paths = [p for base in archives for p in base.iterdir()
                     if p.is_dir() and public_feed.batch_number(p) == run["batch"]]
            require(len(paths) == 1, "03 §1.1：独立强树归档缺失或不唯一")
            return _read(paths[0], repo, run, design)
        key = run["evidence"]
        require(key in items and key not in feed["excluded"], "03 §1.1：网络回传不可用")
        event, search, code, _ = _read(items[key]["folder"], repo, run, design)
        return event, search, code, items[key]["record"]

    trial = registry.Registry(book.rows)
    load = registry_import.Importer(trial, {}, at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    primary = {k: c for k, c in comparisons.items() if c["task"] == registry.PRIMARY
               and c["candidate"]["arm"] == "candidate-"+registry.PRIMARY}
    trees = {k: c for k, c in primary.items() if c["reference"] == "tree"}
    covered = {c["candidate"]["execution"] for c in trees.values()}
    matched, skipped = [], []
    for k, candidate in primary.items():
        x = candidate["candidate"]["execution"]
        if (x in covered or candidate["reference"] != "random_init"
                or candidate["basis"]["kind"] != "receipt" or not book.usable(k)):
            continue
        options = []
        reason = "没有同一输入、窗口、种子和环境的原始强树"
        for key, src in trees.items():
            y, z = (src[side]["execution"] for side in ("candidate", "control"))
            if src["basis"]["kind"] != "receipt" or not book.usable(key) or _scope(book, x) != _scope(book, y):
                continue
            origin = read(y)
            # 同图的树和原网络共用一份回传。独立树则必须重新验证它与原网络的研究绑定。
            donor = read(z) if y != z else (*origin[:3], None)
            pair, reason = _pair(read(x), origin, donor, src)
            if pair:
                options.append((key, z, pair))
        target = dict(design=runs[x]["design"], batch=runs[x]["batch"])
        if len(options) != 1:
            skipped.append(dict(target, reason="多个匹配来源，不自动选择" if options else reason))
            continue
        key, z, pair = options[0]
        effects = {k: _effect(pair, k) for k in ("auc", "ap")}
        load.add("comparison", reference="tree", task=registry.PRIMARY, attributable=True, **effects,
                 candidate=candidate["candidate"], control=trees[key]["control"],
                 basis=dict(kind="reuse", original=key, evidence=pair["control"]))
        covered.add(x)
        matched.append(dict(target, original=key, control_batch=runs[z]["batch"], **effects))
    if apply:
        register.commit(root, book, trial)
    return dict(applied=apply, matched=matched, skipped=skipped)
