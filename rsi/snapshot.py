"""04 §4、06 §0。给科研策略、经验库和算法空间留历史快照，供以后按时点定位、恢复和组合。

快照是一页索引，不复制仓库：已推送的内容记 Git 提交和分部摘要，研究记忆记链头。只有还没进主干的
改动才按内容摘要另存一份，避免分支删掉后找不回来。只读仓库，不派发、不签发，也不参与任何判定。

放在 rsi/ 的理由同 `rsi.workspace`：tools/ 计入交付源码摘要，改一行就会让冻结计划和既有回执失配。

    python3 -m rsi.snapshot doc/snapshots                     # 列出
    python3 -m rsi.snapshot doc/snapshots --verify            # 按提交重算每一页的摘要
    python3 -m rsi.snapshot doc/snapshots --strategy 2 --experience 5 --out <新目录>
"""
import argparse
from datetime import datetime, timedelta, timezone
from fnmatch import fnmatchcase
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

from rsi import station
from rsi.schema import Blocked, canonical, decode, digest, fields, plain, read, require, save
from tools.env_policy import READONLY_DIRS

SCHEMA = "research-snapshot-v1"
PARTS = ("strategy", "experience", "algorithms")
INTERVAL = timedelta(days=7)
#: 契约集所在的只读目录。这里只读它来归类和算摘要，恢复时写到调用方给的新目录。
CONTRACTS = READONLY_DIRS[0]
#: 分部规则按编号只增不改，旧快照永远按当时的规则复算。逐条匹配，先中先得，所以各部互不重叠。
LAYOUTS = {1: (
    ("strategy", "doc/research/mission.json"),
    ("strategy", "doc/algorithms/research.md"),
    ("strategy", "doc/algorithms/search.md"),
    ("strategy", "doc/algorithms/station.md"),
    ("algorithms", "doc/algorithms/*"),
    (None, "doc/snapshots/*"),      # 快照不收录自己，否则每存一页摘要就变一次
    (None, "doc/operations/*"),
    ("experience", "doc/*"),
    ("experience", "%s/*_lessons.md" % CONTRACTS),
    # 经验库的结构化索引虽是代码，内容是历史结论。留在策略里会让"旧策略 + 旧经验"的组合混入新经验。
    ("experience", "rsi/priors.py"),
    ("experience", "rsi/seed_history.py"),
    ("strategy", "%s/*" % CONTRACTS),
    ("strategy", "rsi/*"),
    ("strategy", "scheduler/*"),
    ("strategy", "orchestration/*"),
    ("strategy", "tools/research_agent.py"),
    ("strategy", "AGENTS.md"),
    ("strategy", "README.md"),
    ("strategy", "技术实现方案.md"),
    ("algorithms", "model/*"),
    ("algorithms", "recipes/*"),
    ("algorithms", "gbdt/*"),
    ("algorithms", "tools/algorithm*.py"),
)}
LAYOUT = max(LAYOUTS)


def git(code, *args, text=True):
    try:
        result = subprocess.run(["git", "-C", str(code), *args], capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    return result.stdout.decode().rstrip() if text else result.stdout


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def chain(folder, what):
    """读一条只追加的记录链。缺页、改写或断链即报错，不挑能读的部分续用。"""
    rows, previous = [], None
    folder = plain(folder)
    for n, path in enumerate(sorted(folder.glob("*.json")) if folder.exists() else [], 1):
        entry = read(plain(path))
        fields(entry, "body sha256")
        body = entry["body"]
        require(path.name == f"{n:08}.json" and entry["sha256"] == digest(body)
                and body["previous"] == previous, f"04 §4：{what}损坏或缺页")
        previous = entry["sha256"]
        rows.append(body)
    return rows


def append(folder, rows, body):
    """独占创建下一页。已有页不能覆盖，并发会话抢到同一页时报冲突。"""
    body = dict(body, previous=digest(rows[-1]) if rows else None)
    save(folder/f"{len(rows)+1:08}.json", dict(body=body, sha256=digest(body)))
    return body


def part_of(path, layout=LAYOUT):
    return next((part for part, pattern in LAYOUTS[layout] if fnmatchcase(path, pattern)), None)


def tree(code, commit):
    """该提交里每个文件的 Git 对象编号。"""
    raw = git(code, "ls-tree", "-r", "-z", commit, text=False)
    require(raw is not None, f"04 §4：本地没有提交 {commit}，先运行 git fetch origin {commit}")
    rows = (line.split(b"\t", 1) for line in raw.split(b"\0") if line)
    return {path.decode(): meta.split()[2].decode() for meta, path in rows if meta.split()[1] == b"blob"}


def blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def split(files, layout=LAYOUT):
    parts = {name: {} for name in PARTS}
    for path, oid in files.items():
        part = part_of(path, layout)
        if part:
            parts[part][path] = oid
    return parts


def summarize(files, layout=LAYOUT):
    return {name: dict(sha256=digest(items), files=len(items)) for name, items in split(files, layout).items()}


def installed(code):
    """已安装的版本没有 Git，只能从安装标记取提交号。之后在仓库里按这个提交恢复。"""
    marker = code/".installed.json"
    return read(marker).get("commit") if marker.is_file() else None


def published(code):
    """工作区所基于的、已在远端主干上的提交。没有远端时退回当前提交。"""
    head = git(code, "rev-parse", "HEAD")
    for ref in ("refs/remotes/origin/HEAD", "refs/remotes/origin/main"):
        base = git(code, "merge-base", "HEAD", ref)
        if base:
            return head, base
    return head, head


def local(code, base):
    """相对已推送提交的改动，含未提交和未跟踪的文件。返回 {路径: 内容或 None}，None 表示已删除。"""
    changed = [git(code, "diff", "--name-only", "--no-renames", "-z", base, text=False),
               git(code, "ls-files", "-o", "--exclude-standard", "-z", text=False)]
    # 列不出改动时不能当成没有改动，否则快照会指向错误的内容。
    require(None not in changed, "04 §4：无法列出工作区改动")
    result = {}
    for name in sorted({p.decode() for p in b"".join(changed).split(b"\0") if p}):
        if part_of(name):
            path = code/name
            require(not path.is_symlink(), f"04 §4：快照不收录链接 {name}")
            result[name] = path.read_bytes() if path.is_file() else None
    return result


def registered(load):
    """当时已登记的公开批次。旧提交没有登记表时如实记未知，不倒推。"""
    try:
        # rounds.json 从第四轮记起，前三轮在页面源码里固定登记。
        keys = ["pilot", "bridge", "grouping", *(p["key"] for p in load("doc/research/rounds.json"))]
        windows = load("doc/research/window-studies.json")
        keys += [s["key"] for s in windows["studies"]] if windows else []
    except (Blocked, KeyError, TypeError):
        return None
    return dict(count=len(keys), last=keys[-1], sha256=digest(keys))


def adopted(load):
    try:
        doc = load("recipes/next_transfer.json")
        return digest(doc["study"]) if doc else None
    except (Blocked, KeyError, TypeError):
        return None


def at_commit(code, commit):
    """按提交补录。提交里没有的东西（研究记忆、底层模型、运行环境）一律记未知。"""
    sha = git(code, "rev-parse", "--verify", commit+"^{commit}")
    require(sha, f"04 §4：找不到提交 {commit}")
    files = tree(code, sha)

    def load(path):
        # 登记表是数组，不能用只收对象的 schema.read。
        raw = git(code, "cat-file", "blob", files[path], text=False) if path in files else None
        return decode(raw) if raw else None

    formed = datetime.fromisoformat(git(code, "show", "-s", "--format=%cI", sha)).astimezone(timezone.utc)
    return dict(schema=SCHEMA, layout=LAYOUT, formed=formed.isoformat(timespec="seconds"), recorded=now(),
                head=sha, commit=sha, parts=summarize(files), overrides={}, study=adopted(load),
                registered=registered(load), memory=None, deliveries=None, agent=None, environment=None,
                unknown=["memory", "deliveries", "agent", "environment"])


def deliveries(archives):
    """各批投递的终局和已结清用量。没有回传的失败批次不进研究记忆，在这里留下，失败消耗才不会丢。

    只抄服务投递的字段。目录是否由服务只读投递，由调用方在 `cycle.restore` 里核过。
    """
    open_, totals = [], []
    for root in archives:
        for folder in sorted(p for p in plain(Path(root)).iterdir() if p.is_dir()):
            closings = [read(p) for p in sorted(folder.glob("closing-*.json"))]
            totals += [dict(batch=folder.name, totals=c["totals"]) for c in closings if "totals" in c]
            phase = station.phase(folder)
            if phase in ("closed", "await_closing"):
                continue    # 回传件由研究记忆逐份登记
            row = dict(batch=folder.name, state=phase or ("closed_without_result" if closings else "unsettled"))
            for name, key in (("research-accepted.json", "study"), ("research-stopped.json", "reason")):
                if (folder/name).exists():
                    row[key] = read(folder/name).get(key)
            open_.append(row)
    return dict(without_result=open_, settled=totals)


def frozen(memory):
    """恢复出来的历史研究记忆带一份冻结清单：当时登记的回执和其中已中止的批次。正常工作区没有它，返回 None。"""
    path = memory/"restored"/"receipts.json"
    if not path.exists():
        return None
    entry = read(path)
    fields(entry, "body sha256")
    require(entry["sha256"] == digest(entry["body"]), "04 §4：历史快照的冻结清单损坏")
    return entry["body"]


def current(code, memory, *, model=None, archives=(), study=None):
    """当前工作区的状态，以及须另存的未推送内容。"""
    head, base = published(code)
    require(head, "04 §4：代码目录不是 Git 检出，无法定位版本")
    changes = local(code, base)
    files = tree(code, base)
    files.update({path: blob(data) for path, data in changes.items() if data is not None})
    for path in (p for p, data in changes.items() if data is None):
        files.pop(path, None)

    def load(path):
        return decode((code/path).read_bytes()) if (code/path).is_file() else None

    pages = sorted(memory.glob("*.json")) if memory.exists() else []
    last = read(pages[-1]) if pages else None
    receipts = last["body"]["receipts"] if last else {}
    past = frozen(memory)
    # 中止通报可能在快照之后才投递。记下当时的状态，恢复时不再去看现在的目录。
    halted = past["halted"] if past else sorted(p for p in receipts if station.phase(Path(p)) == "stopped")
    body = dict(schema=SCHEMA, layout=LAYOUT, formed=now(), recorded=now(), head=head, commit=base,
                parts=summarize(files),
                overrides={path: None if data is None else blob(data) for path, data in changes.items()},
                study=study or adopted(load), registered=registered(load),
                memory=dict(sequence=len(pages), head=last and last["sha256"],
                            receipts=len(receipts), halted=halted),
                deliveries=deliveries(archives), agent=model,
                environment=dict(python=platform.python_version(), system=platform.platform()),
                unknown=[] if model else ["agent"])
    return body, {blob(data): data for data in changes.values() if data is not None}


def due(previous, body):
    """什么时候值得留一页：首次、策略变了、证据多了、换了底层模型、超过一周。"""
    if previous is None:
        return "baseline"
    if previous["parts"]["strategy"] != body["parts"]["strategy"]:
        return "strategy"
    # 在途批次会自己变，只有终局的失败才算新证据。
    failed = [[r for r in (p["deliveries"] or {}).get("without_result", [])
               if r["state"] in ("stopped", "closed_without_result")] for p in (previous, body)]
    receipts = [(p["memory"] or {}).get("receipts") for p in (previous, body)]
    if previous["registered"] != body["registered"] or failed[0] != failed[1] or receipts[0] != receipts[1]:
        return "evidence"
    if (previous["agent"] or {}).get("name") != (body["agent"] or {}).get("name"):
        return "model"
    if datetime.fromisoformat(body["formed"]) - datetime.fromisoformat(previous["formed"]) >= INTERVAL:
        return "periodic"
    return None


def keep(code, memory, *, model=None, archives=(), study=None):
    """研究流程在每轮结束和每次简报时调用。没有值得留的变化就不写。返回当前版本标识。

    只看简报不能凭空建出研究记忆，所以还没有记忆目录时只核对，基准由首轮研究留下。显式申报模型除外。"""
    store = plain(memory)/"snapshots"
    writable = plain(memory).exists() or bool(model)
    rows = chain(store, "科研快照")
    if model:
        model = dict(name=model, declared=now())
    elif rows:
        # 底层模型只认研究智能体自报。没有新的自报时沿用上一次，连同自报时间，不冒充本次核实过。
        model = rows[-1]["agent"]
    body, contents = current(code, plain(memory), model=model, archives=archives, study=study)
    why = due(rows[-1] if rows else None, body) if writable else None
    if why:
        for oid, data in contents.items():
            save(store/"objects"/oid, data)
        append(store, rows, dict(body, trigger=why))
    return dict(snapshot=len(rows)+bool(why), saved=why, head=body["head"], agent=model and model["name"],
                **{name: body["parts"][name]["sha256"] for name in PARTS})


def locate(rows, key):
    """按序号，或按"截至某时刻最近的一页"定位。时刻须带时区，否则可能差出几小时而混进后来的证据。"""
    if key.isdecimal():
        require(1 <= int(key) <= len(rows), f"04 §4：没有第 {key} 页快照")
        return int(key)
    moment = datetime.fromisoformat(key)
    require(moment.tzinfo is not None, "04 §4：时刻须带时区，例如 2026-12-24T00:00:00+08:00")
    found = [(datetime.fromisoformat(b["formed"]), n) for n, b in enumerate(rows, 1)
             if datetime.fromisoformat(b["formed"]) <= moment]
    require(found, f"04 §4：{key} 之前没有快照")
    return max(found)[1]


def contents(code, store, body):
    """重建一页快照的文件清单，并核对分部摘要。"""
    files = tree(code, body["commit"])
    for path, oid in body["overrides"].items():
        files.pop(path, None)
        if oid:
            files[path] = oid
    require(summarize(files, body["layout"]) == body["parts"], "04 §4：重建内容与快照摘要不符")
    return split(files, body["layout"])


def fetch(code, store, oid):
    path = store/"objects"/oid
    data = path.read_bytes() if path.exists() else git(code, "cat-file", "blob", oid, text=False)
    require(data is not None and blob(data) == oid, f"04 §4：快照内容 {oid} 缺失或被改写")
    return data


def restore(code, store, choice, out, *, memory=None):
    """把选定的各部恢复到新目录。策略与经验可以取自不同快照，凭据里写明各自能看到的最晚证据。"""
    rows = chain(store, "科研快照")
    require(choice and set(choice) <= set(PARTS), "04 §4：须指明恢复策略、经验或算法空间")
    out = plain(out)
    require(not out.exists(), "04 §4：恢复目标须是新目录，不覆盖任何现有内容")
    require(CONTRACTS not in out.parts, "00§7：契约目录只读，恢复目标不能放在里面")
    sources, plan = {}, {}
    for part, key in choice.items():
        n = locate(rows, key)
        body = rows[n-1]
        for path, oid in contents(code, store, body)[part].items():
            # 分部规则换代后，同一文件可能在两页里归属不同。宁可拒绝，也不挑一份。
            require(plan.setdefault(path, oid) == oid, f"04 §4：两页快照对 {path} 的归属冲突")
        sources[part] = dict(snapshot=n, sha256=digest(body), formed=body["formed"], commit=body["commit"],
                             part_sha256=body["parts"][part]["sha256"], unknown=body["unknown"])
    pages, past = [], None
    if "experience" in choice:
        state = rows[sources["experience"]["snapshot"]-1]["memory"]
        if state and state["sequence"]:
            require(memory is not None, "04 §4：这页快照含研究记忆，须用 --memory 指明原索引目录")
            pages = [plain(memory)/f"{n:08}.json" for n in range(1, state["sequence"]+1)]
            require(pages[-1].exists() and read(pages[-1])["sha256"] == state["head"],
                    "04 §4：研究记忆与快照记下的链头不符")
            # 只取到快照那一页，之后的记忆是当时看不到的。
            pages += [p for p in (plain(memory)/"trace"/page.name for page in pages) if p.exists()]
            # 记忆页里的回传目录还在接收新结果。冻结清单让 `cycle.restore` 只读当时登记的回执。
            # 早期快照没记中止状态，留作未知，不拿现在的状态顶替。
            past = dict(schema="research-restored-receipts-v1", snapshot=sources["experience"]["sha256"],
                        receipts=read(plain(memory)/f"{state['sequence']:08}.json")["body"]["receipts"],
                        halted=state.get("halted"))
    data = {path: fetch(code, store, oid) for path, oid in plan.items()}
    for path, value in data.items():
        save(out/"tree"/path, value)
    for page in pages:
        save(out/"memory"/page.relative_to(plain(memory)), page.read_bytes())
    if past:
        save(out/"memory"/"restored"/"receipts.json", dict(body=past, sha256=digest(past)))
    # 策略文本和代码里也会提到当时的结论，所以信息截止取各部里最晚的一个。
    record = dict(schema="research-restored-v1", sources=sources, files=len(data), memory_pages=len(pages),
                  information_cutoff=max((s["formed"] for s in sources.values()), key=datetime.fromisoformat))
    save(out/"restored.json", record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store", type=Path, help="快照目录：doc/snapshots，或研究记忆下的 snapshots")
    parser.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--verify", action="store_true")
    for part in PARTS:
        parser.add_argument("--"+part, help="快照序号，或带时区的时刻（取该时刻之前最近的一页）")
    parser.add_argument("--memory", type=Path, help="研究记忆目录，默认取快照目录的上一级")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    store = plain(args.store)
    choice = {part: getattr(args, part) for part in PARTS if getattr(args, part)}
    require(bool(choice) == bool(args.out), "04 §4：恢复须同时指明分部和 --out")
    if choice:
        memory = args.memory or (store.parent if store.name == "snapshots" else None)
        result = restore(plain(args.code), store, choice, args.out, memory=memory)
    else:
        rows = chain(store, "科研快照")
        if args.verify:
            for body in rows:
                for files in contents(plain(args.code), store, body).values():
                    for path, oid in files.items():
                        if path in body["overrides"]:
                            fetch(plain(args.code), store, oid)
        result = dict(verified=args.verify, snapshots=[
            dict(snapshot=n, **{k: b[k] for k in ("formed", "trigger", "commit", "unknown")},
                 **{k: b["parts"][k]["sha256"][:12] for k in PARTS}) for n, b in enumerate(rows, 1)])
    print(json.dumps(result, ensure_ascii=False, indent=1) if sys.stdout.isatty() else canonical(result).decode())


if __name__ == "__main__":
    main()
