"""00 §5.2。只在隔离开发检出运行。适配器由开发账号显式配置，票据不得指定程序或路径。"""
import argparse
import subprocess
import time
from pathlib import Path

from rsi import development, guard
from rsi.schema import canonical, decode, digest, plain, read, require, save


def consume(inbox, work, adapter, code):
    """开发机单消费者。独立领取目录避免重复启动，失败保留现场，不隐式重跑。"""
    guard.disjoint(inbox, work, code)
    require(inbox.is_dir() and adapter.is_file() and not adapter.is_relative_to(inbox),
            "00 §5.2：开发收件目录或受控适配器不符")
    for path in sorted(inbox.glob("*.json")):
        ticket = read(path)
        body = ticket["body"]
        key = digest(body)
        require(ticket["sha256"] == key and path.name == key+".json"
                and body["schema"] == "research-development-v2" and body["execution_authorized"] is False,
                "00 §5.2：开发任务身份不符")
        target = work/key
        if (target/"ready.json").exists():
            continue
        require(not target.exists(), "00 §5.2：存在未完成的开发任务，须保留现场排查")
        target.mkdir(parents=True,exist_ok=False)
        save(target/"task.json",ticket)
        # 适配器在开发分支实现或复用算法。仅从标准输入取研究内容，以完整研究 JSON 返回。
        process = subprocess.run([str(adapter)], cwd=code, input=canonical(ticket), stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, check=False)
        require(process.returncode == 0, "00 §5.2：开发适配器未成功完成")
        study = decode(process.stdout)
        save(target/"study.json",study)
        development.build(code,ticket,study,target/"recipes")
        save(target/"ready.json",dict(ticket=key,recipient=digest(study),source=guard.code_digest(code),
                                      status="await_adoption",execution_authorized=False))
        # 一个开发检出只处理一个变更。采纳或另建干净检出后方可处理下一件。
        return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inbox","work","adapter"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--wait",action="store_true",help="等待下一份新交接，编译完成即退出")
    args = parser.parse_args()
    while True:
        key = consume(plain(args.inbox),plain(args.work),plain(args.adapter),guard.SOURCE)
        if key or not args.wait:
            return
        time.sleep(5)


if __name__ == "__main__":
    main()
