# 站点连续研究操作指南

这条路径用于契约 1.9 已接入的公开训练投影和设备预算。科研宿主不持有签发、计量或执行凭据。每次调用只处理一次状态变化。正式评测、锁定、晋级保持独立。

## 接入前

1. 使用同一个预算编号和站点原有的单写计量目录。先核实当前在途图。运行中不切换代码、配方或凭据，不重建账本。由部署端按现行流程接收主干发布，核验外网代码安装、配套环境、独立计划包、各节点验收和独占租约。
2. 代码包、计划包、知识库各自独立。下文 `code` 为交付安装根，`planner` 只含只读的 `rsi/*.py`，`knowledge` 是同一受审版本的 `doc/research`，`trust` 是独立发布副本。知识摘要由部署端在受审源上运行下列命令生成并固定。缺文件时恢复原版本，不能从当前可写目录随用随签。宿主也须按既有部署规则验证计划模块的摘要和只读权限。
3. `archive` 是独立执行端只读投递的专用根。每个直接子目录只挂一批的 inbox，使用已有独立账号投递机制，禁止宿主写入和硬链接。起点为最后一批完整的 `round-1.json` 与对应的 `closing-<摘要>.json`。后继批还须有 `research-accepted.json`。不要把投影、通用反馈目录、旧主机的分析报告或手工拼装的 JSON 放在这里。给已有站点补接时由原执行服务验签后投递原件，不能改写旧批或靠复跑恢复证据。
4. 研究索引 `memory` 由同一宿主追加。每次启动使用新的 `out`。有缺陷处置时，在所有调用中传入同一份持续追加的 `--journal`。研究索引不能覆盖归档，也不能证明历史没有被整体回滚。

```bash
python3 -B -c 'from pathlib import Path
from tools.research_agent import knowledge_hash
print(knowledge_hash(Path("doc/research").resolve()))'
```

## 先冻结可选图

开发分支按当前计划和注册表预编可能的条件分支。输入 `study` 为研究本体，输出目录位于仓库外。可一次采纳多份完整配方。候选数受可用因素限制，输出的路径没有假定任何一次实验的胜负。

```bash
python3 -m tools.research_agent --code "$code" --study "$study" --prepare 3 --out "$work/proposals"
```

将经检查的 `research_<研究摘要>.json` 与本次采用的实现放入同一个版本的 `recipes/`。实现变化须重新编译，不能在运行目录增补配方。当前预编样例基于三任务学习率复验计划，依次考察数值编码、未来状态预测目标和主干，分别有 36、27、36 个训练节点，每个节点配一次独立推理。三份样例只给出可选项。若实测要求转向其他基点、出现新的诊断需求或证据不足，宿主会按本次结果重新决定。

## 事件触发的宿主

部署端收到完整投递或版本更新后，从配套解释器启动独立宿主。以下变量均由部署配置给出，路径用绝对规范路径。复核处置文件 `journal` 在没有处置时可用 `{"events":[]}`。每次调用先读当前来件，绝不消费上次残留的请求文件。

```bash
run_research_host() {
  "$python" -IB -c 'import runpy, sys
sys.path[:0] = sys.argv[1:3]
sys.argv = sys.argv[3:]
runpy.run_module("tools.research_agent", run_name="__main__")' \
    "$code" "$planner" research_agent --code "$code" --trust "$trust" \
    --knowledge "$knowledge" --knowledge-sha256 "$knowledge_sha256" \
    --series "$budget_id" --archive "$archive" --memory "$memory" \
    --journal "$journal" --out "$out" "$@"
}
run_research_host --drive
```

每次只允许一个宿主处理该账本。仅在返回成功且标准输出恰好为一份规范请求时，将原始字节交给独立部署服务。无输出时查看该次的 `station.json` 或 `handoff.json`。需要分开复核时，第一次省略 `--drive`，再用新输出目录和 `--submit "$offer"` 复读原件与处置。旧草案不具备授权能力。登记前发现缺陷，投递更新后的处置记录并废弃原待发请求。已签发任务按原服务中止与核账流程处理。

| 状态 | 后续处理 |
| --- | --- |
| await_feedback | 等待独立执行端投递起始批 |
| await_adoption | 选中方案尚未随当前安装交付。保存提案，走原采纳流程。禁止临时修改安装 |
| await_acceptance | 提案已匹配已安装配方。独立端仍须核验、冻结、登记、签名派单 |
| accepted | 已核对签收，等待本批完整回传。无须再发图 |
| await_closing | 已回传，等同一执行代清账 |
| stopped、withdrawn、hold、stop | 中断、证据隔离或预登记停止。依据处置和原始账本排查，禁止自行重启 |
| needs_hypothesis | 没有可用方向，结合反例提出新问题 |
| closed | 本图已清账。检查回传与预登记，再决定下一题 |

### 独立部署服务

沿用现有受保护的 site 配置。其中 `series_id`、`closing` 必须来自同一预算的最后清账，`previous_inbox` 由部署端指定为该批受保护只读来件。训练范围仍用原公开训练路线。节点来自现有本机发现，不从宿主请求取得。以下命令在部署服务的独立身份下运行，标准输入只接收上述新请求。禁止研究宿主代为运行。命令输出为站点配置，必须走原来的系统只读投递、intake、签发、mandate、campaign 和 dispatch。不能直接把输出当作授权。

```bash
"$python" -IB -c 'import sys
sys.path.insert(0, sys.argv.pop(1))
from launcher.device_pool import main
raise SystemExit(main())' "$code" --site "$site" --nodes "${nodes[@]}" --follow
```

现有部署任务收到请求后调用以上入口。部署端核对原图、清账、原判据及选中配方，按实际任务图派生训练和推理数。计量端继续检查完整历史、重复工作量、授权代次和未结预留。重复通知可重新核对相同请求，不得重复签发或重复登记。服务拒收时查本次错误和独立账本，宿主不会把缺签收当作成功。仍在等待或出现技术故障时不自动分配下一批。

## 连续三次验收

更换 `out` 后运行 `run_research_host --audit`。验收窗口从一批已清账的完整原件开始，随后至少三批均须有独立签收、实际训练和推理、可复算回传及零在途清账。核对预算编号、前批清账摘要、父研究和反馈、接收研究、交付提交、首单、图和工作量、逐批累计训练数与卡时、零查询。短链、缺页、投影、重复或仍在途均不能通过。保留每次宿主输出和服务签名原件，独立审计时对照计量目录。宿主依赖部署身份与只读投递，不能替代独立验签。

[同账本测试](../../tests/test_research_station.py)使用合成数据和模拟设备、训练读数与安装身份。[CPU 实跑](../../tests/test_research_cycle.py)覆盖模型、快照、签名和推理。两者仅为开发证据。本改动尚未在正式站点完成采纳、部署、昇腾验收或连续三批真实训练。真实结果只用于训练内研究，不能据此晋级。
