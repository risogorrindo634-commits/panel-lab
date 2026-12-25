# M9 资源池 v2

资源池使用 v2 调度。按用途冻结的公开训练自动使用已接入主机的空闲卡。旧限额流程仍校验明确的总量和期限。原单轮和 v1 任务按[原版本手册](https://github.com/risogorrindo634-commits/panel-lab/blob/4ff3850/M9-SERVICE.md)在原安装上结算，不能共用余额。研究授权和发布见[治理说明](../../GOVERNANCE.md)。

## 输入和权限

[离线安装](../../DEPLOY.md)后，部署系统固定身份、绝对路径、只读挂载和启动参数。运行端均非特权、断网，密钥至少 32 字节且权限 0600。服务身份可禁止登录，同一职责跨节点复用。只在调度主机运行独立评测。

| 身份 | 可见材料与职责 |
| --- | --- |
| 准备 | [数据方](M9-DATA.md)交付的三个目录。自动冻结，输出批次计划与冻结摘要，无密钥 |
| 签发 | 只读系统配置、准备结果和签发密钥，旧流程另读独立复核摘要。签发并读回验签，不能访问评测数据 |
| 执行 | 调度、CPU 和卡位共用回执密钥与签名账本。快照只开放视图、清单和覆盖摘要，隐藏完整面板、标签库及原始数据 |
| 评测 | 只读快照及独立标签库，不挂执行账本或任何密钥。按 Linux 对端 UID 接收六份只读预测，复验后调用唯一评测器 |

训练沙箱只挂载获批运行库、代码、对应的投影和必要权重。禁止挂载服务套接字、账本、密钥或完整面板。目标机须实测 bubblewrap 隔离、断网、可见设备、金丝雀和复现。CPU 演练不能替代现场验收。

## 自动使用空闲设备

全部已接入且有权使用的公开数据集与窗口按用途自动纳入。[训练选窗](M9-WINDOWS.md)说明新登记的输入和原五窗的区别。两条路径均采用 [00 §5.3](../../contracts/00_constitution.md#53-全部数据集与窗口的外网自动执行)。接入机器后自动使用空闲卡。用户可以直接在对话里说明机器或排除某些卡，无需填写设备、预算、轮数、训练次数或截止日，也无需手动发布、逐版采纳或等待签字。仅供训练内研究，禁止接入测试、锁定或晋级流程。

系统自动生成 `m9-intake-devices-v1`。下面的字段都是服务间接口。

- 站点提供安装和输出路径、训练投影和拒读探针、计划与执行密钥的摘要、运行参数，以及发布服务核验的主干完整提交。各机报告本机物理卡号，部署端按卡号交错排队。真正用卡前还要核验验收结果、独占租约和设备空闲。
- `series_id` 标识研究账本。首次 `closing` 为 `null`，下一批由部署端投递上批清账原件，保留同一编号和控制目录。各批的 `state` 使用不同父路径，目录名为账本编号。各批使用新 `work` 与 `inbox`，同批恢复沿用原件。
- `template` 中的 `training_only` 取新入口 `pwm-public-v1` 或原五窗 `pwm-yambda-v1`。签发前，新入口转成包含数据集、任务、锚点、覆盖摘要和有序视图摘要的完整对象。另有 `round_id`、`memory_bytes` 和 `site`。每台设备的租约有实际到期时间。按本批任务数和单项时限推导的 `max_card_hours` 只供任务图兼容，不限制下一批。
- 部署服务计算 `release`，绑定提交、安装、本批训练目录、主对照和本批计划。准备端复算，签发端只读取部署端和准备端材料。执行端按签名原件重建任务图。旧签名和旧采纳记录不转换。
- 任务图完成后以 `space_exhausted` 结清。下一项假设登记后自动接续，设备数可以改变。登记时按模型与训练实现的语法树、去名配方及种子核对所有前批。版本、文档、排版、实验名、卡数和顺序的变化不能单独触发再训练。

## 限额计划

从已复核提交提取只读计划副本 `git archive "$REVIEWED_COMMIT" 'rsi/*.py' | tar -x -C "$PLANNER"`。准备计划 `SPEC` 和独立审核结果 `REVIEW` 由系统只读投递，文件和祖先归 UID 0 且组与其他人不可写。字段以 [intake](../../launcher/intake.py) 和 [campaign](../../launcher/campaign.py) 为准。

| SPEC 字段 | 取值 |
| --- | --- |
| schema_version | `m9-intake-v2` |
| source | `{"export":"/mnt/batch/export","truth":"/mnt/batch/truth","vault":"/mnt/batch/vault"}`，替换为实际路径 |
| anchors | 按第 11、13、15、17、19、23、27 周排列的锚点名 |
| paths | code、planner、trust、state、inbox、work。state 以 budget_id 命名，执行端独占写入，0700。inbox 由执行端写、宿主只读，work 为空且只读 |
| planner_sha256、key_sha256 | 计划副本相对文件名到文件摘要映射的规范 JSON 摘要、回执密钥字节摘要 |
| template | round_id、max_card_hours、expires（UTC 秒）、memory_bytes、site。site 含 runtime、bwrap、bwrap_sha256、dev、proc、env、seconds |
| budget | budget_id、rounds、trials、card_hours、cards、prior_rounds、prior_trials、prior_card_hours、prior_queries、goal_sha256、classes_sha256。按授权和累计账目填写 |
| workers | 每项含 host、slot、acceptance、lease。第一项是调度主机 CPU，slot 为 `"cpu"`、lease 为 null。每机最多一个 CPU，另有至少一个物理卡位，证明及租约路径各自独立 |

## 只用训练窗的监督研究

[个人水平和波动对照](../pwm/rhythm.md)沿用 v2 的专用范围。旧批次使用各自冻结的发布版本和回执。普通跨期研究保持原有七窗流程，两者的签批、登记、输出及账本不得互换。

1. 在 `template` 中显式指定 `"training_only": "pwm-yambda-v1"`。只列五个训练锚点，依次截至 11、13、15、17、19 周。准备端只读已复核的训练投影、覆盖证据和清单。交付清单可沿用七窗的公开摘要，但后两窗不开放，禁止读取其视图。仍填实际 `truth` 和 `vault` 的拒读检查路径，核对来源、权限与真实目录身份，不能以空目录代替。准备、签发、执行账号均不可读或遍历。快照只冻结五个训练视图，`truth_sha256` 必须为空对象。
2. 运行 `python3 -B -m experiments.pwm.pilot --recipes "$PWD/recipes"` 复算提案。服务核对目标、全部配方与历史消耗。旧限额草案可同时省略 `goal_sha256` 和 `classes_sha256`，准备端按已核验计划自动填入两项。只提供一项或提供错误值会拒绝。签发绑定完整草案，[执行端](../../launcher/pwm_training.py)再按签批复算，不再把种子、模型数量和配方摘要抄进启动器。当前提案为 8 组 × 3 种子，共 24 次训练。以往版本的登记仅适用于原计划。使用 `--initial` 复算首轮 21 次，使用 `--bridge` 复算第二轮 27 次，使用 `--grouping` 复算第三轮 15 次。每项单卡、超时不超过 7,200 秒。每项按时限加一秒预留。只在有限额时核对剩余卡时。授权不从配置、日志或已结束研究推导。跨版本结转保留原预算编号和历史。使用 `--windows` 复算第 4 轮 24 次。使用 `--grid` 复算第 5 轮 18 次。使用 `--history` 复算第 6 轮 24 次。使用 `--memory` 复算第 7 轮 24 次。使用 `--match` 复算第 8 轮 24 次。使用 `--pool` 复算第 9 轮 24 次。使用 `--axis` 复算第 10 轮 24 次。使用 `--volume` 复算第 11 轮 24 次。使用 `--paths` 复算第 12 轮 24 次。使用 `--contrast` 复算第 13 轮 24 次。使用 `--refine` 复算第 14 轮 24 次。使用 `--weekpair` 复算[第 15 轮起的总量与周变化对照](../pwm/weekpair.md)。复算旧配方不会改动当前登记。新设计在服务重新校验版本、范围、登记和设备后方可执行。
3. 五窗训练经自动准备、签发、登记、租约、验收和调度。只启动 `run_m9_worker --schedule` 与逐卡的 `run_m9_worker --slot "$SLOT"`。CPU 负责调度，不能领取训练。禁止启动评测服务或指定评测参数。真实交付、系统配置或目标机验收不符时拒绝执行。
4. 核对单写调度机、共享盘的原子硬链接与替换。不同主机同时追加一个文件时，本机锁不能保证安全。每项使用独立的 `registry/<fingerprint>/trials.jsonl` 和 `recipes/<fingerprint>.json`。按同一预算的签名账本核对所有分支及失败尝试。恢复时保留未结算、取消和拒绝记录。故障不得按未启动处理。
5. 单轮容得下时一次排完。分轮时按模型整组安排配对种子，调度端在同一授权内自动登记和接续，重启沿用原账。每份 `round-<序号>.json` 只回传本轮的 `m9-pwm-pilot-feedback-v1`。跨轮核对同种子读序、训练人群、末轮诊断、成本和谱系。穷尽清单即停，不依成绩追加任务、登记正式结论或晋级。任何判定仍须另走既有唯一评测器。回退时停止新派发，保留已登记和在途账目，禁止用旧程序继续同一新图。

## 自动冻结、签批与启动

由监督进程在对应身份下运行各命令。以下简写只接受部署方固定的入口和参数。`WAIT` 是等待缺失材料的秒数。坏件立即拒绝。准备端和签发端分别独占新建的 DELIVERY 与 ISSUED，父目录不可写，受限读组可用 2750，发布文件为 0440。

```bash
run_m9_service() {
  "$PYTHON" -IB -c 'import sys, importlib; sys.path.insert(0,sys.argv.pop(1)); sys.exit(importlib.import_module("launcher."+sys.argv.pop(1)).main())' "$CODE" "$@"
}

# 设备训练。各节点先向部署端报告，部署端只读投递 NODE 和 SPEC。
run_m9_service device_pool
run_m9_service device_pool --site "$SITE" --nodes "${NODES[@]}"
run_m9_service intake --spec "$SPEC" --out "$DELIVERY" --wait-seconds "$WAIT"
run_m9_service intake --draft "$DELIVERY/prepared.json" --spec "$SPEC" \
  --authority "$ISSUER_KEY" --out "$ISSUED" --wait-seconds "$WAIT"
```

部署端捕获前两条的标准输出，按服务身份只读投递。站点已有的 `source paths planner_sha256 key_sha256 template series_id closing` 加上主干 `commit` 和验收目录 `evidence` 构成 SITE。准备和签发使用同一 SPEC。签发身份不加载计划。卡位离线不阻塞其他卡工作。只有下方旧限额或普通跨期路径需要 REVIEW。

```bash
run_m9_service intake --spec "$SPEC" --review "$REVIEW" --out "$DELIVERY" --wait-seconds "$WAIT"
run_m9_service intake --draft "$DELIVERY/reviewed.json" --review "$REVIEW" \
  --authority "$ISSUER_KEY" --out "$ISSUED" --wait-seconds "$WAIT"
```

准备端发布 `freeze.json` 和 `draft.json`。常规流程由独立审计任务核对来源、对应范围的窗口、授权和摘要后投递 REVIEW，内容为草案规范 JSON 字节（不含末尾 LF）的 SHA-256 小写十六进制加 LF。禁止自动回填起草端自报的摘要。卡位离线不阻塞签发。

签发成功后，部署端核对签发结果，将审批原件的系统只读副本作为 VERIFIED_COPY，按预算编号登记，公开设备训练按数据集区分当前批。控制目录只有系统端可写，所有节点读取一致的历史与 `active`。同版恢复无需重新登记。

```bash
python3 -m tools.mandate --directory "$BUDGET_DIR" --approval "$VERIFIED_COPY"
```

### 同一设备账本并行训练（00 §5.3、03 §4.2）

只有公开训练且无评测、无查询时适用。原数据集继续用 `active` 和原编号，不停机、不迁移。新数据集沿用原 `series_id`、调度主机和设备范围，单独冻结视图、验收、签发，首次 `closing=null`，只累计自身新增消耗。每批使用独立的 state、work 和 inbox，state 末级仍是账本编号。部署端使用已验签的当前主登记和新批原件，在所有节点先预写同一事件，核对一致后再切换。登记操作串行，训练可以并行。

```bash
python3 -m tools.mandate --directory "$BUDGET_DIR" --approval "$NEW_COPY" --alongside "$PRIMARY_COPY" --stage
# 全部节点预写成功后在各节点执行
python3 -m tools.mandate --directory "$BUDGET_DIR" --approval "$NEW_COPY" --alongside "$PRIMARY_COPY"
```

调度器和工作端的 `--authority` 指向 `$BUDGET_DIR/active.<数据集标识>`，取值以签发范围为准。随后该数据集只使用自己的 `--closing`，不再传 `--alongside`。中断恢复须重放同一预写事件，不得删除索引、锁或历史。每台宿主机共用同一控制目录、卡位锁和设备租约，包含旧版工作进程的宿主机须保留原有跨版本物理卡互斥。CPU 调度进程按数据集区分，禁止跨批复用输出目录。

调度端调用 `launcher.dispatch.joint_usage(directory, contexts)`，传入同一登记目录和按数据集标识索引的全部已核验调度上下文。按各链最新签名账本汇总，主链历史只计一次，次数含已派发未结算的训练，卡时按已结算和在途预留分列。缺链、验签失败、快照变化时不得报告总计。汇总不能用于结转。回滚时停止新增派发，逐链排空并保留原版结算能力，禁止以不识别索引的旧工具继续写并行账本。

下列评测和 CPU 工作进程命令只用于普通跨期研究。评测套接字放在按预算编号固定的持久目录，评测账号独占写入，组仅允许执行账号连接。评测端在同目录按问题写入 `query-*.json` 独立计数，重启、换机或升级须保留，重复查询拒绝执行。调度端和评测端共用原审批摘要。各执行进程按所在节点选用一条命令，现场单独预检可追加 `--preflight`。

```bash
approval="$ISSUED/approval.json"
active="$BUDGET_DIR/active"
run_m9_service judge --approval "$approval" --authority "$active" --issuer-uid "$ISSUER_UID" \
  --exec-uid "$EXEC_UID" --eval-socket "$EVAL_SOCKET" --wait-seconds "$WAIT"

run_m9_worker() {
  run_m9_service service --approval "$approval" --authority "$active" --issuer-uid "$ISSUER_UID" \
    --key "$RECORD_KEY" --wait-seconds "$WAIT" "$@"
}
run_m9_worker --schedule --eval-uid "$EVAL_UID" --eval-socket "$EVAL_SOCKET"
run_m9_worker --cpu
run_m9_worker --slot "$SLOT"
```

## 运行与恢复

- 调度主机单写。各节点同路径、时钟同步，共享盘需支持跨机一致读、排他硬链接、原子改名和目录 fsync。验收证明由系统端按 [station](../../launcher/campaign.py) 投递规范 JSON 加 LF，绑定主机、设备、安装和配置。改变这些条件时重新验收。
- CPU 不要租约。卡位由设备管理方核对独占、进程和利用率，运行 `python3 -IB tools/slot_check.py --proc "$PROC" --slot "$SLOT"` 验证映射。租约含 host、slot、exclusive=true、mapping_checked=true、expires 和 authorization_sha256，有效期覆盖任务。卡忙自动退避，不抢占。启动状态不明时保留预留，不自动重发。
- 查看 `inbox/round-N.json`。跨轮用 summary 和签名账本核账，不能累加重复引用的树任务。异常时保留原件，同版按原命令和有效授权恢复。断链、缺失或不确定的执行结果须先独立核账。
- 跨版本先停旧服务，在原调度机用 `--close` 清账。独立部署端核对签名、快照、零未决和累计用量，将原件通过 `tools.mandate --closing "$CLOSING"` 结转。跨机先全部加 `--stage` 预写，摘要一致后去掉该参数，先工作端后调度端提交。失联或不一致则停止切换。


### 只结转已核实的训练故障

00§5.2–5.3、03§4.2。新版本的调度端在停发、排空后自动调用核账入口。调度端返回仍为失败，另附独立结转件。`--close` 也能幂等补投。正常完成继续走原来的清账路径。仅当公开数据的设备批次因训练非零退出而停发、原调度端已经退出且所有在途任务均已结算，独立执行服务才能使用 `launcher/reconcile.py`。该入口无权签发、训练、查询评测、重试或对失败批次作算法判定。已取消的派发必须有签名取消决定且没有结果，未派发项不计费。缺件、未决、评测中断、账目不符或仍有前滚意图都保持停发。

对于已停发的旧版本，部署端从正式只读安装选择维护文件和配套可信目录。先按 00§5.1 核验维护安装及该文件，再由原调度机的执行账号在既有隔离环境运行。用原解释器、原代码目录、原签发材料、原计划副本和原账，不在旧安装内复制文件。下列变量均由部署服务提供，不能来自研究请求。维护文件通过独立的绝对路径运行，导入仍限定在原安装。新旧安装分别进行正式核对，必须使用同一环境锁。

```bash
"$PYTHON" -IB -c 'import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_path(sys.argv.pop(1),run_name="__main__")' \
  "$ORIGINAL_CODE" "$MAINTENANCE_CODE/launcher/reconcile.py" \
  --trust-root "$MAINTENANCE_TRUST" --approval "$APPROVAL" --authority "$AUTHORITY" \
  --issuer-uid "$ISSUER_UID" --key "$EXECUTOR_KEY" --publish
```

省略 `--publish` 只核验，无清账件。部署端可自动完成核验和投递，无额外人工确认。入口复用原图重建、独占锁、签名账本链和现行登记，逐笔对照派单、启动、返回、读取回执和结算。成功与失败消耗均保留，未完成批次计一轮。正常结转与故障结转共用 `closing-*.json` 格式，快照摘要仍指向原始失败账本。重复投递只接受相同内容。独立部署端核对签名、快照与累计项后按前节交接，原图继续被跨代查重拒绝。

RSI 保留技术失败事件，终止该研究图，后续另一个研究问题必须有自己的输入、登记、签发和验收。清账材料不替代研究反馈或候选成绩。回退时停止使用维护入口，保留已投递材料和累计量，不覆盖旧包、旧账或回执。
