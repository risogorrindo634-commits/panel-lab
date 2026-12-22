# M9 启动与验收

本地验证任选下面一种演练。有正式安装和研究授权时直接看[多轮执行](#自动使用空闲设备)。本地演练只用合成数据，结果不能登记或晋级。

## 无训练空跑

在仓库根目录用 CPU 环境检查提议、计划冻结、双期判定和回传。新建目录放在仓库外。

```bash
base="$(mktemp -d)"
python3 -m rsi.cli rehearse --base "$(cd "$base" && pwd -P)"
```

查看 `preview.json` 和 `returns/fixture/`。这里用固定算例检查评测器，候选尚未训练，`proposal_evaluated=false`。

## 开发机首次演练

需要验证训练、推理和复现时，在干净检出中运行以下命令。

```bash
base="$(mktemp -d)"
python3 -m rsi.cli drill --base "$(cd "$base" && pwd -P)"
```

默认跑两步，共 12 次试验训练、24 次无标签推理、4 次逐期比较和 2 份草稿。自检单独记录。完成后查看输出中的看板路径，待结算应为零。

[原生算法搜索](doc/algorithms/search.md)用 `drill --route native --steps 2` 检查 NEXT 两轮反馈，用 `drill --route native-matched --steps 1` 检查预训练与随机初始化配对。两次传入不同的全新 `--base`。新配方不自动获得下节的正式执行权限。

另有独立的 [用户状态演化模型（PWM）监督路线](doc/pwm/README.md)，用 `drill --route pwm` 明确指定。提议先比较整体方案，再依据两期反馈选择一种匹配消融。执行范围、预算和可登记性与普通合成演练相同。[Yambda 训练内对照](doc/pwm/pilot.md)单独描述真实数据候选，合成演练无法启动这些任务。

## 新任务排队前的零训练上界探针

`churn` 与 `drop_50` 之外的任务，排队前须有一份过噪声地板的探针报告（04 §4、06 §1#1），否则 `plan`、`round` 拒绝排队并指明缺哪一条。探针不训练任何模型，只把细档标签列当打分列，在训练内留出上对主任务打分，再减同批强树基线。

```bash
python3 -m tools.ceiling_probe --panel <面板> --task <任务> --source partial_07 --baseline <强树训练产物> --out <独立目录>
```

```bash
python3 -m rsi.cli round --dry-run --probe <独立目录>/ceiling-<任务>-partial_07.json ...
```

`--baseline` 按方案和种子重复给出，留出人群、任务和面板须与探针一致。`--source` 有两种：`ratio` 是四周细档 `ratio_*`，与 `drop_50` 同一个观察窗口，上界几乎等于看答案，报告会记 `source_covers_label_window=true`；`partial_07` 只看首周，是标签窗口的真前缀。面板没有对应细档列时报告“该域暂不支持细档探针”，这样的报告过不了闸门。产物 `registrable=false`，不进基准页或研究记忆。

## 提案前的最小可检测效应

从已核验回传估计当前种子数下分得出的最小差值。回传目录里须是完整的 `round-1.json`。

```bash
python3 -m tools.power --code . --returns <回传目录> --seeds 3 --rule all_seeds --out <工作目录>/mde.json
```

`python3 -m rsi.cli plan`（或 `round`）加 `--mde <工作目录>/mde.json --expected-effect <预期差值>` 后，预期低于 MDE 的提案在冻结前被拒。
这是提案准入，不改变评测判定。两项都不给时行为与原来相同。

## 核对研究状态（接续先看工作区简报）

新会话接续按 [AGENTS.md 第九节](AGENTS.md)先跑 `python3 -m rsi.workspace runs/research`，
那份简报回答「上个会话做到哪一步」。下面这条命令做的是另一件事——**对账**：
链、公开快照和开发账本三者对不对得上，不符就停。

```bash
python3 -m tools.research_state --code . --memory <处置链目录> --publication <公开快照.json> --archive <归档根目录> --record <重启记录目录> --out <工作目录>/state.json
```

缺页、跳号、摘要不符，或公开快照最新一批不在处置链里时退出码为 2，报错写明位置。只读，不写回处置链，不调用执行端。
现在的公开页只载五窗研究批次，不含 NEXT 处置链的回传，后者不要带 `--publication`。
处置链只丢了最后几页时链本身仍然自洽，这条命令发现不了。

## 研究产出与记忆有效性的六个数

```bash
python3 -m tools.research_productivity --code . --ledger <账本目录> --returns <回传目录> --restarts <重启记录目录> --out <工作目录>/productivity.json
```

重复实验率、复验命中率、采用影响率、重启恢复率、每卡时可判定结论数、证据不足率。口径和读法见
[`rsi/productivity.py`](rsi/productivity.py) 的模块说明。**只报告，不决策**：这六个数不接派发、
判定、停发和晋级，测试里有一条扫描守着。缺项按缺项报告，分母为零给 `null`，不外推。
账本有在途预留时整份报告标 `provisional`，此时的产出率只是下界。

## 自动使用空闲设备

项目已经接入的机器由[部署服务](doc/operations/M9-SERVICE.md#自动使用空闲设备)自动发现卡位、验空和调度。对话中给出机器或说明限制即可。研究者无需审批设备、发布版本、填写累计卡时、训练次数、轮数、并发数或有效期。训练步数和单次安全上限保持原值。

[00 §4、§5.3](contracts/00_constitution.md#53-全部数据集与窗口的外网自动执行) 自动覆盖项目已接入且有权使用的全部公开数据集和窗口。按任务和时间边界分别冻结。新增数据集、不同窗口数量或不同周次无需再改契约。训练、评测与锁定视图相互隔离。

用户状态演化的训练入口按[训练覆盖和配对证据选窗](doc/operations/M9-WINDOWS.md)。原 Yambda 五窗可原样复算，新增布局单独登记，见[训练内交付](doc/operations/M9-SERVICE.md#只用训练窗的监督研究)。按 00§5.3 由服务自动核验、发布、签发和记账。下列七窗流程适用于普通跨期研究。

1. 按[部署说明](DEPLOY.md)安装 1.6 外网包，完成下方预检。
2. 按[准备手册](doc/operations/M9-DATA.md)生成五个训练窗和两个判定窗。将 `export`、`truth`、`vault` 三个路径直接写入准备计划，无需重排文件。
3. 七窗研究继续用[资源池 v2](doc/operations/M9-SERVICE.md)，单轮设 `rounds=1`。独立复核后自动签发并登记预算。设备按需接入，无需等所有卡上线。
4. 查看 `inbox/round-N.json` 的逐轮反馈。中断后按[恢复说明](doc/operations/M9-SERVICE.md#运行与恢复)核账。

旧授权在原版本继续，不能与新版本共用余额。真实锁定查询、自动晋级和融合搜索尚未开放。

## 独立安装与正式预检

在部署包外的编排器目录使用配套解释器。`CODE` 指向实际版本目录，`TRUSTED` 指向独立只读的发布附件。

```bash
"$PYTHON" -EsB -m rsi.cli preflight --formal --code-root "$CODE" --trust-root "$TRUSTED"
```

预检核对安装记录、代码摘要、锁、可信清单和实际环境。通过时仍返回 `training_authorized=false`。现场隔离、金丝雀和单卡复现由目标机验收，不能由 CPU 演练替代。
