# 让科研会话持续接续

实验执行服务和开放式科研是两件事。执行服务常驻，负责排队、训练、评测、清账，与会话是否在跑无关。提出假设、写算法、看结果的是 Codex 会话，会话会结束、会超时，机器会重启。[research_loop.py](research_loop.py) 补的是后一半：定时检查，没有会话就开一个，从工作区简报接续。

不增加常驻服务、数据库或看板。每次调用最多一个会话，重复调用直接返回 `busy`。

## 安装一次

在研究主机上用研究账号操作，不使用执行、签发或评测账号。`PROMPT` 用 [research-prompt.md](research-prompt.md)。

```bash
mkdir -p ~/.config/systemd/user && cp deployment/systemd/research-* ~/.config/systemd/user/
```

检出目录不是 `~/panel-lab`，或智能体命令不同，先改这两个 `.service`。先手工同步一次，确认回传目录可读、`public-pages` 可推送（去掉 `--push` 则只检查，不发布）：

```bash
python3 deployment/pages_sync.py --repo . --workspace runs/research --push --verify https://risogorrindo634-commits.github.io/panel-lab
```

```bash
systemctl --user daemon-reload && systemctl --user enable --now research-loop.timer research-publish.timer
```

退出登录和重启后仍要运行，需要允许用户服务常驻（可能要管理员执行一次）：

```bash
loginctl enable-linger "$USER"
```

没有 systemd 时用 cron：会话接续每 10 分钟、结果同步每 30 分钟，各调用 `.service` 里的同一条命令。

## 智能体命令

提示从标准输入传入。以 Codex CLI 为例，`codex exec` 默认只读，需要显式允许写工作区：

```bash
python3 deployment/research_loop.py run --workspace runs/research --prompt deployment/research-prompt.md -- codex exec --sandbox workspace-write -
```

参数随版本变化，以[官方说明](https://developers.openai.com/codex/noninteractive)和本机 `codex exec --help` 为准。会话要能推送研究分支和开 PR，还须在 Codex 的沙箱设置里放行网络。每次开新会话，不续接旧会话：进度全在工作区和仓库里，新会话上下文干净，也不受旧会话损坏影响。

## 各种中断怎样恢复

| 情况 | 处理 |
| --- | --- |
| 会话正常结束 | 等 10 分钟开新会话，避免只等训练时空转。用 `--pause` 调整 |
| 会话卡住 | 默认 6 小时后结束该进程组，换新会话。训练由执行服务持有，不受影响 |
| 会话异常退出 | 2 分钟后重试，连续失败时加倍，最长 1 小时 |
| 只有守护进程被杀 | 会话仍持有文件锁，不会另开一个 |
| 机器重启 | 定时器随用户服务启动，文件锁由系统释放 |
| 简报读取失败 | 仍开会话，把错误原文交给它修复 |
| 额度用尽或登录过期 | 按失败退避重试。登录过期只能由人重新登录 |

## 七天验收

```bash
python3 deployment/research_loop.py report --workspace runs/research
```

只按心跳算最近一段连续时长，中断超过两小时重新起算，失败的启动不计入，不足七天 `passed` 为 `false`。负责人介入执行或修复时如实登记，时长重新起算。查看页面、给科研方向和审定 PR 不算介入。

```bash
python3 deployment/research_loop.py human --workspace runs/research --note "重新登录"
```

这个数字只证明会话在接续。七天验收还要同时看：执行服务有新的已核验回传，[研究页](https://risogorrindo634-commits.github.io/panel-lab/)的数据时间持续前进，没有重复提交或重复训练。

## 研究页同步

三件事各自定时，互不等待，都不需要有人发指令：

| 谁 | 在哪 | 多久一次 | 做什么 |
| --- | --- | --- | --- |
| `research-publish.timer` | 研究主机 | 30 分钟 | 重新核验全部回传件，同步[统一登记](../doc/algorithms/registry.md)，只取白名单字段，有变化才推送 `public-pages` 并核对线上。不经过智能体 |
| `pages` 工作流 | GitHub | 主干更新后和每小时 | 用新源码重建页面，沿用线上已有数据。它看不到研究主机 |
| `research-loop.timer` | 研究主机 | 每分钟检查，会话结束 10 分钟后接续 | 开 Codex 会话做研究，写结论和下一步 |

**规则**：

1. 批次的读数只由 `rsi.public_feed` 从已核验的 `round-1.json` 生成。会话和人都不手抄读数，不逐批登记。
2. 新回传件核验不过时只隔离这一批，原因显示在看板“待处理事项”，其余照常发布。已入库的回执损坏或登记断链时整体不发布，线上保留旧版，下次重试。
3. 已公开的批次只增不减，读数不改写。核验代码或原件变化造成的出入列在输出的 `research_changed`，由研究会话查明。登记里的问题、决定和比较同样只增不改。
4. 中止和标为缺陷的批次照样公开，并注明不计入。
5. 公开内容只有 `rsi/public_feed.py` 和 `rsi/registry_public.py` 里常量列出的字段。路径、设备、环境和作业编号不外传。登记里的假设和结论会公开，写入时拒绝路径、网址和邮箱。增加字段走 PR。

查看定时任务和最近一次结果：

```bash
systemctl --user list-timers 'research-*'
```

```bash
journalctl --user -u research-publish.service -n 20
```

输出的 `research_last` 是最近一批回传的时间，`data_at` 是主机最近一次同步的时间。没有新内容时 `data_at` 每 6 小时更新一次，所以页面能区分“没有新实验”和“主机没有同步”：超过 12 小时没有同步，「最近回传」会直接提示检查主机。

早期窗口实验的设备和进度摘录仍用 `tools.system_monitor` 生成，再以 `--system`、`--followup` 传给同一脚本。迁移实验的设备摘要与窗口任务图分开，在原发布命令使用 `--device-samples` 接收只读计数目录。采集边界、中继与核验步骤见[系统监控](../doc/research/system.md#迁移实验如何进入发布)。没有目录的离线重建也会保留并校验既有摘要。
