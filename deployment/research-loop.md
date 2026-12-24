# 让科研会话持续接续

实验执行服务和开放式科研是两件事。执行服务常驻，负责排队、训练、评测、清账，与会话是否在跑无关。提出假设、写算法、看结果的是 Codex 会话，会话会结束、会超时，机器会重启。[research_loop.py](research_loop.py) 补的是后一半：定时检查，没有会话就开一个，从工作区简报接续。

不增加常驻服务、数据库或看板。每次调用最多一个会话，重复调用直接返回 `busy`。

## 安装一次

在研究主机上用研究账号操作，不使用执行、签发或评测账号。`PROMPT` 用 [research-prompt.md](research-prompt.md)。

```bash
mkdir -p ~/.config/systemd/user && cp deployment/systemd/research-loop.* ~/.config/systemd/user/
```

检出目录不是 `~/panel-lab`，或智能体命令不同，先改 `research-loop.service`。

```bash
systemctl --user daemon-reload && systemctl --user enable --now research-loop.timer
```

退出登录和重启后仍要运行，需要允许用户服务常驻（可能要管理员执行一次）：

```bash
loginctl enable-linger "$USER"
```

没有 systemd 时用 cron，每 10 分钟调用同一条命令即可。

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

`pages` 工作流在主干更新后和每小时运行一次，用主干源码和已公开快照重建页面，有变化才推送，再逐个核对线上文件。它看不到研究主机，**新的执行数据仍要由研究主机送出**。每次会话和长任务期间，用 `tools.system_monitor` 生成公开摘录后运行：

```bash
python3 deployment/pages_sync.py --repo . --system "$SYSTEM" --push --verify https://risogorrindo634-commits.github.io/panel-lab
```

有新批次或批次进度变化时加 `--followup`，同一批重复提供只更新不重复。输出的 `data_stale` 为真表示执行数据超过 24 小时没更新，页面版本再新也不代表进展是新的。失败时线上保留旧版，下次重试。
