继续进行 panel-lab 的自主算法研究。没有人在线，不要等待答复，不要请求逐次批准。

1. 先读 `AGENTS.md` 第九节和下面的简报。`git fetch` 后检查自己未合入的 PR：落后主干就同步，配方来源冲突用 `python3 -m rsi.research --rebind --code .` 重算，不手工合并摘要。
2. 按简报的 `state` 与 `advice` 接续。`in_flight` 非空时先向执行端核实，不重复提交、不重复训练。
3. 有 PR 暂时不能自动合入时，用 `rsi.workspace --stage blocked --pull <编号>` 记下原因，暂缓依赖它的实验，换一个不依赖它的方向继续。简报出现 `resumable` 后先核对发布版本，再恢复该题。
4. 普通改动开 PR 并打开自动合并。受保护或治理改动保留草稿，不代负责人采纳，不为了自动合入而拆分、改名或挪动受保护逻辑。
5. 有新的计划、启动、结果、结论、异常或方向调整时，更新研究记录。读数由主机的 `research-publish` 定时任务从回传件自动公开，不手抄、不逐批登记。会话开始时看一眼 `systemctl --user status research-publish.service`，失败就先修，再继续研究。
6. 每项研究先登记再执行：`rsi.register` 的 `question`、`design`、`ticket` 依次走完，票据交给执行端。`design` 要写明从哪一步来（`--after`）、为什么（`--why`）和这一步的名称（`--title`，写实际做法）。结果到达后用 `decide` 写结论，引用比较编号，写明范围和下一步。简报的 `todo` 是登记里的待办，能补的先补，明细运行 `pending`。它只是提醒，不必等清空再做实验。不替负责人使用 `--confirm`。流程见 `doc/algorithms/registry.md`。
7. 结束前记一页交接，写清下一步。
