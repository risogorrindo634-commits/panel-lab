# 环境包和代码包

按 03§2、§5 与 07§1，环境和 Python 源码独立发布。构建机与安装节点使用 Python 3.11 以上。环境包自带支持 venv 和 pip 的目标解释器、逐项锁定的 wheel 与原锁文件。CANN、驱动和系统库由目标节点提供。代码包只收交付范围内已提交的 Git blob 和同一份锁。外部编排器、运行账本、临时配方、测试输出、密钥和数据均不进包。

## 准备输入

正式构建用 `--release "$TRUSTED"`。目录由发布方只读提供，分外网档和回网档（00§5.1@1.5）。主干更新后，[`publish` 工作流](GOVERNANCE.md)自动生成 CPU 外网档。[00§5.3](contracts/00_constitution.md#53-全部数据集与窗口的外网自动执行) 范围内的昇腾外网档由现场发布服务自动生成。服务使用受信主干镜像和已合入事件的完整提交，执行 `tools.publish external --devices`，版本号取自该提交的 `PROTECTED_VERSION`。它会核对干净检出、`origin/main`、实际昇腾与 CANN。仅在可信部署端接收主干事件，用户无需运行发布命令。

```bash
python3 -m tools.publish external --repo . --rev "$REVIEWED_COMMIT" \
  --out "$TRUSTED" --code-out "$CODE_ZIP"
```

它按本机实际环境写 `# profile: external` 的 `ENV_LOCK`（没有 NPU 时 `npu`、`cann` 为 `none`），生成两份清单，按正式口径自核后把目录设为只读，不往仓库写任何文件。有 NPU 但探测不到 CANN 时拒绝生成。回网档的附件仍由契约负责人和受保护包维护者提供。两档的目录含契约原文、`contracts/ENV_LOCK`、`contracts/SHA256SUMS`、受保护包和 `PROTECTED_SHA256SUMS`。工具核对两份清单，逐字节比对提交中的契约集与受保护文件。转入新版本时同时交付 `scheduler/queue.json` 和 `orchestration/loops.json`，由包清单校验。禁止只替换在途安装的策略文件。构建机不生成审批附件。安装目标另需核对实际平台和依赖并落实独立账号、只读挂载、隔离与断网。

`--code-out` 可选。传入时用同一提交打代码包，即使分支已前移也不会引入新代码。序号默认 1，同一提交再次发布须显式递增 `--serial`。两个输出都须位于仓库外，彼此独立且未被占用。只要环境编号不变，直接复用已安装的环境，跳过下面两条构建命令。若可信副本已生成但代码包失败，可核对发布副本后单独重打代码包。

归档的 `profile` 标记 `development` 或 `release`。正式包另将锁中的 `external` 或 `intranet` 记录到 `release_profile`。验包、安装、切换和预检都核对这些信息，不能把 `release` 当成锁内档位，也不能混用两档。运行 [M9 正式预检](M9-START.md)时还须传 `--trust-root "$TRUSTED"`。部署账号独立验签、只读挂载可信副本，编排器逐字节核对三份附件，拒绝复用被校验包本身作为可信副本。

本地演练把下面两条构建命令中的 `--release "$TRUSTED"` 都换成 `--dev-lock "$DEV_LOCK"`。开发锁放在仓库外，可用 `python3 -m tools.publish devlock --out "$DEV_LOCK"` 按本机环境生成。格式为前四行依次 `# profile: development`、`# os: <platform.system()>`、`# arch: <platform.machine()>`、`# python: <platform.python_version()>`，其后按目标平台每行写一项 `名称==精确版本`，包括传递依赖。开发锁不写入契约目录，不能替代 ENV_LOCK。两包均以原锁字节的完整 SHA-256 匹配，开发包同时标记 development。

## 构建和核验

```bash
python3 -m tools.bundle env --python-root "$PYTHON_ROOT" --wheels "$WHEELHOUSE" \
  --release "$TRUSTED" --out "$ENV_ZIP"
python3 -m tools.bundle code --repo . --rev "$REVIEWED_COMMIT" --serial 1 \
  --release "$TRUSTED" --out "$CODE_ZIP"
python3 tools/offline.py verify --bundle "$ENV_ZIP" --sha256 "$ENV_SHA"
python3 tools/offline.py verify --bundle "$CODE_ZIP" --sha256 "$CODE_SHA"
```

解释器根目录应有 `bin/python3`，须为干净、可独立解压的完整发行版。不要传入现有虚拟环境、个人 Python 安装或含用户配置的目录。每个包在 wheel 目录只放一个与目标平台、解释器和版本匹配的文件。工具只接受普通 wheel，核对顶层发行信息。使用目标解释器离线安装后再以 `pip check` 检查实际闭包。缺依赖、版本矛盾、平台不匹配都拒绝完成安装。

命令输出的 `sha256` 是整个归档的摘要，`manifest_sha256` 是包内清单的摘要。安装方从可信渠道独立取得归档摘要和安装器。归档清单用于复验交付字节，不能替代两份审批清单。交付配方须经复核移到 `recipes/` 顶层并提交。即使强制提交，`recipes/auto/` 也不会进包。

## 离线安装和回退

安装器 `tools/offline.py` 可单独复制。所有路径传绝对路径，工作目录放在安装根之外。

```bash
python3 tools/offline.py install --root "$ROOT" --bundle "$ENV_ZIP" --sha256 "$ENV_SHA"
python3 tools/offline.py install --root "$ROOT" --bundle "$CODE_ZIP" --sha256 "$CODE_SHA"
python3 tools/offline.py switch --root "$ROOT" --version "$VERSION"
python3 tools/offline.py run --root "$ROOT" doctor --work-root "$WORK"
python3 tools/offline.py run --root "$ROOT" selftest
python3 tools/offline.py run --root "$ROOT" samples
```

环境落在 `envs/<完整环境编号>/`，代码落在 `releases/<提交前七位>-<序号>/`。安装拒绝同名覆盖，异常中断留下的无完成标记目录需由部署者隔离后再装。安装成功后只切换 `current` 链接。回退时再次执行 `switch` 指向旧版本。依赖不变时只需传新代码包，缺少匹配环境会在切换前报错。

对外的 `train` 和 `predict` 始终转到受保护启动器，正式包强制附加 `--formal`。启动参数见 `python3 -m launcher train --help` 和 `python3 -m launcher predict --help`。签名密钥由部署方单独管理。训练、推理、代理均不得见到生产密钥或标签库。安装器不创建这套权限，单机同账号自检不能作为正式隔离验收。

## 当前发布边界

开发包只供同一安全域内演练。正式运行仍需发布方附件、受保护组件的独立复核（00§5.3 的训练内监督研究适用服务自动核验）、CANN 三组件版本一致性核验、[独立执行服务](doc/operations/M9-SERVICE.md)的目标节点实测和锁定隔离验收。切换或自检通过都不代表科研挑战达标、算法迁移成功或获准上线。

### 任务交接与进程复用

每个工作端在批内常驻，空槽按依赖领取下一项，不必等同批其他设备。队列的
`busy` 只在工作端有可执行依赖、设备未就绪时生效。前 15 秒保留原来的
1、3、7、15 秒复查点，增加 2、5、11 秒三次机会。这里是累计休眠，
设备探测、文件交换及登记耗时另计。持续忙碌时仍回退至每 30 秒一次。
一旦报到即重置。没有增加系统监控采样，也不重试已失败的训练。

站点另有一层映射检查。[交接间隔](deployment/slot_handoff.py)供外部持锁端
在构建下一版站点时使用，不随训练包安装，不由启动器导入。每槽一个
`HandoffDelay(proc)`，完整检查成功或明确冲突时用 `after()`，捕获异常时
**先按不可用处理**，再用 `after(error)` 安排下一次检查。仅进程目录或其
cgroup 文件消失时，用 0.2、0.4、0.8、1.6 秒逐步退回常规 3 秒。
仅复查只读映射，不调用设备工具。每次都重新核验持锁者、原授权、
租约和设备归属，不得沿用上次可用结论或延长上限。主机适配须与原脚本
一起核验和定版。现有站点未接入时仍按原周期检查。

03§1.1 要求业务进程退出后封存。只复用常驻工作端与核验过的父产物，
每项训练和推理保持独立进程、挂载和签名。切换须等旧批停派、清账，
新批使用完整安装。按同一设备前项回执至下项启动的间隔、启动前撤回数、
成功与失败结算数对照，不把计划休眠差当成实测提速。
