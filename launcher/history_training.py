"""00 §5.2、03 §1、04 §2。按负责人提出的 NEXT 需求，在已结清的首窗之外独立起草配对学习率核验。

仅核对同一次训练内先学习历史、后优化主任务的配方及回执。没有额外的挂载、模型继承、
执行凭据或费用入口。旧单阶段计划、其他授权和跨期判定不自动获得这项能力。
"""
from __future__ import annotations

import math

from launcher import core, training_scope


FULL = "pwm_next_full"
INITIALIZED = "pwm_next_initialized"
RANDOM = "pwm_next_random"
ORIGINAL = "pwm_next_joint"
STAGED = frozenset((FULL, INITIALIZED, RANDOM))
# 04 §4。执行端独立列举角色。三个新臂必须一起出现，只能沿用 NJ 已用的学习率。
# 不从待验配方接受自报的父项、训练阶段、参数范围或任意轴。
RATE_FULL = "pwm_next_full_lr"
RATE_ROLES = {RATE_FULL: FULL, "pwm_next_initialized_lr": INITIALIZED, "pwm_next_random_lr": RANDOM}
PAIRED = STAGED.union(RATE_ROLES)


def _check(ok):
    if not ok:
        raise core.LaunchError("00 §5.3、04 §2：同窗历史学习的范围、配对或训练配方不符")


def profiles(plan):
    """保持 E、J、NJ 与旧三项配方。学习率问题额外要求完整的三项单因素配对。"""
    goal, pair = plan["goal"], plan["pair"]
    if not (PAIRED.intersection(pair) or goal["primary"] in PAIRED):
        _check(all(not ({"pretrain_lr", "history_aux", "freeze_epochs"} & set(cfg["train"]))
                   and not cfg["train"].get("pretrain_epochs")
                   and cfg["model"].get("pwm_backbone") not in ("next_full", "next_sft_random")
                   for cfg in pair.values()))
        return frozenset()
    staged = PAIRED if goal["primary"] == RATE_FULL else STAGED
    _check(goal["route"] == training_scope.PUBLIC and len(goal["train_ends"]) == 1
           and goal["task"] == "drop_50" and goal["labels"] == "train" and goal["promoted"] is False
           and goal["metric_source"] == "last_epoch_train_holdout" and goal["reference"] == "joint_J"
           and goal["test_queries"] == 0 and type(goal["test_queries"]) is int
           and goal["primary"] in (FULL, RATE_FULL) and goal["seeds"] == [17, 29, 43]
           and set(pair) == staged | {ORIGINAL, "joint_E", "joint_J"})
    training_scope.public({k: goal[k] for k in ("route", "dataset", "task", "train_ends", "evidence_sha256",
                                               "inputs_sha256") if k in goal})
    base = dict(epochs=10, batch_size=512, joint=False, lr=.002, weight_decay=.0001, cosine_decay=True,
                stream_order="shard", val_fraction=.25)
    transfer = dict(base, lr=.0001, freeze_epochs=1)
    model = dict(d_model=256, d_col=16, n_heads=8, n_layers=6, enc_layers=0, dropout=.1, n_bins=32,
                 column_chunks=22, use_shortcut=False, input_layer="columns", pwm="block", pwm_state=True,
                 pwm_causal=True, pwm_grouping="semantic")
    for arm, cfg in pair.items():
        role = RATE_ROLES.get(arm, arm)
        if goal["primary"] == RATE_FULL:
            # 旧六项与新三项必须都能由同一份配方模式解释。两边同时夹带扩展也不能算匹配。
            _check(set(cfg) == {"name", "train", "model"})
        expected = base
        if role in STAGED:
            expected = transfer if role == RANDOM else dict(
                transfer, pretrain_epochs=2, pretrain_lr=.0003, history_aux=.1 if role == FULL else 0.)
            if arm in RATE_ROLES:
                expected = dict(expected, lr=base["lr"])
                _check(core.canonical(cfg) == core.canonical(dict(pair[role], name=arm, train=expected)))
        _check(core.canonical(cfg["train"]) == core.canonical(expected) and cfg["name"] == arm)
        if role in STAGED or role == ORIGINAL:
            kind = {ORIGINAL: "next_supervised", RANDOM: "next_sft_random"}.get(role, "next_full")
            _check(core.canonical(cfg["model"]) == core.canonical(dict(model, pwm_backbone=kind)))
    return staged


def _losses(row, batches, *, masked, n_train, periods, width):
    from rsi.schema import number, require

    counts, losses = row["counts"], row["losses"]
    require(set(counts) == set(losses) == {"V1", "V2", "C"}
            and number(row["steps"], integer=True) == batches, "03 §3：历史目标或批次数不符")
    values = []
    for key, distance in (("V1", 1), ("V2", 2), ("C", 0)):
        n = number(counts[key], integer=True)
        loss = number(losses[key])
        require(n <= n_train * (periods - distance) * width and (n or loss == 0),
                "01 §8：历史分母越界或空目标非零")
        values.append(loss)
    require((masked or counts["C"] == 0) and math.isclose(number(row["loss"]),
            values[0] + .5*values[1] + .5*values[2], abs_tol=1e-8),
            "04 §2：微调出现遮蔽或历史目标权重不符")
    return counts["V1"], counts["V2"]


def verify(report, job, train, goal):
    """在核实签名和挂载后调用。额外历史更新另行核验，不混入配对的监督步数。"""
    from rsi.recorded import valid_hash
    from rsi.schema import canonical, number, require

    name = job["arm"]
    arm = RATE_ROLES.get(name, name)
    if arm not in STAGED:
        require(not train.get("pretrain_epochs") and report["pretrain_panels"] == []
                and "pretraining" not in report and not any(
                    r.get("use") == "pretrain" for r in report.get("data_usage", ())),
                "03 §1、04 §2：原对照不允许预训练")
        return
    require(goal and goal["route"] == training_scope.PUBLIC and len(goal["train_ends"]) == 1
            and goal["primary"] in (FULL, RATE_FULL) and len(report["anchors"]) == 1
            and "init" not in report and "inherited" not in report, "03 §1：两阶段训练只允许独立同窗输入")
    if name in RATE_ROLES or goal["primary"] == RATE_FULL:
        # 03 §1.1。签名及配方原文摘要由 round_jobs.inspect 对账。这里再核对展开后的微调值，
        # 防止别名解析错误，造成原项与干预项实际使用同一个学习率。
        config = report.get("recipe")
        require(goal["primary"] == RATE_FULL and train["lr"] == (.002 if name in RATE_ROLES else .0001)
                and isinstance(config, dict) and config.get("name") == name
                and isinstance(config.get("train"), dict)
                and canonical(config["train"].get("lr")) == canonical(train["lr"]),
                "04 §4：学习率干预与原对照必须分别核对，不得借用其他问题的回传")
    end = goal["train_ends"][0]
    anchor = report["anchors"][0]
    panel = "/".join((goal["dataset"], f"W{end}"))
    n = number(anchor["n_train"], integer=True, minimum=1)
    val = report["val_split"]
    batches = (n + train["batch_size"] - 1) // train["batch_size"]
    history = arm in (FULL, INITIALIZED)
    require(report["panels"] == [panel] and anchor["panel"] == panel
            and report["pretrain_panels"] == ([panel] if history else [])
            and ("pretraining" in report) == history
            and valid_hash(anchor["sha256"]) != valid_hash(val["sha256"]), "01 §8：训练、留出或预训练面板不符")
    usage = [dict(dataset=goal["dataset"], panel=panel, use="finetune", reads="labels:"+goal["task"],
                  split="train", cutoff=anchor["cutoff"]),
             dict(dataset=goal["dataset"], panel=panel, use="norm_stats", reads="features", cutoff=end)]
    if history:
        usage.append(dict(usage[-1], use="pretrain"))
    require(number(anchor["cutoff"], integer=True) >= end+4
            and canonical(report["data_usage"]) == canonical(usage), "01 §8–9：读取用途、截止期或人群不符")
    if history:
        pre = report["pretraining"]
        reads = [r for r in report["ledger"]["reads"] if r["use"] == "pretrain"]
        expected = dict(panel=panel, use="pretrain", reads="features", split=None, n_users=n,
                        order_fingerprint=valid_hash(pre["order"]))
        require(canonical(reads) == canonical([expected])
                and pre["panel"] == panel and number(pre["cutoff"], integer=True) == end
                and pre["sha256"] == anchor["sha256"] and number(pre["n_train"], integer=True) == n
                and canonical(pre["weights"]) == canonical({"V1": 1., "V2": .5, "C": .5})
                and pre["mask_probability"] == .15 and pre["sigma"] == .75
                and len(pre["epochs"]) == train["pretrain_epochs"], "03 §1：历史信号、读序或人数不符")
        width = number(report["model"]["n_tokens"], minimum=1, integer=True)
        reference = None
        for i, row in enumerate(pre["epochs"], 1):
            require(number(row["epoch"], integer=True) == i and number(row["seconds"]) > 0
                    and number(row["updates"], integer=True, minimum=1) <= batches, "03 §3：预训练轮次或更新不符")
            pair = _losses(row, batches, masked=True, n_train=n, periods=12, width=width)
            require(sum(row["counts"].values()) > 0 and (reference is None or pair == reference),
                    "03 §3：未提供历史信号或有效历史对数变化")
            reference = pair
    for i, row in enumerate(report["epochs"], 1):
        state = row["next_stage"]
        frozen = i <= train["freeze_epochs"]
        aux = state["auxiliary"]
        require(state["frozen"] is frozen and (aux is not None) == (arm == FULL and not frozen),
                "04 §2：冻结期或解冻辅助目标与配方不符")
        if aux is not None:
            require(_losses(aux, batches, masked=False, n_train=n, periods=12, width=width) == reference,
                    "01 §8：微调与预训练的历史有效对不一致")
