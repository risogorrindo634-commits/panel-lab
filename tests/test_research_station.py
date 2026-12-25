"""独立站点接续。合成首窗、调度器签名和同一个计量目录，硬件、安装及训练读数为测试夹具。"""
from copy import deepcopy
import shutil
import subprocess
import sys

import pytest

from launcher import admission, campaign, core, device_pool, dispatch, pwm_training, research_link, research_plan
from launcher import intake, round_jobs, service, training_scope, transfer_jobs
from rsi import guard, handoff, inquiry, registry, research, schema, station, strategies
from rsi.schema import digest, read, save
from tools import research_agent
from tools.mandate import apply
from test_research_agent import ROOT, STUDY
from test_research_cycle import DURATION
from test_research_replication import observation
from test_yambda_transfer import case, export, nodes, pool, worker, _bind_devices


def install(tmp_path):
    code = tmp_path/"code"
    for folder in guard.DELIVERED_DIRS:
        shutil.copytree(ROOT/folder, code/folder, ignore=shutil.ignore_patterns("__pycache__", "auto"))
    for name in guard.ENTRY_MODULES:
        shutil.copy(ROOT/name, code/name)
    return code


def test_split(tmp_path):
    code = install(tmp_path)
    planner = tmp_path/"planner"
    for file in (ROOT/"rsi").glob("*.py"):
        save(planner/"rsi"/file.name, file.read_bytes())
    save(tmp_path/"study.json", STUDY)
    knowledge = ROOT/"doc/research"
    script = ('import sys,runpy;sys.path[:0]=sys.argv[1:3];sys.argv=sys.argv[3:];'
              'runpy.run_module(sys.argv[0],run_name="__main__")')
    args = [sys.executable, "-IB", "-c", script, code, planner, "tools.research_agent",
            "--code", code, "--knowledge", knowledge, "--out", tmp_path/"out", "--limit", "1",
            "--study", tmp_path/"study.json", "--knowledge-sha256"]
    assert subprocess.run([*args, "0"*64], cwd=code, capture_output=True).returncode
    subprocess.run([*args, research_agent.knowledge_hash(knowledge)], cwd=code, check=True)
    doc = read(tmp_path/"out/context.json")
    assert doc["strong_control_decision"] is None
    assert doc["observations"] and doc["plan"]["frozen"]["source"] == guard.code_digest(ROOT)


def test_reject_mismatched_population():
    doc = deepcopy(STUDY)
    doc["recipe"]["finetune"]["label_fraction"] = .5
    doc.update(factor="finetune.label_fraction", ablation={"finetune":{"label_fraction":1.}},
               search={"finetune.label_fraction":[.5,1.]})
    assert research.register(doc)
    with pytest.raises(schema.Blocked, match="同人群"):
        research.register(dict(doc, matching=dict(axis="parameters",tolerance=0.)))


def ticket(study, rerun=None):
    """登记票据夹具。正常流程由 rsi.register 从工作区登记生成。"""
    return dict(schema="research-ticket-v1", question="Q-0001", design="D-0001", study=digest(study), rerun=rerun,
                needs=sorted([n["reference"], n["task"]] for n in registry.required(study["data"]["tasks"])), registry="e"*64)


def simulate(monkeypatch):
    def execute(ctx, job, seconds):
        key = job["fingerprint"]
        assert key not in ctx.logs
        ctx.logs[key] = dict(task=job["task_order"][0], key=key, role=job["role"], card_hours=.01, exit_code=0)
        return ctx.logs[key]

    def measure(ctx, job, log, plan):
        rows = observation(plan["classes"]["study"], raw_event=True)["packet"]["rows"]
        row, = (r for r in rows if r["arm"] == job["arm"] and r["role"] == "train" and r["seed"] == job["seed"])
        return dict(row, parent=job["model"], hours=.01, receipt=digest(log), val_auc=.5, val_ap=.5)

    monkeypatch.setattr(round_jobs, "execute", execute)
    monkeypatch.setattr(transfer_jobs, "verify", lambda ctx, job, row: ctx.logs[job["fingerprint"]])
    monkeypatch.setattr(research_plan, "measurements", measure)
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    monkeypatch.setattr(handoff, "_external", lambda *args: dict(test_only=False))


def run_batch(cpu, nodes, record, ledger, code, folder, graph):
    _bind_devices(nodes, record, ledger)
    inbox, state = folder, folder.parent.parent/("state-"+folder.name)/"joint"
    inbox.mkdir(parents=True)
    state.mkdir(parents=True)
    cpu.paths.update(inbox=inbox, state=state, code=code)
    cpu.permit["study_sha256"] = graph["study_sha256"]
    for node in nodes:
        node.record["env_id"] = "synthetic"
        node.training_scope = record["template"]["training_only"]
        node.tune = graph
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        for i in range(len(graph["jobs"])+1):
            for node in nodes:
                node.ticket = dispatch._ready(node)
            dispatch._tick(cpu, book, commit)
            if book["stop"]:
                break
            if not i:
                ack = read(inbox/"research-accepted.json")
                assert ack == dispatch._message(cpu, "research-accepted")
                # 签名已落盘，通知投递中断。恢复不能重新登记或更换首单。
                (inbox/"research-accepted.json").unlink()
                research_link.acknowledge(cpu, book)
                assert read(inbox/"research-accepted.json") == ack
                assert station.scan(inbox.parent,"joint")["status"] == "accepted"
            for node in nodes:
                grant = dispatch._message(node,"grant-"+node.ticket)
                if grant:
                    dispatch._execute(node,node.ticket,grant)
        assert book["stop"] == "space_exhausted"
    assert station.scan(inbox.parent,"joint")["status"] == "await_closing"
    assert dispatch._close(cpu)["state"] == "closed"
    return read(next(inbox.glob("closing-*.json")))


@pytest.mark.parametrize("export",[2],indirect=True)
def test_budget_series(tmp_path, monkeypatch, nodes, export):
    """一批引导和三次宿主重启，每次重建登记、派发、结算，禁止把草案当回传。"""
    code = install(tmp_path)
    simulate(monkeypatch)
    monkeypatch.setattr(research_agent,"__file__",str(code/"tools/research_agent.py"))
    monkeypatch.setattr(core.integrity, "repo_root", lambda: code)
    monkeypatch.setattr(service,"load_planner",lambda site:None)
    monkeypatch.setattr(device_pool,"installed",lambda *a:None)
    cpu = nodes[0]
    archive, ledger, memory = tmp_path/"archive", tmp_path/"joint", tmp_path/"memory"
    ledger.mkdir()
    knowledge = ROOT/"doc/research"
    args = ["agent","--code",code,"--knowledge",knowledge,"--knowledge-sha256",
            research_agent.knowledge_hash(knowledge),"--trust",tmp_path/"trust","--series","joint",
            "--archive",archive,"--memory",memory,"--limit","8"]
    def host(out,*opts):
        monkeypatch.setattr(sys,"argv",list(map(str,[*args,"--out",out,*opts])))
        research_agent.main()

    data, catalog = cpu.settings["evidence"], cpu.settings["catalog"]
    scope = training_scope.for_catalog(data,catalog)
    doc = deepcopy(STUDY)
    doc["data"]["tasks"] = ["drop_50"]
    doc["search"] = {"pretrain.horizon":[4,1]}
    study = research.register(doc,cards=2)
    frozen = research.compile_plan(code,study)["frozen"]
    monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: frozen)
    closing, request = None, None
    for n in range(4):
        current = scope
        if request:
            site = dict(series_id="joint",closing=closing,paths=dict(code=str(code)))
            with pytest.raises(schema.Blocked):
                research_link.follow(site, scope, previous, dict(request, evidence="0"*64))
            current = research_link.follow(site, scope, previous, request)
            with pytest.raises(core.LaunchError):
                training_scope.public(dict(current,continuation=dict(request,decision="invalid")))
            old = dict(request, schema="research-request-v1")
            del old["decision"]
            assert research_link.follow(site,scope,previous,old)["continuation"] == old
            with pytest.raises(core.LaunchError):
                training_scope.public(dict(current,continuation=dict(request,code="other")))
        chosen = research_link.select(code,request["recipient"])["study"] if request else frozen["study"]
        plan = pwm_training.proposal(code,scope=current)
        release = dict(version="synthetic",env_id="b"*64,protected_version=str(19+min(n,1)),
                       protected_sha256=digest(min(n,1)),test_only=False)
        monkeypatch.setattr(handoff,"_external",lambda *args:dict(release))
        paths = dict(code=str(code),planner=str(guard.SOURCE),trust=str(tmp_path/"trust"),
                     state=str(tmp_path/("state-"+str(n))/"joint"),inbox=str(archive/str(n)),work=str(tmp_path/("work"+str(n))))
        config = dict(commit="1"*40,source=export.source,paths=paths,planner_sha256="5"*64,key_sha256="4"*64,
                      series_id="joint",closing=closing,evidence=str(tmp_path/"qa"),
                      template=dict(training_only=training_scope.PUBLIC,round_id="study"+str(n),memory_bytes=2**36,
                                    site=dict(seconds=120,runtime=[],bwrap="",bwrap_sha256="a"*64,dev="",proc="",env={})))
        if request:
            config["previous_inbox"] = str(previous)
        roster = [dict(host=h,slots=list(range(8))) for h in ("a","b")]
        good = ticket(chosen)
        # 没有编号、缺对照、拿别的研究的票据，都不能组装新批次。
        for bad in (None, dict(good,question=None), dict(good,needs=[["random_init","drop_50"]]), dict(good,study="f"*64)):
            with pytest.raises(core.LaunchError):
                device_pool.assemble(config,roster,request=request,ticket=bad)
        if n:
            # 首批研究已经受理过。换批重提须写明原因，写了原因也只过登记这一关。
            first = dict(ticket(frozen["study"]))
            assert previous.parent.is_dir()
            scoped = dict(scope,ticket=first)
            with pytest.raises(core.LaunchError,match="须写明重跑原因"):
                admission.admit(scoped,archive/str(n))
            admission.admit(dict(scoped,ticket=dict(first,rerun=dict(of="X-0001",reason="recovery",note="断电"))),archive/str(n))
        spec = device_pool.assemble(config,roster,request=request,ticket=good)
        delivery = tmp_path/("frozen"+str(n))
        delivery.mkdir()
        record = intake._draft(spec,delivery)
        device_pool.verify_delivery(spec,record,delivery,read(delivery/"freeze.json"))
        bare = deepcopy(spec)
        del bare["template"]["training_only"]["ticket"]
        with pytest.raises(core.LaunchError,match="缺少登记票据"):
            device_pool.verify_delivery(bare,record,delivery,read(delivery/"freeze.json"))
        t = record["template"]
        assert record["budget"]["workload_sha256"] == device_pool.workload(plan)
        apply(ledger,record,closing=closing)
        graph = pwm_training.build(code=code,round_id="study"+str(n),max_card_hours=t["max_card_hours"],
                                   evidence=data,views=cpu.paths["views"],catalog=catalog,continuation=request,ticket=good)
        assert graph["study_sha256"] == t["study_sha256"]
        previous = archive/str(n)
        closing = run_batch(cpu,nodes,record,ledger,code,previous,graph)
        if n == 3:
            break
        out = tmp_path/("host"+str(n))
        if not n:
            with (code/"tools/research_agent.py").open("a") as file:
                file.write("\n# 演练工具升级\n")
            host(out,"--drive")
            result = read(out/"context.json")
            assert result["inherited"] and not result["usable"] and result["continuation"]["decision"]["action"]=="pivot"
            assert result["continuation"]["delivery"] == "await_adoption" and not (out/"request.json").exists()
            with pytest.raises(schema.Blocked,match="尚未采纳"):
                host(tmp_path/"blocked","--submit",out)
            # 只在升级时预编两层邻域，后两次派发之间不再替换配方。
            # 只在合成版本目录模拟开发、采纳和安装。宿主从交接任务复得原选择。
            assert read(out/"development.json")["sha256"] == result["continuation"]["ticket"]
            dev = tmp_path/"dev"
            monkeypatch.setattr(sys,"argv",list(map(str,["agent","--code",code,"--study",out/"next/study.json",
                                                        "--develop",out/"development.json","--out",dev])))
            research_agent.main()
            for file in dev.glob("*.json"):
                shutil.copyfile(file,code/"recipes"/file.name)
            # 换监督目标后可重验旧因素。用首批当时可见的提案，不读取后续回传。
            from experiments.algorithms.frontier import compile_frontier
            compile_frontier(code, result["candidates"], tmp_path/"proposals", depth=2)
            for file in (tmp_path/"proposals").glob("research_*.json"):
                shutil.copyfile(file,code/"recipes"/file.name)
        live = tmp_path/("live"+str(n))
        host(live,"--drive")
        hand = read(live/"handoff.json")
        assert hand["delivery"] == "await_acceptance", read(live/"context.json")["search"]
        request = read(live/"request.json")
        assert request["recipient"] == hand["recipient"]
        assert request["decision"] == digest(hand["selection"])
        if n == 0:
            assert hand["selection"]["ranked"][0]["basis"] == "adopted"
            assert request["recipient"] == result["continuation"]["recipient"]
        if n == 1:
            case = next(c for c in read(live/"context.json")["journal"]["cases"] if c["evidence"]==hand["evidence"])
            save(tmp_path/"journal",dict(events=[dict(case=case["key"],evidence=hand["evidence"],
                 explanation="合成撤销反例",action="defect",previous=None)]))
            with pytest.raises(schema.Blocked,match="隔离"):
                host(tmp_path/"withdrawn","--submit",live,"--journal",tmp_path/"journal")
            assert not (tmp_path/"withdrawn/request.json").exists()
    host(tmp_path/"audit","--audit")
    summary = read(tmp_path/"audit/station.json")
    assert summary["continuations"] == 3 and not summary["registrable"]
    assert summary["closed"][-1]["closing"]["totals"]["rounds"] == 4
    assert summary["verified"] and summary["autonomous"] == 3
    for row in summary["closed"][1:]:
        assert row["accepted"]["request"]["schema"] == "research-request-v2"
    # 处置没有抹掉实际消耗。后继也不能再计作无缺陷的自主决策。
    with pytest.raises(schema.Blocked, match="自主决策"):
        host(tmp_path/"invalid","--audit","--journal",tmp_path/"journal")
    stopped = read(tmp_path/"invalid/station.json")
    assert stopped["closed"] == summary["closed"] and stopped["autonomous"] == 0
    host(tmp_path/"cascade","--drive","--journal",tmp_path/"journal")
    assert read(tmp_path/"cascade/handoff.json")["status"] == "withdrawn"
    assert not (tmp_path/"cascade/request.json").exists()
    with pytest.raises(schema.Blocked):
        station.scan(archive,"another",audit=True)
    # 只在合成投递夹具中模拟断链、错首单、重复工作和账目不平。
    ack = previous/"research-accepted.json"
    original = read(ack)
    for patch in (dict(first_job="f"*64), dict(workload=summary["closed"][1]["accepted"]["workload"]),
                  dict(prior=dict(original["prior"],trials=0)),dict(closing="1"*64)):
        save(ack,dict(original,**patch),replace=True)
        with pytest.raises(schema.Blocked):
            station.scan(archive,"joint",audit=True)
    save(ack,original,replace=True)
    shutil.move(archive/"1",tmp_path/"detached")
    with pytest.raises(schema.Blocked,match="不连续"):
        station.scan(archive,"joint",audit=True)


def test_diagnostic_and_advance():
    def values(row):
        score = {"variant0":.65, "candidate":.55, "random0":.68}.get(row["arm"].split("-")[0],.60)
        row.update(val_auc=score,val_ap=score)
    failed = observation(DURATION,configure=values)
    space = inquiry.extend(ROOT,DURATION,[DURATION["factor"]],history=[failed])
    row, = strategies.propose(ROOT,space,[failed],parent=DURATION,limit=1)
    assert row["factor"] == "finetune.lr" and not row["gain"] and not row["evidence"]
    assert row["review"] and row["diagnostic_retests"][0]["evidence"] == failed["evidence"]
    assert row["diagnostic_retests"][0]["task"] == "drop_50"
    # 诊断仍可供自适应搜索复核，不能让只选组合的策略交出单因素。
    mutation, = strategies.propose(ROOT,space,[failed],parent=DURATION,limit=1,strategy="mutation")
    assert len(mutation["changes"]) == 2 and DURATION["factor"] not in mutation["changes"]
    win = observation(DURATION)
    advance, = strategies.propose(ROOT,DURATION,[win],strategy="mutation")
    assert advance["proposal"]["recipe"]["pretrain"]["epochs"] == 7


def test_restart_and_stopped(tmp_path,monkeypatch):
    monkeypatch.setattr(handoff,"_immutable",lambda p:None)
    save(tmp_path/"x/research-stopped.json",dict(schema="research-stopped-v1",budget_id="joint",
         graph="1"*64,authorization="2"*64,reason="failed"))
    assert station.scan(tmp_path,"joint")["status"] == "stopped"
    with pytest.raises(schema.Blocked):
        station.scan(tmp_path,"joint",audit=True)
    save(tmp_path/"y/verified-feedback-projection.json",{})
    with pytest.raises(schema.Blocked,match="投影"):
        station.scan(tmp_path,"joint")


def test_pivot_restores_control():
    def positive(row):
        value = .72 if row["arm"].startswith("candidate-") else .60
        row.update(val_auc=value,val_ap=value)
    original = observation(DURATION,configure=positive)
    higher, = strategies.propose(ROOT,DURATION,[original],limit=1)
    def negative(row):
        value = .50 if row["arm"].startswith("candidate-") else .60
        row.update(val_auc=value,val_ap=value)
    failed = observation(higher["proposal"],configure=negative)
    assert failed["primary"]["action"] == "pivot"
    candidate, = strategies.propose(ROOT,failed["study"],[original,failed],limit=1)
    assert candidate["proposal"]["recipe"]["pretrain"]["epochs"] == 5
    assert candidate["base_evidence"] == original["evidence"]
    assert candidate["proposal"]["factor"] != "pretrain.epochs"
