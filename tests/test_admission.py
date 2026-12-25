"""04 §3–4、03 §4.2。执行端受理新研究的登记条件。三类反例都须拒收，已有批次不受影响。"""
from copy import deepcopy

import pytest

from launcher import admission, core, training_scope
from rsi import handoff, registry
from rsi.schema import digest, save

STUDY = dict(data=dict(tasks=["drop_50", "drop_75"]))
TICKET = dict(schema="research-ticket-v1", question="Q-0008", design="D-0020", study=digest(STUDY), rerun=None, registry="a"*64,
              needs=[["random_init", "drop_50"], ["random_init", "drop_75"], ["tree", "drop_50"]])
SCOPE = dict(route=training_scope.PUBLIC, dataset="yambda_5b", task="drop_50", train_ends=[11], evidence_sha256="b"*64,
             transfer=training_scope.TRANSFER)
AGAIN = dict(of="X-0024", reason="stability", note="读数与上次不同")


@pytest.fixture
def inbox(tmp_path, monkeypatch):
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    save(tmp_path/"61/research-accepted.json", dict(study=digest(STUDY)))
    save(tmp_path/"62/research-accepted.json", dict(study="c"*64))
    return tmp_path/"64"


def test_rules_match_the_registry():
    """执行端与登记端各写一份规则，互不导入，在这里对账。"""
    for tasks in (["drop_50"], ["drop_50", "drop_75", "drop_days_50"], ["other"]):
        assert admission.required(tasks) == {(n["reference"], n["task"]) for n in registry.required(tasks)}
    assert admission.REASONS == registry.RERUNS and admission.PRIMARY == registry.PRIMARY


def test_unnumbered_research_is_refused(inbox):
    with pytest.raises(core.LaunchError, match="须附研究登记票据"):
        admission.admit(SCOPE, inbox)
    for question in (None, "", "Q-1", "D-0001", "Q-0001/../x", 8):
        with pytest.raises(core.LaunchError, match="没有登记问题编号"):
            admission.admit(dict(SCOPE, ticket=dict(TICKET, question=question)), inbox)


def test_missing_control_is_refused():
    admission.match(TICKET, STUDY)
    for i, need in enumerate(TICKET["needs"]):
        with pytest.raises(core.LaunchError, match="缺少必需的对照") as caught:
            admission.match(dict(TICKET, needs=TICKET["needs"][:i]+TICKET["needs"][i+1:]), STUDY)
        assert str(tuple(need)) in str(caught.value)
    with pytest.raises(core.LaunchError, match="研究与本批冻结的研究不同"):
        admission.match(TICKET, dict(STUDY, seeds=[1]))


def test_repeat_without_a_reason_is_refused(inbox):
    with pytest.raises(core.LaunchError, match=r"\['61'\] 受理过，须写明重跑原因"):
        admission.admit(dict(SCOPE, ticket=TICKET), inbox)
    admission.admit(dict(SCOPE, ticket=dict(TICKET, rerun=AGAIN)), inbox)
    for bad in (dict(AGAIN, reason="再试一次"), dict(AGAIN, note=" "), dict(AGAIN, of="61"), dict(reason="replay")):
        with pytest.raises(core.LaunchError, match="重跑须写明"):
            admission.admit(dict(SCOPE, ticket=dict(TICKET, rerun=bad)), inbox)
    # 同一批中断后重新组装时，自己的签收件不算重复。
    admission.admit(dict(SCOPE, ticket=TICKET), inbox.parent/"61")


def test_first_run_needs_no_reason(tmp_path):
    admission.admit(dict(SCOPE, ticket=TICKET), tmp_path/"none/1")


def test_tree_batch_uses_the_ticket_of_its_network(inbox):
    scope = dict(SCOPE, tree_reference=digest(STUDY), ticket=TICKET)
    admission.admit(scope, inbox)
    with pytest.raises(core.LaunchError, match="所对照的网络设计"):
        admission.admit(dict(scope, tree_reference="d"*64), inbox)


def test_existing_batches_without_a_ticket_still_verify():
    """在途和已清账批次按原记录复核。票据只在组装和签发新批次时要求。"""
    assert training_scope.public(SCOPE) and training_scope.bound(SCOPE) == {}
    assert training_scope.public(dict(SCOPE, ticket=TICKET))
    assert training_scope.bound(dict(SCOPE, ticket=TICKET)) == dict(ticket=TICKET)


@pytest.mark.parametrize("change", [dict(path="/data"), dict(schema="v0"), dict(study="x"), dict(needs=[]), dict(registry=None),
                                    dict(needs=[["tree", "drop_50"]]*2), dict(design="D")])
def test_malformed_ticket_cannot_enter_the_signed_scope(change):
    with pytest.raises(core.LaunchError):
        training_scope.public(dict(SCOPE, ticket=dict(deepcopy(TICKET), **change)))
