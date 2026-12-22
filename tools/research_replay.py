"""04 §4。离线对照历史结果与当前提案，不能登记、签发、补写历史或写入宿主索引。"""
import argparse
from pathlib import Path

from rsi import experience, guard, research
from rsi.recorded import valid_hash
from rsi.schema import digest, fields, plain, read, require, save
from tools import research_agent as agent


def recover(analysis, packet):
    """只用分析件中的研究本体及引用，重新核对结果、节点、计量和原主判据。"""
    doc = analysis["study"]
    proof = packet["provenance"]
    fields(proof, "source env inputs evidence registration")
    require(len(doc["data"]["anchors"]) == 1 and packet["study_sha256"] == digest(doc)
            and packet["trials"] == packet["predictions"] == doc["resources"]["trials"]
            and not any((packet["queries"], packet["promoted"], packet["registrable"]))
            and packet["card_hours"] == analysis["hours"] and digest(packet) == analysis["evidence"]
            and all(valid_hash(proof[k]) for k in ("inputs","source","evidence"))
            and proof["registration"] == digest(research.registration(doc)),
            "04 §4：历史结果与研究登记或投影摘要不符")
    origin = {k:proof[k] for k in ("inputs","evidence","env","source")}
    record = experience.observations(doc,packet,origin,*research.design(doc))
    require(record["primary"] == analysis["primary"] and origin == analysis["provenance"],
            "04 §4：重算处置或历史来源与原件不一致")
    return record


def replay(code, batches, knowledge):
    history, closed, rows = [], [], []
    args = argparse.Namespace(memory=None, drive=True, choose=None, limit=8, reference=None,
                              strategy="adaptive", discover=True, knowledge_sha256=agent.knowledge_hash(knowledge),
                              scale_by=None, tolerance=0., replay=True)
    for report, result in batches:
        record = recover(read(report), read(result))
        doc, proof = record["study"], record["provenance"]
        require(all(r["evidence"] != record["evidence"] and r["study"]["data"] == doc["data"]
                    and all(r["provenance"][k] == proof[k] for k in ("inputs","evidence")) for r in history),
                "04 §4：回放重复或跨训练范围")
        history.append(record)
        # 仅模拟各前缀的选题输入。缺独立签收和完整归档，绝不构造请求或签收。
        closed.append(dict(study=digest(doc),provenance=proof,evidence=record["evidence"],accepted=None))
        context,key = agent.recommend(args,code,doc,history,[],knowledge,dict(closed=closed))
        pick = next((c for c in context["candidates"] if c["study_sha256"] == key), None)
        rows.append(dict(study=digest(doc), evidence=record["evidence"], primary=record["primary"],
                         voting=context["usable"], precedents=context["precedents"], diagnosis=context["diagnosis"],
                         chosen=key, selected=pick and pick["proposal"], basis=pick and pick["basis"],
                         installed=bool(pick and pick["installed"]), ranked=context.get("selection",{}).get("ranked",[])))
    return dict(schema="research-replay-v1", observations=rows, source=guard.code_digest(code),
                knowledge=args.knowledge_sha256, registrable=False, execution_authorized=False, promoted=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, nargs=2, action="append", required=True, help="按时间传入分析记录和结果投影")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    guard.disjoint(guard.SOURCE, plain(args.out))
    save(args.out/"replay.json",replay(guard.SOURCE,args.batch,guard.SOURCE/"doc/research"))


if __name__ == "__main__":
    main()
