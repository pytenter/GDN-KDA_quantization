"""Verify both owners exited, score bindings and pairing before aggregating."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def publish(path, content):
    pending=path.with_suffix(".pending")
    pending.write_text(content)
    pending.replace(path)


def main():
    p=read(ROOT/"plan.json")
    scores={}
    owner_evidence={}
    for slot, plan in p["slots"].items():
        owner=ROOT/"owners"/f"gpu{slot}"
        assert (owner/"exit.code").read_text().strip()=="0"
        attempt=Path((owner/"current").read_text().strip())
        assert (attempt/"exit.code").read_text().strip()=="0" and (attempt/"finished.utc").is_file()
        owner_evidence[slot]=dict(attempt=str(attempt),finished=(attempt/"finished.utc").read_text().strip())
        for block in plan["blocks"]:
            for q,seed in block["units"]:
                key=f"{q}/{seed}"
                assert key not in scores
                arms={}
                for arm in "ABD":
                    unit=ROOT/"endpoints/formal"/q/str(seed)/arm
                    path=unit/"result.json"
                    result=read(path)
                    score=read(unit/"score.json")
                    seal=read(unit/"validated.json")
                    assert result["gpu"]==plan["gpu"] and result["plan_sha256"]==digest(ROOT/"plan.json")
                    assert result["protocol_sha256"]==p["protocol_sha256"]
                    assert (result["question"],result["seed"],result["method"])==(q,seed,arm)
                    assert score["result_sha256"]==seal["sha256"]==digest(path)
                    assert score["seed"]==seed and score["question_id"]==q and score["method"]==arm
                    assert score["scorer_sha256"]=="fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
                    assert score["gold_sha256"]=="0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
                    assert type(score["correct"]) is bool
                    m=Path(result["worker"])
                    assert (m/"exit.code").read_text().strip()=="0" and read(m/"physical.json")["graph"]
                    arms[arm]={k:score[k] for k in ("correct","tokens","answer","reference_answer","finish","truncated",
                                                     "abstained","result_sha256","raw_token_sha256")}
                    arms[arm].update(sha_score=digest(unit/"score.json"),gpu=result["gpu"],
                                     elapsed_seconds=result["elapsed_seconds"],first_seconds=result["first_seconds"],
                                     first_tokens=result["first_tokens"],
                                     verification_rounds=result["engine_meta"].get("spec_verify_ct"))
                assert len({a["gpu"] for a in arms.values()})==1
                scores[key]=arms
    assert len(scores)==60 and sum(len(a) for a in scores.values())==180
    summary={}
    for arm in "ABD":
        a=[arms[arm] for arms in scores.values()]
        n=sum(x["tokens"] for x in a)
        elapsed=sum(x["elapsed_seconds"] for x in a)
        decode=sum(x["elapsed_seconds"]-x["first_seconds"] for x in a)
        submitted=sum(x["tokens"]-x["first_tokens"] for x in a)
        summary[arm]=dict(correct=sum(x["correct"] for x in a),n=len(a),
                          finish_reasons=dict(Counter(x["finish"] for x in a)),tokens=n,
                          elapsed_seconds=elapsed,mean_elapsed_seconds=mean(x["elapsed_seconds"] for x in a),
                          mean_first_seconds=mean(x["first_seconds"] for x in a),
                          end_to_end_tok_s=n/elapsed,decode_tok_s=submitted/decode if decode>0 else None)
    pairs={}
    for a,b in ("AB","BD","AD"):
        pairs[a+"_"+b]=dict(gained=[k for k,v in scores.items() if not v[a]["correct"] and v[b]["correct"]],
                            lost=[k for k,v in scores.items() if v[a]["correct"] and not v[b]["correct"]],
                            request_tok_s_pct=100*(summary[b]["end_to_end_tok_s"]/summary[a]["end_to_end_tok_s"]-1))
    historical=read(ROOT/"historical_C128.json")["arms"]
    for arm in "ABD":
        old=historical[arm]
        assert set(old)==set(scores)
        pairs["historical_"+arm]=dict(
            gained=[k for k,v in scores.items() if not old[k]["correct"] and v[arm]["correct"]],
            lost=[k for k,v in scores.items() if old[k]["correct"] and not v[arm]["correct"]],
            historical_correct=sum(row["correct"] for row in old.values()),
            newer_correct=summary[arm]["correct"],
            comparison_scope="same AIME26 question and generation seed; historical run used a different runtime")
    final=dict(phase="complete",finished_utc=time.strftime("%FT%TZ",time.gmtime()),owners=owner_evidence,
               arms=summary,pairs=pairs,plan_sha256=digest(ROOT/"plan.json"),rows=scores)
    publish(ROOT/"summary.json",json.dumps(final,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    output=["# GDN LeapQuant W16 的 AIME26 正式评测","",
            "同卡配对的 30 题 × 两个生成种子。每条最多生成 81,920 token，遇 EOS 结束。","",
            "| 配置 | 正确数 | 正确率 | 截断 | 全请求 tok/s | Decode tok/s |",
            "|---|---:|---:|---:|---:|---:|"]
    for arm,x in summary.items():
        output.append(f"| {arm} | {x['correct']}/60 | {x['correct']/60:.2%} | {x['finish_reasons'].get('length',0)} | {x['end_to_end_tok_s']:.2f} | {x['decode_tok_s']:.2f} |")
    output.extend(["","逐题分数、同题配对及原输出校验记录见 `summary.json`。"])
    publish(ROOT/"结果汇总.md","\n".join(output)+"\n")


if __name__=="__main__":
    main()
