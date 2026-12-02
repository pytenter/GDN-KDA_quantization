"""Report the closed KDA comparison by physical device and paired question."""
from shards import COHORT, CONTROL, ORIGINAL_UUID, UUIDS, formal, get_assignment, read, sha, utc, write


def summarize():
    filename = CONTROL/"assignment.json"
    plan = get_assignment(filename)
    table = {}
    for name, questions in plan["questions"].items():
        device = "GPU-"+ORIGINAL_UUID if name=="origin" else UUIDS[int(name[-1])]
        by_arm={m:{"total":0,"correct":0,"rescued_vs_H8":[],"lost_vs_H8":[]} for m in plan["methods"]}
        for n in questions:
            q=f"aime26_{n:02}"
            for seed in plan["seeds"]:
                base=formal(COHORT)/q/str(seed)
                baseline=read(base/"H8/score.json")
                for m,stats in by_arm.items():
                    unit=base/m
                    score=read(unit/"score.json")
                    assert read(unit/"start.json")["runtime"]["gpu"] == device
                    assert score["result_sha256"] == read(unit/"validated.json")["sha256"] == sha(unit/"result.json")
                    assert score["question_id"]==q and score["method"]==m and score["seed"]==seed
                    stats["total"]+=1
                    stats["correct"]+=int(score["correct"])
                    if score["correct"]!=baseline["correct"]:
                        stats["rescued_vs_H8" if score["correct"] else "lost_vs_H8"].append([q,seed])
        table[name]=dict(gpu=device,questions=questions,methods=by_arm)
    matched={}
    for m in plan["methods"]:
        rows=[x["methods"][m] for x in table.values()]
        matched[m]=dict(correct=sum(x["correct"] for x in rows),total=sum(x["total"] for x in rows),
                       rescued_vs_H8=sum((x["rescued_vs_H8"] for x in rows),[]),
                       lost_vs_H8=sum((x["lost_vs_H8"] for x in rows),[]))
        assert matched[m]["total"]==20
    output=CONTROL/"hardware_stratified_final.json"
    report=dict(assignment=sha(filename),cohort="kda_176k",devices=table,paired_by_question=matched,
               interpretation="Every method for a given question was evaluated on the same GPU. Cross-device score differences also reflect different question sets.")
    if output.exists():
        assert read(output)==report
    else:
        write(output,report)
    return output


if __name__=="__main__":
    print(summarize())
