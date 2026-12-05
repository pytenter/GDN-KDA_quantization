"""Read an independent run's durable receipts without copying prompts or logs."""
from hashlib import sha256
from pathlib import Path
import json,sys

root=Path(sys.argv[1]).resolve()
def load(path):
    return json.loads(path.read_bytes())
def sha(path):
    return sha256(path.read_bytes()).hexdigest()
def read_attempt(key,job,arm,phase):
    pointer=root/"attempts"/f"{key}.current"
    attempt=Path(pointer.read_text().strip())
    assert attempt.parent==root/"attempts"
    assert (attempt/"exit.code").read_text().strip()=="0",key
    done=load(attempt/"complete.json")
    assert done["requests"]==load(root/"jobs"/f"{job}-{arm}.json") and not done["failures"],key
    evidence={name:sha(attempt/name) for name in ("exit.code","complete.json","manifest.json","physical.json")}
    record=dict(key=key,evidence=evidence,manifest=load(attempt/"manifest.json"),rows=[])
    for case in done["requests"]:
        unit=attempt/case
        result,refresh=unit/"result.json",unit/"refresh.json"
        row=dict(result=load(result),refresh=load(refresh),source_result_sha256=sha(result),source_refresh_sha256=sha(refresh))
        if phase=="qual":
            profile=attempt/f"profile-{case}.json"
            assert profile.is_file(),(key,case)
            row["profile"]=load(profile)
            row["source_profile_sha256"]=sha(profile)
        record["rows"].append(row)
    return record

assert (root/"owner.exit").read_text().strip()=="0"
assert not (root/"hold-experimental-sequence").exists()
doc=dict(run=root.name,inputs=load(root/"input_manifest.json"),
         qualification=load(root/"qualification.json"),qualification_sha256=sha(root/"qualification.json"),
         attempts=[],diagnostics=[],schedule={})
for stage in ("qual","round1","round2","round3"):
    for line in (root/"jobs"/f"{stage}.tsv").read_text().splitlines():
        arm,budget=line.split()
        key=f"{stage}-{arm}-{budget}"
        record=read_attempt(key,stage,arm,"qual" if stage=="qual" else "formal")
        doc["diagnostics" if stage=="qual" else "attempts"].append(record)
        doc["schedule"].setdefault(stage,[]).append(record["manifest"]["config"])
print(json.dumps(doc,ensure_ascii=False))
