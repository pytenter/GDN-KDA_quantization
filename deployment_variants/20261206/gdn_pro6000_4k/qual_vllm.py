"""Compare the two real batch-2 requests with independently decoded fixtures."""
import json
import sys
from pathlib import Path

root=Path(sys.argv[1])
for prec in ("fp","lq"):
    groups={}
    for label,b in (("qual",1),("qual",2),("qual-second",1)):
        paths=sorted(root.glob(f"{label}-{prec}-b{b}-r0-*/b{b}.json"))
        if paths:
            groups[label,b]=json.loads(paths[-1].read_text())
    if len(groups)!=3:continue
    joint=groups["qual",2]["greedy_trace"]
    solo=groups["qual",1]["greedy_trace"]|groups["qual-second",1]["greedy_trace"]
    assert solo.keys()==joint.keys() and len(solo)==2
    diffs={}
    for case,tokens in joint.items():
        single=solo[case]
        mismatch=next((n for n,(a,b) in enumerate(zip(single,tokens),1) if a!=b),None)
        diffs[case]=dict(first_divergence=mismatch,compared=min(len(single),len(tokens)),
                         solo_tokens=len(single),joint_tokens=len(tokens))
    (root/f"batch2-{prec}-comparison.json").write_text(json.dumps(diffs,indent=2)+"\n")
