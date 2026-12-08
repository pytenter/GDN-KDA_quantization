"""Bind the main PRO 6000 budget to the completed dual-4090 evidence."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

cli=ArgumentParser()
cli.add_argument("summary",type=Path)
cli.add_argument("destination",type=Path)
args=cli.parse_args()
raw=args.summary.read_bytes()
result=json.loads(raw)
assert result["complete"] and result["valid"]==result["planned"]==1600
for model in ("gdn","kda"):
    row=result["models"][model]
    assert row["all_valid"] and row["valid"]==row["planned"]==800 and row["invalid"]==0
    assert row["owner_exit"]==0 and not row["active"]
choice=result["recommendation"]
assert choice["status"]=="supported" and choice["shared_budget"] in (1024,2048,4096,8192)
stamp=dict(common_budget=choice["shared_budget"],completed_receipts=result["valid"],
           models={m:result["models"][m]["valid"] for m in ("gdn","kda")},
           summary_sha256=sha256(raw).hexdigest(),source_summary=str(args.summary.resolve()),
           source_checked=result["checked"],dual_protocol_sha256=result["protocol_sha256"])
out=args.destination
if out.exists():
    assert json.loads(out.read_bytes())==stamp
else:
    out.write_text(json.dumps(stamp,indent=2)+"\n")
print(choice["shared_budget"])
