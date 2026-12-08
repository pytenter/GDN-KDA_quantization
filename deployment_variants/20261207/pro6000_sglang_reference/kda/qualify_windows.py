"""Qualify native draft consumers and same-policy requests before scheduling formal points."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

from drive import ROOT,qualify_ports,publish_qualifications,read

cli=ArgumentParser()
cli.add_argument("--model", required=True, choices=("gdn","kda"))
cli.add_argument("--precision", default="lq", choices=("fp","lq"))
cli.add_argument("--budgets",required=True,nargs="+",type=int,choices=(1024,2048,4096,8192))
cli.add_argument("--policies",nargs="+",choices=("C","D","F"),default=("C","D","F"))
cli.add_argument("--attempt-tag",default="")
args=cli.parse_args()
assert all(c.isascii() and (c.isalnum() or c=="-") for c in args.attempt_tag)
book=ROOT/"results/qualifications.json"
for k in args.budgets:
    for policy in args.policies:
        mode=f"{args.model}/{args.precision}/{policy}/{k}"
        known=read(book) if book.is_file() else {}
        admitted=known.get(mode,{})
        if admitted.get("pass_") is True and admitted.get("consumer_receipt"):
            print("REUSE",mode,admitted["consumer_receipt"],flush=True)
            continue
        base=ROOT/"qualification"/f"window-{args.model}-{args.precision}-{policy}-{k}{args.attempt_tag}"
        base.mkdir(exist_ok=True)
        for batch in (1,2):
            path=base/f"b{batch}"
            if path.exists():
                continue
            command=["bash",str(ROOT/"source/point.sh"),args.model,args.precision,policy,str(batch),
                     "qual","132","32K","0",str(ROOT/f"qualification/paired-b{batch}.json"),str(path),str(k)]
            print("START",mode,batch,flush=True)
            status=subprocess.run(command,cwd=ROOT,check=False,env=dict(os.environ,PRO_TRACE_VERIFY="1")).returncode
            print("END",mode,batch,status,flush=True)
            if status:
                break
        result=qualify_ports(base)
        if not result:
            result=dict(pass_=False,failed=str(base),reason="A required b1 or b2 job did not close")
        if result["pass_"]:
            initial={}
            for batch in (1,2):
                path=base/f"b{batch}"
                import json
                reads=[json.loads(line) for line in (path/"draft-reads.jsonl").read_text().splitlines()]
                assert reads and all(row["history"]==k and row["heads"]==(4 if args.model=="gdn" else 1)
                                     for row in reads)
                assert {item["private"] for item in reads}=={0,1,2}
                assert (policy=="C") == all(row["decode_refreshes"]==0 for row in reads)
                if policy=="C":
                    continue
                for group in (0,1):
                    receipt=read(path/f"m{group}.json")
                    initial[f"b{batch}g{group}"]=receipt["init_selected_sha256"]
                    events=receipt["refreshes"].values()
                    assert all(events) and all(entry["signal"]==("target" if policy=="F" else "draft")
                                               for seq in events for entry in seq)
            result.update(initial_selection_hashes=initial,consumer_receipt=str(base))
        qualifications=read(book) if book.is_file() else {}
        qualifications[mode]=result
        peer=f"{args.model}/{args.precision}/D/{k}"
        if result["pass_"] and policy=="F":
            if not qualifications.get(peer,{}).get("pass_"):
                result.update(pass_=False,reason="Corresponding D qualification is pending")
            elif result["initial_selection_hashes"] != qualifications[peer]["initial_selection_hashes"]:
                result.update(pass_=False,reason="D/F selected different initial history")
        publish_qualifications(book,{mode:result})
        print(mode,result["pass_"],flush=True)
