"""Identity and completeness for a historical-seed panel; expanded panels have separate counts."""
import argparse
from pathlib import Path
from study import ROOT,read,save_json,digest
from endpoint_protocol import FORMAL,FIRST_SEEDS
def seal(kind):
    base=ROOT/"run"/kind;plan=read(base/"endpoint_protocol.json");missing=[];receipts={}
    for key in plan["cases"]:
        for seed in FIRST_SEEDS[kind]:
            for label in FORMAL[kind]:
                p=base/"endpoints/formal"/key/str(seed)/label
                if not all((p/f).is_file() for f in ("result.json","score.json","validated.json")):
                    missing.append([key,seed,label]);continue
                checksum=digest(p/"result.json")
                assert checksum==read(p/"score.json")["result_sha256"]==read(p/"validated.json")["sha256"]
                receipts[str(p.relative_to(base))]=checksum
    sources={f.name:digest(f) for f in ROOT.iterdir() if f.is_file() and f.suffix in (".py",".sh")}
    save_json(base/"historical_panel_receipt.json",dict(model=kind,target=len(plan["cases"])*len(FIRST_SEEDS[kind])*len(FORMAL[kind]),
        complete_count=len(receipts),missing=missing,historical_panel_complete=not missing,results_sha256=receipts,
        sources_sha256=sources,masks_sha256=digest(base/"fit/masks_frozen.json"),protocol_sha256=digest(base/"endpoint_protocol.json")))
    print(kind,"complete",len(receipts),"pending",len(missing))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=("gdn","kda"));seal(p.parse_args().kind)
