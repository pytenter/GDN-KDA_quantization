"""Resume the canceled KDA 8K boundary test with the same new model routes."""

import argparse
import json
from pathlib import Path
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(1, str(args.prior/"source/pro6000_8k_max_batch"))
    from sweep import Scan, suite

    room=args.out/"3c-capacity/kda"
    if not room.exists():
        shutil.copytree(args.prior/"kda",room)
    checkpoint=json.loads((args.prior/"logs/user_pause.json").read_bytes())
    assert checkpoint["action"]=="sent_SIGTERM_to_owned_KDA_capacity_worker"
    scan=Scan(room,args.base,args.reference,"kda")
    for row in scan.rows.values():
        receipt = room / row["receipt"]
        assert json.loads((receipt/"exit.json").read_bytes())["returncode"] == row["returncode"]
        assert all(suite.sha(receipt/name) == digest for name,digest in row.get("files",{}).items())
    key=("formal",checkpoint["batch"],checkpoint["strategy"],checkpoint["precision"],1)
    canceled=scan.rows.get(key)
    if canceled and canceled.get("returncode")==-15:
        assert canceled["status"]=="failed"
        print("Resume the user-paused batch",checkpoint["batch"],flush=True)
        scan.rows.pop(key)
    scan.run()


if __name__=="__main__":
    main()
