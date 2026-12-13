"""Mirror completed, atomic capture shards over the existing SSH transport."""

from argparse import ArgumentParser
from pathlib import Path
from shlex import join,quote
import json
import subprocess
from time import sleep


def sync(route,root,remote,phases):
    ssh=["ssh","-T","-S",route["socket"],"-o","ProxyCommand=false","-o","ControlMaster=no",
         "-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=8","-p",str(route["port"])]
    host=route["host"]
    base=["rsync","-a","--no-owner","--no-group","--exclude=*.tmp","--partial-dir=.rsync-partial",
          "-e",join(ssh)]
    (root/"results").mkdir(exist_ok=True)
    (root/"ops").mkdir(exist_ok=True)
    (root/"logs").mkdir(exist_ok=True)
    done=set()
    while len(done)<len(phases):
        commands=[f"cd {quote(remote)}"]
        for p in phases:
            commands.append(f"if test -f ops/{p}.exit; then printf '%s ' {p}; cat ops/{p}.exit; fi")
        check=subprocess.check_output([*ssh,host," && ".join(commands)],text=True)
        codes=dict((p,int(rc)) for p,rc in map(str.split,check.splitlines()))
        for p in phases:
            if p in done:
                continue
            result=subprocess.run([*base,f"{host}:{remote}/results/{p}/",str(root/"results"/p)],
                                  capture_output=True,text=True)
            if p in codes:
                if codes[p]!=0:
                    raise RuntimeError((p,codes[p]))
                if result.returncode:
                    raise RuntimeError(result.stderr)
                receipt=root/"results"/p/"complete.json"
                assert json.loads(receipt.read_text())["passed"]
                subprocess.run([*base,f"{host}:{remote}/ops/{p}.exit",str(root/"ops")],check=True)
                subprocess.run([*base,f"{host}:{remote}/ops/{p}.end",str(root/"ops")],check=True)
                docs=subprocess.run([*base,f"{host}:{remote}/logs/{p}-*.log",str(root/"logs")],
                                    check=True,capture_output=True,text=True)
                done.add(p)
                print("READER_SYNC",p,flush=True)
        if len(done)<len(phases):
            sleep(28)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("route",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("remote")
    p.add_argument("phases",nargs="+",choices=("qual","archived","development","test"))
    a=p.parse_args()
    sync(json.loads(a.route.read_text()),a.root,a.remote,a.phases)
