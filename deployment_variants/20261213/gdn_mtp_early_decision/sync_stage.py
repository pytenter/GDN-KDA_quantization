"""Mirror transactional experiment stages over the existing strict SSH route."""

from argparse import ArgumentParser
from pathlib import Path
from shlex import join,quote
from subprocess import check_output, run
from time import sleep

from prepare import read


def sync(route,root,remote,phases):
    conn=read(route)
    base=["ssh","-T","-S",conn["socket"],"-o","ProxyCommand=false","-o","ControlMaster=no",
          "-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=8","-p",str(conn["port"])]
    host=conn["host"]
    rsync=["rsync","-a","--no-owner","--no-group","--partial-dir=.rsync-partial","--exclude=*.tmp","-e",join(base)]
    for d in ("results","ops","logs"):
        (root/d).mkdir(parents=True,exist_ok=True)
    pending=list(dict.fromkeys(phases))
    while pending:
        commands=[f"cd {quote(remote)}"]
        commands.extend(f'if test -s ops/{p}.exit; then printf "%s " {p}; cat ops/{p}.exit; fi' for p in pending)
        state=check_output([*base,host," && ".join(commands)],text=True)
        codes={p:int(v) for p,v in map(str.split,state.splitlines())}
        for p in pending.copy():
            ret=run([*rsync,f"{host}:{remote}/results/{p}/",str(root/"results"/p)],capture_output=True,text=True)
            if p not in codes:
                continue
            for f in (f"ops/{p}.exit",f"ops/{p}.start",f"ops/{p}.end",f"logs/{p}.log"):
                run([*rsync,f"{host}:{remote}/{f}",str(root/Path(f).parent)],check=False,
                    capture_output=True,text=True)
            if codes[p]!=0:
                raise RuntimeError((p,codes[p]))
            if ret.returncode:
                raise RuntimeError(ret.stderr)
            assert read(root/"results"/p/"complete.json")["passed"]
            pending.remove(p)
            print("EARLY_SYNC",p,flush=True)
        if pending:
            sleep(30)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("route",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("remote")
    p.add_argument("phases",nargs="+")
    a=p.parse_args()
    assert all(x.replace("-","").isalnum() for x in a.phases)
    sync(a.route,a.root,a.remote,a.phases)
