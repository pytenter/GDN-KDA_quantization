"""GPU 1 admission policy and original CPU tests extracted from the private coordinator.
One-time PID handoff and private host bindings excluded. Run from this file for CPU tests.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import cohost
BASE=cohost.check
ORIG=cohost.safely
MAX_UTIL=2
MIN_LAUNCH=20480
MIN_ACTIVE=1024
def gpu1(pg=None):
    rows=cohost.nvs('-i','1','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits')
    util,free=map(int,cohost.nvs('-i','1','--query-gpu=utilization.gpu,memory.free','--format=csv,noheader,nounits').split(','))
    ext={}
    for line in rows.splitlines():
        p,mem=map(int,line.split(','))
        if not cohost.ours(p,pg):
            ext[p]=mem
    if not pg and util>MAX_UTIL:return 'prior-gpu-activity'
    if free<(MIN_ACTIVE if pg else MIN_LAUNCH):return 'low-headroom'
    if not ext:return 'ready'
    # Sample actual work attributable to each non-worker. Missing PID is never idle.
    sample=cohost.nvs('pmon','-i','1','-c','1','-s','u')
    seen=set()
    for line in sample.splitlines():
        v=line.split()
        if len(v)<7 or v[0]!='1' or not v[1].isdigit():continue
        pid=int(v[1])
        if pid not in ext:continue
        seen.add(pid)
        if any(z!='-' and int(z)>MAX_UTIL for z in v[3:7]):return 'external-activity'
    if seen!=set(ext):return 'process-check-pending'
    return 'ready'
def check(g,pg=None):
    if g==0:return BASE(g,pg)
    assert g==1
    return gpu1(pg)
def tests():
    from unittest.mock import patch
    def sim(u='0',free='12453',ext=966,s='-',pg=2):
        ps='101, '+str(ext)+'\n202,10766'
        line='1 101 C '+s+' - - - python\n1 202 C 99 30 - - python'
        with patch.object(cohost,'nvs',side_effect=[ps,u+','+free,line]),patch.object(cohost,'ours',side_effect=lambda pid,t:pid==202):
            return gpu1(pg)
    assert sim()=='ready' and sim('99')=='ready'
    assert sim(s='9')=='external-activity' and sim(s='2')=='ready'
    assert sim(free='100')=='low-headroom' and sim(free='18000',pg=None)=='low-headroom'
    assert sim(free='22500',pg=None)=='ready' and sim(u='15',free='22500',pg=None)=='prior-gpu-activity'
if __name__=='__main__':
    assert __debug__
    tests()
    print('PASS CPU admission tests')
