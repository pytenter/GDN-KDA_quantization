"""Offline concurrency and fault tests. Two fake workers exchange file markers in a temporary directory."""
from design import *
from gpu_guard import eligibility
from types import SimpleNamespace
import launch,contextlib,tempfile,score
from unittest.mock import patch
def guard_tests():
    g0=dict(gpu=0,uuid='GPU-Z',total=24564,used=212,free=24352,util=0,processes=[])
    task=dict(pid=123,birth='2',mib=644)
    g1=dict(gpu=1,uuid='GPU-O',total=24564,used=671,free=23893,util=0,processes=[task])
    assert eligibility(g0,'9B')==eligibility(g1,'4B',g1)=='ok'
    assert eligibility(dict(g1,processes=[]),'4B',g1)=='ok'
    assert eligibility(dict(g0,free=20000),'9B')!='ok'
    assert eligibility(dict(g0,processes=[task]),'9B')!='ok'
    for delta in [dict(processes=[dict(task,pid=234)]),dict(processes=[dict(task,birth='3')]),
                  dict(processes=[task,task]),dict(util=20),dict(free=12000),dict(processes=[dict(task,mib=2400)])]:
        assert eligibility(dict(g1,**delta),'4B',g1)!='ok'
    try:eligibility(dict(g1,uuid='GPU-other'),'4B',g1)
    except AssertionError:pass
    else:raise AssertionError('Unexpected UUID accepted')
def test():
    guard_tests()
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);(root/'logs').mkdir();(root/'lanes').mkdir()
        ids={'9B':'GPU-zero','4B':'GPU-one'}
        manifest=dict(uuids=ids,package='TEST',base_port=49721)
        args=SimpleNamespace(probe_only=False,audit=False)
        (root/'start.sh').write_text("""set -eu
mkdir -p "$RUN"
echo "$QUALITY_MODEL $QUALITY_UUID $P0_PORT" >> "$RUN/calls"
case "$QUALITY_MODEL" in
9B) peer=4B;;
4B) peer=9B;;
*) exit 7;;
esac
for ((i=0;i<100;i++)); do
    if [[ -f "$RUN/../$peer/calls" ]];then break;fi
    sleep .05
done
[[ -f "$RUN/../$peer/calls" ]]
if [[ "$QUALITY_MODEL" == 4B && ! -f "$RUN/again" ]];then exit 37;fi
echo ok > "$RUN/ok"
""")
        with patch.object(launch,'HERE',root),patch('launch.socket.socket'),contextlib.redirect_stdout(io.StringIO()):
            try:launch.start_pair(root,manifest,MODELS,args)
            except SystemExit as exc:assert '37' in str(exc)
            else:raise AssertionError('Expected simulated worker failure')
            assert (root/'lanes/9B/ok').exists() and not (root/'lanes/4B/ok').exists()
            (root/'lanes/4B/again').touch()
            launch.start_pair(root,manifest,['4B'],args)
        assert (root/'lanes/4B/ok').exists()
        assert (root/'lanes/9B/calls').read_text().splitlines()==['9B GPU-zero 49721']
        assert (root/'lanes/4B/calls').read_text().splitlines()==['4B GPU-one 49821']*2
    print('PASS simultaneous mock workers, isolated failure, one-lane retry, reserved GPU1 process guard')
def merge_test(tmp,records,questions):
    config=HERE/'CHECKSUMS.sha256'
    package=sha(config) if config.exists() else 'TEST'
    manifest=dict(package=package,uuids={'9B':'test0','4B':'test1'})
    save(tmp/'dual.json',manifest)
    for m in MODELS:
        w=launch.lane(tmp,m)
        save(w/'protocol.json',dict(parent=launch.PARENT,uuid=manifest['uuids'][m],package=package,
            context=8192,limit=2048,gpu=DEVICE[m],model=m))
        f=w/'private/predictions.jsonl'
        save(f,b''.join(raw(dict(x,text='synthetic',text_hash=h(b'synthetic'))) for x in records if x['model']==m))
        save(w/'GENERATION_OK.json',dict(model=m,gpu=DEVICE[m],package=package,protocol=sha(w/'protocol.json'),
            predictions=sha(f),limit=2048,rows=5932,checked_spec=2966))
    with contextlib.redirect_stdout(io.StringIO()):
        launch.merge(tmp,manifest);launch.merge(tmp,manifest)
    if config.exists():assert len(score.read_answers(tmp,questions))==2966
    f=launch.lane(tmp,'4B')/'private/predictions.jsonl'
    with f.open('ab') as stream:stream.write(b'corrupted')
    try:launch.merge(tmp,manifest)
    except AssertionError:pass
    else:raise AssertionError('corrupt lane was not detected')
    print('PASS 2 x 5932 merged, duplicate merge stable, altered lane rejected')
if __name__=='__main__':test()
