from pathlib import Path
import os,csv,json,hashlib,sys,collections,subprocess,shutil
from plan import *
here=Path(os.environ['RUNROOT'])
cache=Path(os.environ['CACHE'])
p=Path(os.environ['PILOT'])
pilot,old=load_pilot(p)
pre=Path(os.environ['PREVIOUS'])
oldruns=[Path(x) for x in os.environ["PRIOR_RUNS"].split(':')]
for r in oldruns:
    assert read(r/'status.json')['state']=='DONE'
    assert filehash(r/'selection.csv')==PANEL
    assert filehash(r/'private/messages.jsonl')==read(r/'queue.json')['inputs_sha256']
    assert filehash(r/'history.json')==filehash(oldruns[0]/'history.json')
    assert read(r/'history.json')['ordered_equal']==1319
    for f,h in read(r/'DONE.json').items(): assert filehash(r/f)==h
    assert all(read(r/'protocol.json')['models'][m]['source']==filehash(pre/'deploy/P2'/m/'frozen.json') for m in MODELS)
dev=phase_dir(here,'P1')
a,b=[csvread(x/'selection.csv') for x in (dev,here/'reserve')]
assert a==old
assert all(filehash(dev/'private/messages.jsonl')==filehash(r/'private/messages.jsonl') for r in oldruns)
assert not phase_dir(here,'P2').exists()
gsm=[json.loads(x)['question'] for x in (cache/'test.jsonl').read_text().splitlines()[:272]]
ns={normalized([x]) for x in gsm}
for key in ['unit','prompt_hash']:
    assert len(set(x[key] for x in a+b))==400
ms=[normalized(json.loads(s)['user_messages']) for f in (dev,here/'reserve') for s in (f/'private/messages.jsonl').read_text().splitlines()]
assert len(set(ms))==400 and not set(ms)&ns
for x in a+b:
    if x['dataset']=='GSM': assert int(x['source_id'])>=272
devices=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
assert devices==read(pre/'manifest.private.json')['devices'] and len(devices)==2
assert all(read(r/'protocol.json')['devices']==devices for r in oldruns)
assert read(here/'design.json')['P2']['selection_sha256']=='0b6eb2a15ae508f6ade5fe776b2819ce6d5645f2620d564f94e7326317f8471a'
history=dict(prior_first_and_repeat_panels_identical=True,prior_source_comparison=read(oldruns[0]/'history.json'),prior_receipt_digests=[filehash(r/'DONE.json') for r in oldruns],device_mapping_matched=True,p1=80,p2=320,GSM_excluded=272,extra_exclusions=0,id_overlap=0,prompt_hash_overlap=0,normalized_overlap=0,sources=read(here/'design.json')['sources'],scope='Original and repeat pilot, pinned GSM8K prior 256+16, historical task manifests and available project directory names. No evidence of additional exposures in these sources. External exposure unknown.')
put(here/'site/history.json',history)
put(here/'site/hardware.private.json',dict(devices=devices,driver=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version,power.limit','--format=csv,noheader'],text=True),pre=pre.name,prior=oldruns[0].name))
print('PASS 400 distinct units | P1 = both pilot splits | P2 reserved only | prior 272 GSM excluded | devices matched')
