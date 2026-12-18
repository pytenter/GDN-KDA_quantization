from build import *
d=B/'pilot'
assembly(d)
j=read(d/'tasks.json')['speed32-smoke-0-0']
(d/'tasks.json').unlink()
save(d/'tasks.json',dict(pilot=dict(j,phase='cost')))
patch(d/'src/online3.py',"if phase=='smoke':cap=96","if phase in ('cost','smoke'):cap=96")
seal(d)
