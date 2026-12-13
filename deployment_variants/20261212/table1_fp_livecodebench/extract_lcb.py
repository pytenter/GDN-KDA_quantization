from pathlib import Path
from collections import Counter
import json, sys
root=Path.cwd()
sys.path.insert(0,str(root/'judge/source'))
from collect import verify_result
from protocol import TABLE_LOCK, token_hash, digest,read
data=root/'data/gdn-lcb.json'
sha=digest(data)
rows=[]
for case in read(data)['cases']:
    assert token_hash(case['ids'])==case['prompt_sha']
    p,r=verify_result(root,'gdn','lcb',1,case,sha)
    m=read(Path(r['attempt'])/'manifest.json')
    assert (m['scope'],m['seed'],m['configuration'],m['table_lock_sha256'])==('formal',1,1,TABLE_LOCK)
    assert (m['codec_mode'],m['label'],m['task'])==('FP','FP32-AR','lcb')
    s=p.with_name('score.json')
    v=read(s)
    assert v['result_sha256']==digest(p) and type(v['correct'])==bool and v['status'] in ('invalid_model_answer','scored')
    assert v['revision']=='28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24' and v['public_tests']>0 and v['hidden_tests']>0
    row={k:r[k] for k in ('model','configuration','seed','case','question_id','task','input_sha256','output_sha256','prompt_tokens','output_budget','generated_tokens','stop','manifest_sha256','prepared_sha256','frozen_table_sha256','thinking_closed')}
    rows.append(dict(row,result_sha256=digest(p),score_sha256=digest(s),correct=v['correct'],score_status=v["status"],public_tests=v["public_tests"],hidden_tests=v["hidden_tests"],judge_revision=v["revision"]))
assert len(rows)==len(set(x['question_id'] for x in rows))==182
for row in rows:print(json.dumps(row,separators=(',',':')))
