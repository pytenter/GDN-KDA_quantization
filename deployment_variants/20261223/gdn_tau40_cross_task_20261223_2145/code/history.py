import hashlib,json,os,re,unicodedata,csv
from pathlib import Path
import pyarrow.parquet as pq
u=Path(os.environ['U']);r=Path(os.environ['R']);w=Path(os.environ['W'])
def sha(b):return hashlib.sha256(b).hexdigest()
def norm(t):return sha(' '.join(unicodedata.normalize('NFKC',t).casefold().split()).encode())
f=r/'run/gdn_replay_motivation_20261211/inputs/gsm8k-test.parquet'
assert sha(f.read_bytes())=='ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59'
orig=[norm(t) for t in pq.read_table(f,columns=['question']).column(0).to_pylist()]
git=[norm(json.loads(t)['question']) for t in (u/'cache/test.jsonl').read_text().splitlines()]
chosen=list(csv.DictReader(open(u/'trial/selection.csv')))
hits=[x['unit'] for x in chosen if x['dataset']=='GSM' and git[int(x['source_id'])] in orig[:272]]
assert not hits,hits
j=dict(gsm_hf_sha256=sha(f.read_bytes()),previous_formal=256,previous_warm=16,ordered_equal=sum(a==b for a,b in zip(orig,git,strict=True)),prior_overlap=hits,old_unique=len(set(orig[:272])),old_norm_set_sha=sha('\n'.join(sorted(orig[:272])).encode()),history_notes='Searched published source and local run filenames. No prior MT-Bench or HumanEval manifests identified. Private historical coverage not exhaustive. No sealed inputs opened.')
print(j);(u/'history.json').write_text(json.dumps(j,indent=2)+'\n')
