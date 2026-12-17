"""A separate future study requires explicit approval and locked quality endpoints."""
from panel_stats import *
import argparse
def validate():
 p=read(Y/'partition.json')
 left=X/'private/untouched.json'
 assert sha(left.read_bytes())==p['holdout']
 rows=read(left)
 assert len(set(x['source_id']for x in rows))==len(rows)
 assert not(set(x['question_id'] for x in rows)&set(q['prompt_id']for q in inputs('high').values()))
 card=dict(scope='not started / approval and substantive quality gates required',hash=p['holdout'],counts=dict(collections.Counter(t['group']for t in rows)),exposure=sha((X/'high/new-test.json').read_bytes()),controller=sha((X/'config.json').read_bytes()),methods=['lean','double','v3','svip-tuned'],strata='band,task,length quartile',noninferiority=.99,power=.8,alpha=.05,intersection_union=True,superiority='Holm',quality_gate=None)
 store(Y/'future.json',card);return rows,card
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--approval',type=Path);args=parser.parse_args()
 rows,card=validate()
 if not args.approval:print(card);sys.exit()
 spec=read(args.approval)
 assert spec['holdout']==card['hash'] and spec['controller']==card['controller'] and spec['approval'] and spec['quality']['endpoint'] and spec['quality']['margin'] is not None
 # Prepare a queue for review, not a production release of the present pilot.
 for g in groups:
  pool=sorted([x for x in rows if x['group']==g],key=lambda x:int(x['n']))
  count=spec['counts'][g];assert 0<count<=len(pool)
  order=[sorted(a,key=lambda t:tag('confirmation'+t['question_id'])) for a in np.array_split(pool,4)]
  queue=[t for batch in itertools.zip_longest(*order) for t in batch if t is not None][:count]
  store(X/'private'/('future-'+g+'.json'),dict(freeze=spec,keys=[x['question_id']for x in queue],input_hash=[x['input_sha256']for x in queue],methods=card['methods']))
