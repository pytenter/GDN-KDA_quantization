"""For live status only. Uses historical per-prompt M1 times only as a remaining work predictor."""
import csv,os,sys,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
old={x['key']:float(x['seconds']) for x in csv.DictReader(open(Path(os.environ['O'])/'data/4B/requests.csv'))if x['method']=='linear11'}
jobs=list(csv.DictReader(open(R/'plan/jobs_384.csv')))
cur=json.loads(sys.stdin.read())
for i in '01':
 j=[q for q in jobs if q['gpu']==i and q['model']=='4B']
 obs=[q for q in j if q['job_id']in cur];todo=[q for q in j if q not in obs]
 elapsed=sum(cur[q['job_id']] for q in obs);expected=sum(old[q['key']] for q in obs)
 scale=(elapsed+120)/(expected+120)
 print(i,len(obs),round(scale,3),round(sum(old[q['key']]for q in todo)*scale/60,1))
