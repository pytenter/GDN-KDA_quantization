"""Read only the old 64 high-entropy development prompts and the lookup panel columns."""
from common import *
import gzip
y=R.parent/'gdn_mtp_v3_multiref_20261216_2140'
for filename,cols in [('P3_raw','key group source plan m rep n t k common prefix state out_sha cand_sha'),('P3_receipts','key group m rep device n t finish length h input_sha256'),('P1_raw','key group source rep plan m k n t'),('P2_checks','key group source rep plan terminal cand_across out_across common_L same_candidate same_out')]:
 fields=cols.split()
 with gzip.open(R/('old_'+filename+'.csv.gz'),'wt') as out,(y/(filename+'.csv')).open() as f:
  w=csv.DictWriter(out,fieldnames=fields,lineterminator='\n');w.writeheader()
  for v in csv.DictReader(f):
   if filename=='P1_raw' and v['m']not in ['lean','svip-tuned']+FX:continue
   w.writerow({col:v[col]for col in fields})
