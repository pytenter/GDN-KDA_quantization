from shared import *
import math,sys
def compare(path,fresh):
 if sha(path)==sha(fresh):return
 if path.suffix!='.csv':raise ValueError('file mismatch '+str(path))
 old,new=map(rows,[path,fresh])
 for i,(a,b) in enumerate(zip(old,new,strict=True)):
  assert a.keys()==b.keys()
  for f in a:
   if a[f]==b[f]:continue
   assert math.isclose(float(a[f]),float(b[f]),rel_tol=1e-7,abs_tol=1e-8),(path.name,i,f,a[f],b[f])
def verify(d,o):
 for name in ['history.json','anchors.json','audit.json','REPORT.md','TABLES.md','training_costs.csv','live_preset.csv','choices.csv','fold_net.csv','calibration.csv','ordered_wall.csv','stage_profiles.csv','grade.csv','full_add.csv','full_stops.csv','early_vs_late.csv','by_prompt.csv','policy_contrasts.csv','paired_support.csv','price_comparison.csv','L1_discrimination.csv','streak.csv','oracle.csv','streak_policy.csv','increments.csv','labels.csv','fold_counts.csv','oracle_decisions.csv','anchors_measured.csv','within_prompt.csv','prompt_auc.csv','price_calibration.csv','retry_audit.csv','legacy_natural.csv']:
  compare(d/name,o/name)
 names=sorted(p.name for p in d.glob('T[1-9]_*.csv'))
 assert len(names)==9
 for n in names:compare(d/n,o/n)
 print('PASS 9 main tables + supporting files')
if __name__=='__main__':verify(*map(Path,sys.argv[1:]))
