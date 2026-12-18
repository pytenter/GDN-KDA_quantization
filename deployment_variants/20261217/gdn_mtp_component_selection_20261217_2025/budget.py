from plan_selection import *
import statistics
oldref=B.parent/'gdn_mtp_v3_multiref_20261216_2140'
obs={}
for g in bands:
 spec=[read(f)for q in (W/'out').glob(g+'-hi-*')for f in (q/'requests').glob('*.json')]
 ar=[read(f)for q in (oldref/'out').glob('ar-*-0')for f in(q/'requests').glob('*'+g+'*.json')]
 avg=lambda a:statistics.mean(v['seconds']for v in a)
 total=(19*avg(spec)+avg(ar))*64/3600
 obs[g]=dict(n_spec=len(spec),n_ar=len(ar),mean_s=avg(spec),mean_ar=avg(ar),natural_gpu_h=total)
prep=read(B/'in1/out/speed32-qualify-0-0/complete.json')
obs['pilot']={'checked':prep['requests'],'s_each':avg([read(f)for f in (B/'in1/out/speed32-qualify-0-0/requests').glob('*.json')]),'cap':64}
obs['assumptions']=dict(visible_lease_end=None,natural_gpu_h=sum(obs[g]['natural_gpu_h']for g in bands),aux_gpu_h=[6,14],dual_wall_h=[12,16],excludes='outages, lease expiry and repairs')
atomic_path=A/'budget.json'
save(atomic_path,obs)
print(obs)
