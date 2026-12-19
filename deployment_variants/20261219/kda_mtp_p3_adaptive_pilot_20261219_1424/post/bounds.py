"""Why are the deeper depths reachable or unreachable? Only depends on the fitted controller."""
from report import read,save,js
import numpy as np
import sys
from pathlib import Path
def main(d):
 q=js(d/'models.json');result=[]
 for f,model in q.items():
  head={k:np.asarray(v) for k,v in model['heads']['1'].items()}
  # First decision uses one bounded probability. A sigmoid of an affine function
  # of its clipped standard score reaches its maximum at one of the two ends.
  z=np.clip((np.array([[0.],[1.]])-head['mean'])/head['std'],-12,12)
  p=1/(1+np.exp(-(z@head['w']+head['b'])))
  bound=p[:,2].max()
  for band,m in model['cost'].items():
   marginal=np.diff(m['charge']);assert np.ptp(marginal)<1e-8
   need=marginal.min()
   cut=head['mean'][0]+head['std'][0]*(np.log(need/(1-need))-head['b'][1])/head['w'][0,1]
   at=1/(1+np.exp(-((cut-head['mean'][0])/head['std'][0]*head['w'][0]+head['b'])))
   assert at[0]>=at[1] and np.all(head['w'][0,:2]>0)
   result.append(dict(fold=f,band=band,third_max=bound,third_needed=need,margin=bound-need,stop1_p_cutoff=cut,can_continue_after_1='no' if bound+1e-4<need else 'undetermined'))
 save(d/'first_bounds.csv',result)
 print('bounds',len(result))
if __name__=='__main__':main(Path(sys.argv[1]))
