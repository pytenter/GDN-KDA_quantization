"""Standalone re-aggregation, from frozen per-action decisions. Python + NumPy."""
from pathlib import Path
import shutil,os,csv,math
from base import *
assert PORTABLE, "Run rebuild.py in the extracted bundle. In the original checkout use run.sh."
for name in ['panel.npz','policy.npz','survival.npy']:
    shutil.copy2(ROOT/'data'/name,Z/name)
for p in (ROOT/'data/cache').glob('*.json'):
    shutil.copy2(p,Z/'cache'/p.name)
from metrics import main
main()
for name in ('table1','table2','table3','table4','table5','paired','cost_curve','events'):
    r=rows(ROOT/f'results/{name}.csv')
    a=rows(O/f'{name}.csv')
    assert len(r)==len(a)
    for x,y in zip(r,a):
        for k in x:
            if x[k]!=y[k]:
                assert math.isclose(float(x[k]),float(y[k]),rel_tol=1e-7,abs_tol=1e-8),(name,k,x[k],y[k])
    print(name,len(r),'verified')
print('Recalculated in recalculated/results. Original bundle is untouched.')
