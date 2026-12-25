"""Compute the point estimates and intervals again from shareable counts and clocks."""
import math,sys,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from plan import *
from score import summarize
from recheck import independently
def main(root):
    rows=csvread(root/'paired_times.csv')
    expected=csvread(PACK/'jobs.csv')
    for r,j in zip(rows,expected,strict=True):
        need(all(r[k]==v for k,v in j.items()),'job order')
    stats=summarize(rows)
    independently(rows,stats)
    for k,values in stats.items():
        stored=csvread(root/'tables'/(k+'.csv'))
        for a,b in zip(stored,values,strict=True):
            need(set(a)==set(b),'columns')
            for col,v in b.items():
                if a[col]==str(v):continue
                need(math.isclose(float(a[col]),float(v),rel_tol=1.e-8,abs_tol=1.e-7),f'{k}: {col}')
    print('PASS: timing tables and pointwise bootstrap intervals. No token-level data included.')
if __name__=='__main__':
    main(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else PACK)
