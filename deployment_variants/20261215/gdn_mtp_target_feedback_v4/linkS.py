from pathlib import Path
from prepare import read,file_hash
from plan import write
import sys,os,shutil,pandas as pd
t=sys.argv[1];out='selection'
if t=='probe':out='try'
folder=Path("fit")/out;folder.mkdir(exist_ok=True,parents=True)
def duplicate(a,b):
    if b.exists():assert file_hash(a)==file_hash(b)
    else:shutil.copy2(a,b)
for x in Path('analysis').glob(t+'*'):
    if x.is_file() and x.name!=t+"-cv.csv": duplicate(x,x.with_name(x.name.replace(t,out,1)))
for x in Path('fit').glob(t+'-*'):duplicate(x,x.with_name(x.name.replace(t,out,1)))
duplicate(Path('fit')/t/'shuffled.npz',folder/'shuffled.npz')
duplicate(Path('checks')/(t+'-examples.json'),Path('checks')/(out+'-examples.json'))
metrics=pd.read_csv('analysis/'+t+'-screen.csv')
scores=metrics.groupby('model').brier.mean()
bestD=min(['D','match','compactD'],key=scores.get)
bestR=min(['F','cal','compactR','compactL','lean'],key=scores.get)
best=min([bestD,bestR],key=scores.get)
write(folder/'origin.json',dict(title=t,p0=file_hash(Path('analysis')/(t+'.npz')),D=bestD,F=bestR,selected=best))
write(folder/'matched-parent.json',best)
print(t,bestD,bestR,best)
