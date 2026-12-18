"""Build a new immutable run from R0 and training-only selection. Weights stay on the training machine."""
from build import *
from pathlib import Path
import subprocess
d=B/sys.argv[1]
assembly(d,True)
for f in ['controller.py','audit.py','PAPERS.md']:
 shutil.copyfile(N/f,d/f)
shutil.copyfile(W/'regression.json',d/'regression.json')
shutil.copyfile(B/'trained/summary.json',d/'fit.json')
shutil.copyfile(A/'training_price.json',d/'training_price.json')
# training weights are checked again separately by controller and all scheduler children
seal(d)
print('expected external weight digest',read(d/'fit.json')['selected']['sha256'])
