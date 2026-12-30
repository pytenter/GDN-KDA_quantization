from pathlib import Path
import os,sys,csv,json,hashlib,array,math
from collections import Counter,defaultdict
from statistics import geometric_mean as gm
def r(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ih(a):return hashlib.sha256(array.array('I',a)).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,sort_keys=True,indent=1)+'\n');t.replace(p)
