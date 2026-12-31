from controller104 import TAUS
REF='0.40'
OTHERS=[t for t in TAUS if t!=REF]
BLOCKS={b:[REF]+OTHERS[i::3] for i,b in enumerate("ABC")}
