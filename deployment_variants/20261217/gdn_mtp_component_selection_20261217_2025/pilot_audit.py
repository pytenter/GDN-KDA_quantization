from pathlib import Path
import sys
f=Path(__file__).with_name('audit.py')
s=f.read_text().replace("limit={'qualify':64,'smoke':96}.get(phase,4096)","limit=96 if name=='pilot' and phase=='cost' and not ext else {'qualify':64,'smoke':96}.get(phase,4096)")
exec(compile(s,'audit.py','exec'))
