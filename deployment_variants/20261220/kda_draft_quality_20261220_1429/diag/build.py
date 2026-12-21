from pathlib import Path
def write(name,edits):
 a=Path('src')/name
 s=a.read_text()
 for old,new in edits:
  assert old in s,old;s=s.replace(old,new)
 (Path('diag')/name).write_text(s)
write('runner.py',[
 ("   target_runner.append(r)","   target_runner.append(r)\n   import causal_probe;causal_probe.cap.install(r.model)"),
 ("   o=native(s,b,*args,**kw)","   import causal_probe\n   causal_probe.cap.before(b)\n   o=native(s,b,*args,**kw)\n   causal_probe.cap.after(b)")])
write('single.sh',[('PYTHONPATH="$PWD/src:', 'PYTHONPATH="$PWD/diag:$PWD/src:'),
 ('source.tgz" src','source.tgz" src diag'),('sha256sum src/*.py','sha256sum diag/*.py src/*.py'),('src/runner.py','diag/runner.py'),('src/dflash_adapter.py','diag/kv_compare.py')])
