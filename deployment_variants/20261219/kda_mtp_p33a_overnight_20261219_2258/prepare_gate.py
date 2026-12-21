from pathlib import Path
from runner import read,put
import ledger as a,time
def main():
 d=Path('ops/qual02')
 assert (d/'source.sha').read_bytes()==Path('source.sha').read_bytes()
 assert read(d/'pass.json')['ok'] and (d/'exit.rc').read_text().strip()==Path('ops/qual02.rc').read_text().strip()=='0'
 assert Path('results/alignment.csv').is_file()
 put('ops/ok/qual',dict(attempt='qual02',ts=time.time()))
 if not Path('ops/failures.jsonl').exists():
  import supervise as s
  s.incident('qual','qual01','OF1 diagnostic requested hidden in baseline without capture, KeyError; repaired with preset-only check; qual02 passed')
