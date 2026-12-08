# Export and recompute the matrix

Export from the experiment checkout on the server. Supply a fresh destination
outside the active run directory.

```bash
python -B export_results.py "$run" "$snapshot"
cd "$snapshot"
python3 -B source/matrix.py . --summary
```

The exporter reruns the matrix's receipt checks and takes the newest eligible
receipt for each planned repeat. It retains the newest closed failure or a
pending manifest when a verified timing is unavailable. The snapshot includes
`summary.json`, `timing.csv` and `tables.md` ready to inspect. The copied
source under `source/` makes the same summary command available after transfer
to an offline laptop. Pending, blocked and failed rows remain visible.

Successful attempts carry their original manifest, timings and exit files.
Failure excerpts contain up to six bounded lines and bind to the original
exit file by SHA-256. Diagnostic kernel calls are grouped by their execution
path, candidate position and author step/flush identity. The grouped records
sum actual active rows, W16 boundary heads and resets. The export records
source hashes for the summarized qualification evidence, plus hashes for the
server-side greedy traces referenced by engine replay reports. The full
worker logs, generated trajectories and model files stay on the server.
