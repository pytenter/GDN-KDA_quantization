"""Keep forensic traces and event sync outside formal speed runs."""
from pathlib import Path
import os

def install(arm,phase):
    import sparse
    from study import save_json
    from policies import install as install_policies
    from policies import RANK_EVIDENCE, report
    install_policies(arm,phase)
    previous=sparse.Selection
    if phase=="formal":
        from counters import Counter
        counter=Counter(os.environ["STAGE0_SPEC_EVIDENCE"])
        class Measured(previous):
            unit_path=None
            def start(self):
                super().start()
                pointer=self.folder/"current-unit"
                unit=Path(pointer.read_text().strip()) if pointer.is_file() else None
                if unit!=self.unit_path:
                    counter.reset(unit)
                    self.unit_path=unit

            def refresh(self,locations,cache,n,queries=None):
                before=self.refresh_count
                super().refresh(locations,cache,n,queries)
                if self.refresh_count!=before:
                    data=report()
                    counter.event(queries is not None,n,data.get("extra_cache_bytes",0),data.get("projection_bytes",0))
    else:
        class Measured(previous):
            unit_path=None
            def flush(self):
                path=self.unit_path
                if path is None:
                    report()
                    RANK_EVIDENCE.clear()
                    return
                payload=dict(initial=sum(r["phase"]=="prefill" for r in self.events),
                             decode=sum(r["phase"]=="decode" for r in self.events),
                             events=self.events,profile=self.measured_refresh,extra_cache_bytes=0)
                payload.update(report())
                payload["ranking_sources"]=RANK_EVIDENCE[:]
                RANK_EVIDENCE.clear()
                save_json(path/"refresh.json",payload)

            def start(self):
                self.flush()
                super().start()
                pointer=self.folder/"current-unit"
                self.unit_path=Path(pointer.read_text().strip()) if pointer.is_file() else None
                self.events=[]

            def refresh(self,locations,cache,n,queries=None):
                before=self.refresh_count
                super().refresh(locations,cache,n,queries)
                if self.refresh_count!=before:
                    self.events.append(dict(history=n,phase="prefill" if queries is not None else "decode"))
    sparse.Selection=Measured

