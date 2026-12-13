"""Expose the already qualified timed round without editing its implementation."""

from argparse import ArgumentParser
from pathlib import Path


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    source=a.original.read_text()
    needle="def install(plan, output: Path, qualification, collector=None):"
    assert source.count(needle)==1 and source.rstrip().endswith('instrument_graph(EAGLEDraftExtendCudaGraphRunner,"extend")')
    source=source.replace(needle,needle.replace("collector=None","collector=None, runtime_factory=None"))
    source=source.rstrip()+"\n    if runtime_factory is not None:\n        runtime_factory(apply,run_round,extend)\n"
    compile(source,str(a.destination),"exec")
    a.destination.write_text(source)
