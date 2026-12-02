"""Materialize the two opt-in kernels from the exact kernels used in the endpoint."""
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

BASES = {"gdn": "da17f6a88228c555d1d77e74e974724f3bcc03fd0fa54ea523a19ee5af2c5a56",
         "kda": "cd7eb92cce620d4bb8296b785f1c412ac155dad0eab9140072d9bddfafac7991"}
HERE = Path(__file__).resolve().parent


def build(dest):
    dest.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest) as scratch:
        for model, expected in BASES.items():
            source = HERE.parent / (model + "_fast_state.py")
            if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected reference kernel {source}")
            target = Path(scratch) / (model + "_candidate.py")
            subprocess.run(["patch", "-s", "-o", str(target), str(source),
                            "-i", str(HERE / (model + ".patch"))], check=True)
            compile(target.read_text(), str(target), "exec")
            target.replace(dest / target.name)
        sparse = Path(scratch)/"kda_sparse_candidate.py"
        subprocess.run(["patch","-s","-o",str(sparse),str(dest/"kda_candidate.py"),
                        "-i",str(HERE/"kda_sparse.patch")],check=True)
        compile(sparse.read_text(),str(sparse),"exec")
        sparse.replace(dest/sparse.name)
        grouped = Path(scratch)/"gdn_group_candidate.py"
        subprocess.run(["patch","-s","-o",str(grouped),str(HERE.parent/"gdn_fast_state.py"),
                        "-i",str(HERE/"gdn_group.patch")],check=True)
        compile(grouped.read_text(),str(grouped),"exec")
        grouped.replace(dest/grouped.name)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
