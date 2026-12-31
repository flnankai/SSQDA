"""Build optional CPU kernels for the graph and QUADRO solvers."""
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    src = Path(__file__).resolve().parent / "correlated400"
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise SystemExit("Set CC to the path of a C11 compiler, or use the Python backends.")
    suffix = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    flags = ["-std=c11", "-O3", "-ffp-contract=off"]
    flags.extend(["-dynamiclib" if sys.platform == "darwin" else "-shared"])
    if os.name != "nt":
        flags.append("-fPIC")
    for name in ("graph_prox", "quadro_prox"):
        subprocess.run([cc, *flags, name + ".c", "-o", name + suffix, "-lm"],
                       cwd=src, check=True)


if __name__ == "__main__":
    main()
