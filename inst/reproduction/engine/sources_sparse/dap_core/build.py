"""Optional portable build of the unmodified GPL>=2 DAP author C kernel.

Run: python sources_sparse/dap_core/build.py
On Windows use a C99-capable MinGW-w64 GCC toolchain. No build is required
for correctness: methods_sparse_qda.py has a verified Python solver for the
same objective and reports the backend in every fit diagnostic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
AUTHOR_SOURCE_SHA256 = 'bd3f5f346817d0cf45ed562278a6c1968d37a655a5050b534d9f2b97ede67d55'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', help='C compiler executable; defaults to CC, then GCC/Clang/cc.')
    args = parser.parse_args()
    source = ROOT/'ProjWithS_standardized.c'
    actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual_hash != AUTHOR_SOURCE_SHA256:
        raise SystemExit('Author C source differs from the archived, reviewed version; build stopped.')
    compiler = args.cc or os.environ.get('CC')
    if compiler is None:
        names = ('gcc', 'clang') if sys.platform == 'win32' else ('cc', 'gcc', 'clang')
        compiler = next((shutil.which(name) for name in names if shutil.which(name)), None)
    if compiler is None:
        raise SystemExit('No C99 compiler found. The Python fallback remains available without compiling.')
    suffix = '.dll' if sys.platform == 'win32' else '.dylib' if sys.platform == 'darwin' else '.so'
    output = ROOT/('dap_author_core'+suffix)
    options = ['-O3', '-std=c99']
    if sys.platform == 'darwin':
        options += ['-dynamiclib', '-fPIC']
    elif sys.platform == 'win32':
        options += ['-shared', '-Wl,--export-all-symbols']
    else:
        options += ['-shared', '-fPIC']
    command = [compiler, *options, str(source), '-o', str(output), '-lm']
    subprocess.run(command, check=True)
    manifest = dict(source_sha256=actual_hash,
                    author_commit='72db37208da2360857fb70d026629e9b4571fcad',
                    command=command, platform=platform.platform(),
                    output=output.name,
                    output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    source_unmodified=True, license='GPL-2.0-or-later')
    (ROOT/'build_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
