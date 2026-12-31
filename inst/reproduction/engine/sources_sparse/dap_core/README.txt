DAP author kernel and portable fallback
======================================

Original package: DAP 1.0, Tianying Wang and Irina Gaynanova.
Repository: https://github.com/irinagain/DAP
Reviewed commit: 72db37208da2360857fb70d026629e9b4571fcad
Original file: src/ProjWithS_standardized.c
Author attribution in the file: Irina Gaynanova, July 2017.
License in the original DESCRIPTION: GPL (>=2).
COPYING contains the complete GNU GPL version 2 text; the original package
also permits redistribution under later GPL versions.

The build script checks the original source file before compiling it.
From the reproduction directory run

    python engine/sources_sparse/dap_core/build.py

Use a C99 compiler such as GCC or Clang. Windows users can select MinGW-w64
with --cc. The script builds a shared library in this directory and records
its build manifest. The original C code uses variable-length arrays.

The paper uses the compiled DAP routine. If the library is missing or
cannot be loaded, methods_sparse_qda.py supports a Python implementation
of the block updates. Each DAP fit records its numerical backend.
