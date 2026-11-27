#!/usr/bin/env bash
# Four runtimes: baseline SIMD128 and relaxed SIMD, each as a single-thread build (own memory) and a threads build
# (imported shared memory, atomics) for pages that are cross-origin isolated.
set -euo pipefail
cd "$(dirname "$0")/.."
flags=(--target=wasm32 -O3 -nostdlib -ffreestanding -ffp-contract=off -mbulk-memory -msimd128 -Wall -Wextra "$@"
  -Wl,--no-entry -Wl,--max-memory=4294901760)
single=(-Wl,--export-memory -Wl,--export=__heap_base -Wl,--initial-memory=1048576)
threads=(-matomics -Wl,--shared-memory -Wl,--import-memory -Wl,--export=__heap_base -Wl,--export=__stack_pointer -Wl,--initial-memory=2097152)
clang "${flags[@]}" "${single[@]}" runtime/echo.c -o web/franok.wasm
clang "${flags[@]}" "${single[@]}" -mrelaxed-simd runtime/echo.c -o web/franok-relaxed.wasm
clang "${flags[@]}" "${threads[@]}" runtime/echo.c -o web/franok-threads.wasm
clang "${flags[@]}" "${threads[@]}" -mrelaxed-simd runtime/echo.c -o web/franok-relaxed-threads.wasm
