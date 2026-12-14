# Contributing to FreeRKNPU

Keep changes focused on synchronous FP16 matmul. Explain the problem, the
smallest reproducer and the validation performed. Identify third-party
sources, license requirements and AI assistance; review submitted code yourself.

Run `scripts/ci_format.sh` (clang-format 18) and `scripts/ci_build.sh`.
The latter builds, tests, installs into `.ci/build/install` and runs a CMake
consumer. The `runtime` test uses temporary files and simulated driver calls.
An unavailable physical driver is a skip, not evidence of hardware correctness.

For hardware changes, report the commit, board, kernel, driver, OpenMP setting
and `scripts/ci_hardware.sh --driver rocket` or `--driver rknpu` result.
Use stock Rocket for mainline validation. Compare with the existing baseline;
reserve `--save-baseline` for intentional baseline updates. Include sanitizer
and pinned llama.cpp results when relevant. See [validation notes](docs/rocket-stock-validation.md).
