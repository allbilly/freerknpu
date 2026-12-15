# Contributing to FreeRKNPU

Keep changes focused on synchronous FP16 matmul. Explain the problem, the
smallest reproducer and the validation performed. Identify third-party
sources, license requirements and AI assistance; review submitted code yourself.

## Build and checks

`./scripts/ci_build.sh` configures, builds with `-Wall -Wextra -Werror`, runs
the tests, installs into `.ci/build/install` and checks C++ and C CMake consumers.
Configure `.ci/build` first to change `FREERKNPU_OPENMP` or the compiler. The
`runtime` test uses temporary files and simulated driver calls; an unavailable
physical driver is a skip, not evidence of hardware correctness.

Run `./scripts/ci_format.sh` (clang-format 18) for whitespace, conflict markers,
shell syntax and C++ formatting. `git config core.hooksPath .githooks` runs both
checks on commit.

## Hardware validation

For hardware changes, report the commit, board, kernel, driver, OpenMP setting
and the `scripts/ci_hardware.sh` result. Without `--driver`, it auto-detects
`rknpu` then `rocket`. Use stock Rocket for mainline validation. Compare with
the existing baseline; reserve `--save-baseline` for intentional baseline
updates. Include sanitizer and pinned llama.cpp results when relevant.

## llama.cpp

The downstream smoke test builds the pinned allbilly/llama.cpp fork against the
installed library, runs `test-backend-ops` and an F16 GGUF model:

```sh
./scripts/ci_llamacpp.sh --driver rknpu \
  --llama-dir ../freerknpu-llama \
  --model ../models/SmolLM2-135M-Instruct-F16.gguf
```

Omit `--llama-dir` to clone the pinned fork; `--build-only` skips hardware. The
backend supports F16 weights only; BF16, F32 and quantized models fall back to
CPU. It requires a clean checkout and at least nine passing `MUL_MAT` cases.
`--cpu-only` builds the same fork with `GGML_FREERKNPU=OFF` and records CPU
`llama-bench` numbers (pp512 and tg128); the hardware workflow runs it after the
performance gate.

Hardware CI runs build and correctness, llama.cpp, the clock-checked
performance gate, a CPU-only llama-bench and sanitized correctness, and uploads
the logs as artifacts.
