# Contributing to FreeRKNPU

Start a branch from `main` and keep each pull request focused on one change
to synchronous FP16 matrix multiplication. You can run the build and unit
tests without an RK3588 board.

## Run the local checks

Install the [build dependencies](README.md#quick-start) and clang-format 18.
From the repository root, run:

```sh
./scripts/ci_format.sh
./scripts/ci_build.sh
```

The build tests the runtime and checks that C and C++ programs can use the
installed library. Tests for unavailable drivers are skipped. To run both
scripts before each commit, use `git config core.hooksPath .githooks`.

## Test on a board

On an RK3588 board, use `rknpu` for the vendor kernel or `rocket` for mainline:

```sh
sudo scripts/clock_pin.sh
./scripts/ci_hardware.sh --driver rknpu
```

Include the board, kernel, driver, OpenMP setting and test results in your PR.
For performance changes, compare against the existing baseline.

## Test llama.cpp integration

Run `./scripts/ci_llamacpp.sh --build-only` to check the pinned adapter
without hardware. On a board, use an F16 model to test native and dynamic
backend loading, matrix multiplication and inference:

```sh
./scripts/ci_llamacpp.sh --driver rknpu \
  --llama-dir ../freerknpu-llama \
  --model ../models/SmolLM2-135M-Instruct-F16.gguf
```

Use a clean checkout at the pinned commit or omit `--llama-dir` to fetch it.
For a CPU-only comparison, replace `--driver rknpu` with `--cpu-only`.

If the adapter needs a change, test and publish it in
[allbilly/llama.cpp](https://github.com/allbilly/llama.cpp) first.
Match its exact `find_package` version to the runtime version. Update
`llama_commit` and the README measurements in the same commit.

## Open a pull request

Describe the problem, the smallest reproducer and the checks you ran.
Identify third-party sources, license requirements and any AI assistance.
Review all submitted code yourself.

## After you open the pull request

Hosted CI runs on pushes and pull requests. Hardware testing on both boards
starts only after the maintainer approves it for the exact commit under
review, so a pull request does not run hardware tests by itself. Pull
requests from a fork do not reach the boards at all. The maintainer pushes
the reviewed commit to a branch in this repository first.

The maintainer merges only the commit that passed both boards. If you rebase
your branch, tell the maintainer, because the approval covers the old SHA.
