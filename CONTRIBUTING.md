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

Run `./scripts/ci_llamacpp.sh --build-only` to check the latest `freerknpu-pr1` branch of `allbilly/llama.cpp`
without hardware. On a board, use an F16 model to test native and dynamic
backend loading, matrix multiplication and inference:

```sh
LLAMA_COMMIT=$(git -C ../llama.cpp rev-parse HEAD) \
  ./scripts/ci_llamacpp.sh --driver rknpu \
  --llama-dir ../llama.cpp \
  --model ../models/SmolLM2-135M-Instruct-F16.gguf
```

Use a clean checkout or omit `--llama-dir` to fetch the selected commit.
Set `LLAMA_COMMIT` to a full 40-character SHA to reproduce an earlier run.
For a CPU-only comparison, replace `--driver rknpu` with `--cpu-only`.

If the adapter needs a change, test and publish it in
[allbilly/llama.cpp](https://github.com/allbilly/llama.cpp) first.
CMake accepts patch releases in the same minor series starting at the requested
version. Keep the adapter's minimum at 0.3.0 while it uses only that API.
Change `BASELINE` in `.github/workflows/build.yml` when deliberately adopting a
new regression baseline. Keep README measurements tied to the tested revision.

## Open a pull request

Describe the problem, the smallest reproducer and the checks you ran.
Identify third-party sources, license requirements and any AI assistance.
Review all submitted code yourself.

## After you open the pull request

Hosted CI runs on pushes and pull requests. Pushes to any branch in
`allbilly/freerknpu`, including `main`, are eligible for hardware testing.
Pull requests, fork pushes, tags and branch deletions do not request hardware.

Hosted CI builds the current runtime against the baseline and the resolved
`freerknpu-pr1` tip, once per distinct SHA. Both boards receive those SHAs.
Review every commit link in the candidate summary and any changes to the
pushed branch's workflows and scripts before approving. Both boards run full
integration on the baseline and `--ops-only` on a distinct tip. That smoke
test reuses the runtime install and has separate build and log paths.

A push to llama.cpp alone does not trigger FreeRKNPU CI.
For manual hardware runs on the default branch, the maintainer can supply
`llama_commit` or let the candidate resolve the branch tip before approval.

After the backend merges upstream, set the `FREERKNPU_RELEASE_SHA` repository
variable to the full commit of a compatible release containing the integration
script. This enables the separate daily hosted build against `ggml-org/llama.cpp`
master. Update the variable on release. Clear it to disable the job.

The maintainer merges only the commit that passed both boards. If you rebase
your branch, tell the maintainer, because the approval covers the old SHA.
