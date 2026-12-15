# Contributing to FreeRKNPU

Keep changes focused on synchronous FP16 matmul. Explain the problem, the
smallest reproducer and the validation performed. Identify third-party
sources, license requirements and AI assistance; review submitted code yourself.

## Branch to main

1. Branch from `main`. Run `scripts/ci_format.sh`, `scripts/ci_build.sh` and
   `scripts/ci_llamacpp.sh` (see below). On a board, pin clocks with
   `sudo scripts/clock_pin.sh` and run `scripts/ci_hardware.sh --driver rknpu`
   or `--driver rocket` for its kernel.
2. Push the branch and open a PR. `build.yml` runs on pushes and PRs. Agents
   stop here. Never push unverified changes to `main` or administer runners.
3. A green branch push in this repository starts `hardware.yml` from `main`.
   In **Actions > hardware**, review the candidate SHA in the run title and
   summary, including any scripts it changes. Choose **Review deployments**
   and approve `hardware` once. PR and fork runs cannot start these jobs.
4. Both boards must pass on that SHA: `rknpu` on vendor Linux 6.1 and `rocket`
   on mainline Linux 6.18. Each label selects the host and the driver. A skip
   is a failure. Check both even for a driver-specific change.
5. After hosted and hardware checks pass, fast-forward `main` to the tested
   SHA (`git merge --ff-only <tested-sha>` on current `main`). If rebasing or
   changing the branch creates a new SHA, repeat the checks and approval.

### One-time setup

Create **Settings > Environments > hardware** with a required maintainer
reviewer. Allow `main` only: the controller runs there and checks out the
approved branch SHA. Allow self-review if the same person pushes and approves.
Restrict the runner group to `allbilly/freerknpu/.github/workflows/hardware.yml@refs/heads/main`.
Labels route jobs; they do not restrict access. If workflow restrictions are
unavailable, isolate the boards in a trusted runner repository before granting
branch write access. Keep clocks pinned on both hosts.

The controller must be on `main` before it can receive `workflow_run` events.
After the first successful branch run, require the `hardware / both boards`
status on `main`. Use **Run workflow** on `main` only for retesting it or
intentionally replacing baselines. Never add a `pull_request` trigger here.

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
CPU. It requires a clean checkout, at least 86 passing `MUL_MAT` cases and
a dynamic build that loads the plugin and runs `MUL_MAT`.
`--cpu-only` builds the same fork with `GGML_FREERKNPU=OFF` and records CPU
`llama-bench` numbers (pp512 and tg128); the hardware workflow runs it after the
performance gate.

Test and publish adapter fixes in `allbilly/llama.cpp` first. Never patch the
pinned checkout. Match the runtime `project` version to the adapter's exact
`find_package` version. Run the local integration check and commit the
`llama_commit` pin and fresh README measurements together.

Hardware CI runs the clock-checked performance gate before llama.cpp.
A failed gate still fails the job. Sanitizers and log uploads run even if a
previous check fails.
