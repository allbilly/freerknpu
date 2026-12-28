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
The hook also requires CMake 3.24+ to check offline that the frozen adapter's
0.3.0 request selects the staged 0.4 package through the test provider.

## Test on a board

On an RK3588 board, use `rknpu` for the vendor kernel or `rocket` for mainline:

```sh
sudo scripts/clock_pin.sh
./scripts/ci_hardware.sh --driver rknpu
```

Include the board, kernel, driver, OpenMP setting and test results in your PR.
For performance changes, compare against the existing baseline.
The gate compares the minimum of three runs with the baseline plus 10%.
Each over-limit shape gets one more set of three runs in the same weight mode.
The initial results and retry logs are retained. Clock, coverage, metadata and
execution failures stop the check immediately. Baseline saves never retry.

### Switching Rocket modules

[Build and load the desired Rocket module](docs/rocket.md) before starting CI.
Keep it loaded for the whole job.
CI uses `rocket-stock` when the module has no `rocket_npu_clk_hz` parameter
and `rocket-patched` when it does. A patched module with the parameter set
to zero still needs the configured fixed clock (1 GHz by default) to pass.
Stock Rocket uses the board's assigned rate. Both use the same `rocket` runner.

Patched Rocket CI requires `rocket_retain_vm=1 rocket_sync_batch=1`
(tested with `rocket_driver` revision `ee750f36c88a876274a1a7750d77822ae3851ba9`).
Before pushing, run `bash scripts/ci_rocket_preflight.sh` as the runner user
on the patched board. This read-only check verifies both parameters, the
requested clock and the loaded build ID against the runner baseline.
CI repeats the check before compilation and requires the adapter to
default to NPU decode and complete synchronous batches in tg128. Older
patched modules remain usable locally with scheduled submission.

The gate reads `$HOME/.local/state/freerknpu/<profile>.tsv` on the runner.
The vendor profile remains `rknpu`. The old `rocket.tsv` is left untouched.
The first run for each Rocket profile needs a maintainer to dispatch `hardware`
on the default branch with `save_baseline` set to `rocket-stock` or
`rocket-patched` to match the loaded module. Repeat after switching modules
to initialize the other profile. A mismatch fails without saving.
`none` compares only; `rknpu` updates only the vendor; `both` updates the
vendor and the loaded Rocket profile. Each board publishes its own baseline
only after its checks succeed. Normal runs still reject a changed kernel,
module identity or configured rate within a profile.

Local `scripts/ci_hardware.sh --driver rocket --save-baseline` only writes
`.ci/perf-baseline-<profile>.tsv`. It does not publish runner state.

The board scripts share an advisory lock at `/run/lock/freerknpu-board`.
For other local builds or benchmarks on the same board, run
`source scripts/board_lock.sh` inside a subshell with the command.
The lock is released when the subshell and its children exit.

## Test llama.cpp integration

Run `./scripts/ci_llamacpp.sh --build-only` to check the latest `freerknpu` branch of `allbilly/llama.cpp`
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
version. The development adapter requests 0.4.0 directly. Only the pinned
baseline and frozen PR revisions use the CMake 3.24+ dependency provider
to test their 0.3.0 request against 0.4.0. The provider is never
installed. Use separate install prefixes for the two minor versions.
Put CMake 3.24+ on PATH for adapter checks. The hardware workflow checks
the runner's CMake before the build. Ubuntu 22.04 ships CMake 3.22, which
ignores the provider and can select an unrelated 0.3.x installation.
If Linuxbrew supplies CMake, run `source scripts/ci_toolchain.sh` before
local builds. The hook and hardware workflow do this automatically so Ubuntu
GCC uses the system linker and OpenMP runtime.
Change `BASELINE` in `.github/workflows/build.yml` when deliberately adopting a
new regression baseline. Keep README measurements tied to the tested revision.

## Open a pull request

Describe the problem, the smallest reproducer and the checks you ran.
Identify third-party sources, license requirements and any AI assistance.
Review all submitted code yourself.

## After you open the pull request

Hosted CI skips branch pushes and pull requests that change only files under
`docs/`, Markdown files (`*.md`) anywhere in the repository, or both.
Any other changed file triggers CI.
Pushes to any branch in
`allbilly/freerknpu`, including `main`, are eligible for hardware testing.
Pull requests, fork pushes, tags and branch deletions do not request hardware.

Hosted ARM64 runners test shared and static builds with GCC and Clang,
run sanitizers and check llama.cpp compatibility. One x86-64 GCC shared
build checks portability. Only the RK3588 boards run NPU tests.

For FreeRKNPU `MUL_MAT`, `scripts/ci_ggml_ops.sh` runs the five plain
single-output shapes (`M=N=1`, `K=1,2,3,5,8`) through ggml with exact
FP16-input references. A nearly cancelling dot product can make the
normalized error against FP32 activations arbitrarily large. The scalar
test checks rounding, cancellation and ordinary products without retries.
The hardware summary reports a deterministic reproduction of the `1×1×2`
precision limitation: weights `[0.5, 0.5]`, activations `[0.5, -0.5003662109375]`.
The FP32 comparison exceeds the upstream NMSE threshold (0.0625 vs 0.0005)
and is informational. A mismatch against the FP16 reference fails the job.
All other cases use `test-backend-ops` with its original tolerances.

Hosted CI builds the current runtime against the baseline, frozen PR
`a55757e`, and the resolved `freerknpu` tip. Both boards receive the
baseline and development SHAs.
Review every commit link in the candidate summary and any changes to the
pushed branch's workflows and scripts before approving. Both boards run full
integration on the resolved tip and `--ops-only` on a distinct baseline. That smoke
test reuses the runtime install and has separate build and log paths.

A push to llama.cpp alone does not trigger FreeRKNPU CI. A daily hosted job
builds the latest adapter against the default runtime branch, including a
consumer of installed static ggml. It does not occupy either board.
On each board, CI runs backend tests and F16 inference with `GGML_NATIVE=ON`
and `GGML_BACKEND_DL=OFF`, then with `GGML_NATIVE=OFF` and `GGML_BACKEND_DL=ON`.
The benchmark and perplexity builds keep both options on. `FREERKNPU_PROFILE=1`
records successful matmuls and driver submissions per device, including warmup.
CI requires positive counts for NPU runs and explicit zero counts for CPU
decode with the FreeRKNPU plugin loaded.

On approved hardware runs, the paired benchmark uses SmolLM2-135M-Instruct-F16
for pp512 and tg128. Both boards run pp512 with FreeRKNPU and CPU-only.
For tg128, both run FreeRKNPU with single rows on CPU, then on NPU, then
the CPU-only baseline. CI probes the adapter's single-row default and uses
that policy for the matching run. The `rocket-patched` job label alone
does not establish synchronous decode support. The NPU sample reports
completed synchronous batches and scheduled fallbacks when supported.

Both boards also run `bash scripts/ci_whisper.sh rocket` (use `rknpu` on the
vendor board) after Vulkan. Run `scripts/ci_build.sh` first for the release
install. Each workflow resolves upstream whisper.cpp `master` once before
approval. Both boards build that revision unchanged and report its full SHA.
Local runs follow `master` unless `WHISPER_COMMIT` specifies a full SHA.
The separate dynamic FreeRKNPU plugin from llama.cpp PR #35856 at `e1970a9`
uses the test dependency provider for the PR's 0.3.0 request. Its archive and the
base.en model are checksum-verified under `~/.cache/freerknpu/whisper`.

The same `whisper-cli` transcribes `samples/jfk.wav` on CPU and then with
`GGML_BACKEND_PATH` pointing to the plugin. Both must match the reference
words ignoring case, punctuation and spacing. The second run must record
matmuls and submissions on the requested driver. Encode and total times are
single samples on cores 4–7, with no performance threshold.

After CPU/NPU measurements, both boards run `scripts/ci_vulkan.sh` with the
matrix driver. It uses the paired build's llama-bench and builds the Vulkan
plugin from the same adapter SHA. Each run extracts its dependencies into
a temporary directory under `.ci` and selects the Vulkan driver for that
step only. It does not install packages or replace system drivers.

| Runner | Requirements | Vulkan driver | pp512 |
| --- | --- | --- | --- |
| `rocket` | Panthor render node, Vulkan headers and loader, pinned Ubuntu arm64 Mesa and shaderc packages via APT | PanVK 26.2.4 | `-ub 8` to avoid allocation failures |
| `rknpu` | `/dev/mali0` access, Jammy arm64 `libvulkan1=1.3.204.1-2` via APT, GitHub downloads | Arm g29p1-11eac1 revision 21 | `-ub 512` |

For adapters with a Shaderc source manifest, both boards verify its archive
checksums and extract the sources with GNU tar. The Vulkan step records free
space and inode counts before setup and before cleanup.
The vendor step verifies SHA-256 checksums for the downloaded G610 library
and Vulkan headers before use. Both boards require the expected Mali-G610
driver, 31/31 layers offloaded and flash attention enabled. The summary
reports one warmed sample each for pp512 and tg128 (`-ub 512` requested for
generation), even on three-round runs. The same table shows FreeRKNPU and
Vulkan against the CPU-only control for each workload. Vulkan speedup uses
the median CPU-only rate. If Vulkan fails or is skipped, the table still
shows the paired results. GPU speed has no regression threshold.
The `.ci/llama-vulkan-*.log` artifacts include the device list, clock checks
and raw output. The Arm driver writes release banners into the JSON stream;
the parser ignores only lines matching the expected banner.

Every hardware run, including feature-branch pushes, compares CPU and
FreeRKNPU perplexity on the first 100 512-token chunks of the checksum-verified
WikiText-2 raw test split. Use these results in the PR description.
The check requires `curl`, `unzip` and Python 3. Missing or invalid estimates
fail, as does an absolute difference above 1% of CPU perplexity. A separate
check compares 16 greedy token IDs with forced NPU placement against CPU-only.

Routine runs measure one paired round. Select `three_rounds` on manual
hardware dispatch for median throughput, min–max range and median paired
speedup. CPU results under thermal limits are indicative. Before replacing
a runner baseline, CI archives its original bytes under
`~/.local/state/freerknpu/history/` by profile and SHA-256.
Run `bash tests/ci_perf.sh` and `python3 tests/ci_quality.py` without hardware.

After the paired build, reproduce the perplexity check locally with:

```sh
bash scripts/ci_ppl.sh rknpu /path/to/SmolLM2-135M-Instruct-F16.gguf 100
```

Each board keeps the checksum-verified model and a 160 MB compiler cache
under `~/.cache/freerknpu`. Builds still start from clean checkouts and
link against the current FreeRKNPU install. The compiler cache uses a
checksum-pinned job-local ccache binary. If the download is unavailable,
the job continues with normal compilation.
For manual hardware runs on the default branch, the maintainer can supply
`llama_commit` or let the candidate resolve the branch tip before approval.

After the backend merges upstream, set the `FREERKNPU_RELEASE_SHA` repository
variable to the full commit of a compatible release containing the integration
script. This switches the daily hosted build to `ggml-org/llama.cpp`
master. Update the variable on release. Clear it to resume fork checks.

The maintainer merges only the commit that passed both boards. If you rebase
your branch, tell the maintainer, because the approval covers the old SHA.
