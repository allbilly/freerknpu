# FreeRKNPU

FreeRKNPU runs FP16 matrix multiplication on the Rockchip RK3588 NPU from C or
C++. It supports the vendor `rknpu` driver and the mainline `rocket` driver,
needs no proprietary RKNN runtime or Mesa userspace, and has no CPU fallback.

Execution requires AArch64 Linux on RK3588 or RK3588S and device access.
Stock Rocket targets the Linux 6.18 UAPI. The C API may change.

## Quick start

On Debian or Ubuntu:

```sh
sudo apt-get update && sudo apt-get install -y libdrm-dev
# System-wide install: omit -DCMAKE_INSTALL_PREFIX and run install with sudo.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build -j "$(nproc)"
(cd build && ctest --output-on-failure)
cmake --install build
```

CTest skips unavailable drivers; run the test directly on the RK3588:

```sh
build/test-matmul rknpu
```

- Exit 0: the device passed. Exit 77: the driver was unavailable.
- Static library: configure with `-DBUILD_SHARED_LIBS=OFF`.
- CMake consumers: set `CMAKE_PREFIX_PATH` to the install prefix, then
  `find_package(freerknpu 0.1.0 CONFIG REQUIRED)` and link
  `freerknpu::freerknpu`. The package currently requires an exact version.

## Use

The [C API](include/freerknpu.h) computes `C = A W^T` synchronously.

| Array | Dimensions | Element type        |
| ----- | ---------- | ------------------- |
| A     | M × K      | `uint16_t` binary16 |
| W     | N × K      | `uint16_t` binary16 |
| C     | M × N      | `float`             |

M is 1 to 512. N and K are multiples of 32 from 32 to 4096. Functions return
0 or a negative errno. Invalid shapes return `-EINVAL`, nonfinite inputs
`-ERANGE`.

```c
#include <freerknpu.h>
#include <stdio.h>

int main(void) {
    struct freerknpu_device *device;
    int rc = freerknpu_open(&device, "rknpu");
    if (rc)
        return 1;

    uint16_t a[32] = {0x3c00};      // 1, then zeros
    uint16_t w[32 * 32] = {0x3800}; // 0.5, then zeros
    float c[32];
    rc = freerknpu_matmul(device, 1, 32, 32, a, w, c);
    if (!rc)
        printf("%g\n", c[0]); // 0.5
    freerknpu_close(device);
    return rc != 0;
}
```

To reuse `W`, call `freerknpu_weight_prepare` once, then
`freerknpu_matmul_prepared` on the same device. Free it before closing.

The runtime handles partial row tiles without scaling, quantization, or K
splitting. On vendor hardware, the precision test preserved `1 + 2^-23` and
rounded `1 + 2^-24` to 1. Do not rely on IEEE FP32 accumulation or subnormal
preservation.

## Drivers

Pass `"rknpu"` or `"rocket"` to require a driver. With `NULL`,
`freerknpu_open` reads `FREERKNPU_DRIVER` and defaults to `"auto"`, which
tries vendor DRM first, then Rocket.

Calls on one handle serialize. The vendor path takes an advisory card lock
per multiplication. `"rknpu-exclusive"` holds it from open to close, and a
competing exclusive open returns `-EWOULDBLOCK`. Stop all callers before
`freerknpu_close`. After a driver failure, discard the result and check kernel
errors before reopening. The library does not reset hardware, change clocks,
or set affinity.

## Test environment

| Board                 | Kernel                       | Driver            | Status                                      |
| --------------------- | ---------------------------- | ----------------- | ------------------------------------------- |
| Orange Pi 5 (RK3588S) | `6.1.99-rockchip-rk3588`     | vendor `rknpu`    | API and matmul pass                         |
| Orange Pi 5 (RK3588S) | `6.18.67-current-rockchip64` | mainline `rocket` | API/matmul/llama pass; teardown fix present |

Stock Rocket is functional. The original `6.18.24` validation exposed the
upstream teardown warning; `6.18.67` carries the `drm_mm` lifetime fix and
Phase 1 did not reproduce it. See
[Stock Rocket validation](docs/rocket-stock-validation.md). Stock Rocket is the
official mainline target. Rocket hardware CI needs a 6.18 runner; the stock
module has no NPU clock control. An unprivileged clock check uses the fixed
device-tree NPU rate; a root debugfs read provides the actual rate.

The patched `rocket_npu_clk_hz` module is an experimental performance
investigation, not part of the FreeRKNPU CI contract. The local 600 MHz / 1 GHz
modules do not enforce the upstream power-domain rule that all three NPU cores
must stay runtime-resumed while the shared clock is above 200 MHz, so they must
not be treated as safe general DVFS.

## Benchmark

The first hardware run on a machine has no baseline. Record one with
`--save-baseline`; later runs omit it and compare against the recorded times.
`--save-baseline` writes `.ci/perf-baseline-<driver>.tsv`, which is not
committed. The hardware workflow copies it to
`$HOME/.local/state/freerknpu/` so it survives the ephemeral runner
workspace.

```sh
sudo scripts/clock_restore.sh   # optional: start from defaults
sudo scripts/clock_pin.sh
scripts/ci_hardware.sh --driver rknpu --save-baseline   # first run only
```

- `clock_pin.sh` pins CPU and any available GPU/DDR devfreq, then runs
  `clock_check.sh`. On stock mainline Rocket there is no NPU clock control, so
  it leaves the NPU rate unchanged. An unprivileged check verifies the fixed
  device-tree NPU rate; a root debugfs read additionally reports the actual
  rate. On a patched module it holds the three NPU cores runtime-active and
  checks `rocket_npu_clk_hz` as well.
- `scripts/ci_hardware.sh` builds, runs the CTest suite, repeats both modes
  three times, and compares the fastest time per shape with the baseline.
  A skipped selected driver returns 77. The benchmark log also records the
  median and max-minus-min spread; neither changes the regression threshold.
- `clock_restore.sh` restores the board's driver defaults. Thermal throttling
  can still lower the NPU clock.
- The sweep and performance gate stop when the clock check fails. Correctness
  and llama.cpp integration do not require pinned clocks.
- The manual GitHub workflow starts from a clean release build, runs build and
  correctness, then llama.cpp, then the clock-checked performance gate, then
  sanitized correctness. Correctness or llama.cpp failure skips the performance
  gate; a new baseline is accepted only after sanitizer success. It does not
  run repository code through sudo.
- Mainline Rocket has no NPU devfreq. Stock Rocket is supported and keeps its
  device-tree rate; an unprivileged check verifies CPU/GPU and records the
  fixed DT NPU rate, while a root check reads the actual rate. The patched
  `rocket_npu_clk_hz` module remains experimental performance work, not a
  stock-validation or CI requirement. See
  [Stock Rocket validation](docs/rocket-stock-validation.md) for the
  power-domain and voltage caveats.

Orange Pi 5 (RK3588S), vendor `rknpu`, `6.1.99-rockchip-rk3588`, clocks pinned, one run,
fastest of three. `--weight-mode prepared`, so preparation is outside the timed call:

| Shape      | M   | N    | K    | us/call | GFLOPS |
| ---------- | --- | ---- | ---- | ------- | ------ |
| attn q/o   | 512 | 576  | 576  | 383.2   | 886.6  |
| ffn up     | 512 | 1536 | 576  | 996.1   | 909.5  |
| ffn down   | 512 | 576  | 1536 | 903.3   | 1003.0 |
| vendor ref | 128 | 4096 | 1024 | 651.0   | 1649.4 |
| attn q/o   | 1   | 576  | 576  | 40.3    | 16.5   |
| attn k/v   | 1   | 192  | 576  | 26.3    | 8.4    |
| ffn up     | 1   | 1536 | 576  | 77.2    | 22.9   |
| ffn down   | 1   | 576  | 1536 | 75.8    | 23.3   |

Configure with `-DFREERKNPU_BUILD_EXAMPLES=ON` to build the benchmark, then
run `taskset -c 4-7 build/freerknpu-bench --driver rknpu` with
`--weight-mode unprepared` or `--weight-mode prepared`. The first packs
weights on every call. The second prepares them once and reports preparation
separately. `--weight-mode both` runs both; the default is `unprepared`. Both
modes check the final output after timing. On AArch64 with OpenMP, large
transfers use up to four CPU threads. Vendor userspace cache maintenance
requires a reported 64-byte L1 data line. Other or unknown sizes and
`-DFREERKNPU_OPENMP=OFF` use vendor `MEM_SYNC`. Rocket always uses PREP/FINI.

### Sweep

The sweep is manual. The CI scripts never run it; the fixed
`--weight-mode unprepared` and `--weight-mode prepared` runs remain the
regression gate.

`freerknpu-bench --sweep` walks a grid of shapes and writes one CSV row per
timed call, by default to `freerknpu-sweep.csv`. The default grid is
M = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512} and N = K = {32, 64, 128, 256,
512, 1024, 2048, 4096}, with three repetitions. `--weight-mode` limits the
run to `prepared` or `unprepared`; the default is `both`.

Build the benchmark and pin the clocks before a sweep:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DFREERKNPU_BUILD_EXAMPLES=ON
cmake --build build
sudo scripts/clock_pin.sh
scripts/bench_sweep.sh --binary build/freerknpu-bench --output roofline.csv \
  --weight-mode both --repeats 3 -- \
  --m 1,8,32,128,512 --n 512,1024,2048,4096 --k 512,1024,2048,4096
```

The public API caps M at 512, so M=1024 is outside the current contract and is
not measured.

`bench_sweep.sh` runs `clock_check.sh` first and stops if the check fails,
then writes the build and machine metadata into the CSV.

The CSV opens with a `# freerknpu-sweep 1` line, followed by metadata lines of
`key=value` fields: `commit=`, `kernel=`, `driver=`, `compiler=`, `shared=`,
`openmp=`, `clocks=`, `npu_hz=`, `cpu_khz=`, `affinity=` and `repeats=`.
The sweep and new v4 baselines also report the board model, on-disk module
SHA-256 when available, compiler version, build type, CMake C++ flags
(spaces encoded as `%20`), DDR rate, configured NPU and DT rates. An unreadable
current NPU rate is `unknown`; DT is not a measurement. `openmp` reflects
linked OpenMP support, not the driver's cache policy. The
sweep binary repeats the `# freerknpu-sweep 1` marker with its backend and
driver, and the wrapper applies `taskset -c 4-7` when it records
`affinity=4-7`. Comment lines are metadata; parsers skip every line starting
with `#`. The columns are
`backend,driver,mode,m,n,k,run,latency_us,gflops,prepare_ms,error`. `run`
indexes the repetition. `latency_us` times one call. `gflops` is
`2*M*N*K/latency_us/1e3`. `prepare_ms` is the weight preparation time, and is
0 for unprepared rows. `error=0` means the output matched exactly; a nonzero
`error` marks a failed call or a wrong result, and that row is not performance
data.

`scripts/bench_plot.py` draws a GFLOPS surface and a latency surface from the
CSV. It needs numpy and matplotlib. Each figure covers one backend, driver,
mode and M, with N and K on the horizontal axes. Pass `--input` once per CSV
and `--output` for the directory:

```sh
python3 scripts/bench_plot.py --input sweep.csv --output sweep_plots
```

The file name is `sweep_<backend>_<mode>_m<M>.png`. The per-cell latency is
the minimum. Rows with a nonzero `error` are skipped.

### Roofline

It also writes `roofline_<driver>.png` and, for multiple backends,
`roofline_compare.png`. FreeRKNPU is green with solid lines; RKNN is red with
dashed lines; squares are `prepared` and circles are `unprepared`. Intensity
uses logical tensor bytes: `2*M*K` input, `2*N*K` weights and `4*M*N` output,
so actual DRAM traffic differs. Each empirical line connects the fastest
prepared point for each M from the full sweep and the focused ridge grids;
segments between samples are linear interpolation, not measured plateaus. A
diamond and label mark the measured maximum where the envelope reaches its
ridge, with M, AI and GF/s, and the line stops there. Values are the best
observed across runs. The thin
dotted grey line is the theoretical 33.792 GB/s LPDDR4X whole-interface peak,
not NPU-accessible. The empirical envelopes are observed, not validated
hardware ceilings. No validated FP16 compute peak is drawn, and the advertised
6 INT8 TOPS is not used. The footnote records the CSV clock state, including
`unknown` or `unverified`. The scatter shows the fastest shape for each M and
mode; the CSV keeps every shape.

![RKNPU and RKNNRT roofline comparison](docs/roofline-compare.png)

*Pinned RK3588 runs, prepared and unprepared weights, three repeats per shape.
The empirical envelopes are measured; they are not validated hardware peaks.*

### RKNN comparison

The RKNN comparison is optional. It links Rockchip's proprietary RKNN runtime;
the core library and its tests do not. It was tested with RKNN Toolkit2 v2.5.0
(`librknnrt` 2.5.0, build `74ea630ce8`) and the vendor `rknpu` driver 0.9.8 on
kernel 6.1.99-rockchip-rk3588. The RKNN runtime needs that vendor driver; the
mainline `rocket` driver is not an RKNN target.

RKNN rows time only `rknn_matmul_run()`; buffers are created, filled and
bound before the timed call, and the output check follows it. FreeRKNPU
prepared rows time the whole `freerknpu_matmul_prepared` call, including
input packing and output extraction. `prepare_ms` also covers different work:
RKNN context and buffer setup versus FreeRKNPU weight packing. Do not read the
two as a speedup ratio.

The Python toolkit is not needed, and the SDK is not vendored. Fetch the
C/C++ runtime outside the repository and build against it directly. The build
needs `$sdk/include/rknn_matmul_api.h` and `$sdk/aarch64/librknnrt.so`:

```sh
git clone --depth 1 --branch v2.5.0 \
  https://github.com/airockchip/rknn-toolkit2.git "$HOME/rknn-toolkit2-v2.5.0"
sdk="$HOME/rknn-toolkit2-v2.5.0/rknpu2/runtime/Linux/librknn_api"
cmake -S . -B build-rknn -DCMAKE_BUILD_TYPE=Release \
  -DFREERKNPU_BUILD_EXAMPLES=ON -DFREERKNPU_BUILD_RKNN=ON \
  -DFREERKNPU_RKNN_INCLUDE_DIR="$sdk/include" \
  -DFREERKNPU_RKNN_LIBRARY="$sdk/aarch64/librknnrt.so"
cmake --build build-rknn
```

Run with the SDK runtime first on the loader path:

```sh
sdk="$HOME/rknn-toolkit2-v2.5.0/rknpu2/runtime/Linux/librknn_api"
export LD_LIBRARY_PATH="$sdk/aarch64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Supply the actual SDK and runtime releases; these labels are operator-reported.
export RKNN_SDK_VERSION=2.5.0 RKNN_RUNTIME_VERSION=2.5.0
scripts/bench_sweep.sh --rknn --binary build-rknn/freerknpu-bench
```

- `bench_sweep.sh --rknn` runs `freerknpu-bench-rknn` from the `--binary`
  directory and writes `sweep.rknn.csv` next to `sweep.csv`.
- The comparison is prepared-only, so `--rknn` with `--weight-mode unprepared`
  is skipped. Compare only within one RKNN SDK and runtime version.

### llama.cpp

The downstream backend is in
[allbilly/llama.cpp](https://github.com/allbilly/llama.cpp). Results use
`SmolLM2-135M-Instruct-f16.gguf` from
`bartowski/SmolLM2-135M-Instruct-GGUF` (134.52M parameters, F16) and four
pinned A76 cores. The pplx runs use `-c 512 -t 4`; `llama-bench` uses
`-p 512 -n 128 -r 3 -t 4`:

| Test | Result |
| ---- | ------ |
| `llama-bench` pp512, FreeRKNPU | 290.93 ± 0.87 t/s |
| `llama-bench` pp512, CPU | 640.09 ± 2.51 t/s |
| `llama-bench` tg128, FreeRKNPU | 51.03 ± 1.07 t/s |
| `llama-bench` tg128, CPU | 63.75 ± 0.25 t/s |
| WikiText-2 pplx, 592 chunks, FreeRKNPU | 18.6761 ± 0.14302 |
| WikiText-2 pplx, 592 chunks, CPU | 18.6763 ± 0.14303 |

The CPU rows use `-ngl 0`; the NPU rows use `-dev FreeRKNPU -ngl 99`. CPU is
faster for both prompt processing and generation on this model. CPU and NPU
pplx agree within 0.0002. Flash Attention runs on the CPU because FreeRKNPU
does not implement it, so the NPU pplx run is not a pure-NPU measurement. The
NPU pplx run took 20m22s and the CPU run 9m14s, so full-model pplx is not yet
faster on the NPU.

## Development and CI

The commands above are the public build interface. For development and CI,
`./scripts/ci_build.sh` automates configuration, compilation, the tests,
installation and the external consumer check. It uses `.ci/build`, keeps the
cached CMake options, and builds with `-Wall -Wextra -Werror`; configure that
directory first to choose `BUILD_SHARED_LIBS`, `FREERKNPU_OPENMP` or another
compiler. Builds use all CPUs unless `CMAKE_BUILD_PARALLEL_LEVEL` is set.

```sh
./scripts/ci_build.sh
```

- `./scripts/ci_format.sh` checks whitespace, conflict markers, shell syntax
  and C++ formatting; install `clang-format-18` to match CI.
- `git config core.hooksPath .githooks` enables the staged snapshot hook, which
  runs both checks.

The downstream llama.cpp smoke test is separate and is not part of the library
build or unit tests. It builds a pinned allbilly/llama.cpp fork against the
current installation, runs `test-backend-ops`, and runs a small F16 GGUF
model:

```sh
./scripts/ci_llamacpp.sh --driver rknpu \
  --llama-dir ../freerknpu-llama \
  --model ../models/SmolLM2-135M-Instruct-f16.gguf
```

Without `--llama-dir` it clones the pinned fork. Use `--build-only` to
compile the fork without hardware. The backend supports F16 weights only;
BF16, F32 and quantized models fall back to CPU. The script requires a clean
checkout and at least nine passing `MUL_MAT` cases on FreeRKNPU at the pin.

Hardware CI downloads `SmolLM2-135M-Instruct-f16.gguf` from
`bartowski/SmolLM2-135M-Instruct-GGUF`, verifies its pinned SHA-256, and caches
it at `~/.cache/freerknpu/models` for both drivers. The x86 `--build-only` job
downloads no model. The hardware run prints prompt and generation tokens per
second and writes them to the GitHub job summary; it is a smoke test, not a
benchmark. It reuses the build and test result with `--skip-build` instead of
rebuilding FreeRKNPU.

Hardware CI runs build and correctness, then llama.cpp, then the clock-checked
performance gate, then sanitized correctness. It uploads build, test,
benchmark, llama.cpp and kernel diagnostic logs as artifacts on success or
failure.

## TODO

- [x] Verify stock Rocket on Linux 6.18.67 and test the six-second PREP
  deadline and failure recovery with injected ioctl errors.
- [ ] Verify both GitHub hardware runners and baseline persistence.
- [x] Establish stock Rocket as the official mainline correctness and CI
  target; keep patched Rocket DVFS separate.
- [ ] Track the upstream RK3588 Rocket DVFS series separately when it lands;
  do not maintain a permanent local DVFS implementation.
- [x] Reproduce the Rocket teardown warning and identify its root cause:
  upstream `drm_mm` UAF on close vs in-flight job, fixed by `c3fe8795ecd8`
  (not in `6.18.24`).
- [x] Verify the teardown fix on `6.18.67-current-rockchip64`: fix present,
  warning not reproduced in 10 repeated Rocket tests.
- [x] Compare vendor hardware results with OpenMP enabled and disabled
  (local results in [the release audit](docs/release-audit.md)).
- [x] Validate realistic FP16 accuracy for prepared and unprepared weights
  against an FP64 CPU reference.
- [x] Verify full WikiText-2 perplexity against a CPU reference.
- [ ] Test multiple F16 model architectures.
- [ ] Test long-running inference stability.
- [x] Add AddressSanitizer and UndefinedBehaviorSanitizer builds.
- [x] Compile the public header from a C translation unit.
- [x] Record a local Rocket v4 baseline on 6.18.67.
- [x] Verify the optional RKNN comparison against RKNN Toolkit2 v2.5.0.
- [x] Record operator-supplied RKNN SDK and runtime versions in comparison CSVs.
- [x] Record compiler version and available module hash in new performance baselines.
- [x] Add hardware-independent packing and command-generation tests.
- [x] Add CMake package versioning and SOVERSION.
- [x] Add a short [contribution guide](CONTRIBUTING.md).
- [ ] Review the source provenance and every line before release.
- [ ] Publish a versioned release.

## License and sources

See [LICENSE](LICENSE) for the project MIT license and register map notice.
Third-party notices are under [LICENSES](LICENSES/).

FreeRKNPU is a separate C++ implementation. The FP16 command sequence is
adapted from the author's `allbilly/tinygrad-npu` fork's `_matmul_body` and
`_encode_task_chain` (MIT).

- FP16 sequence and packing:
  [allbilly/tinygrad-npu](https://github.com/allbilly/tinygrad-npu), the
  author's fork.
- Rocket command tail: allbilly/tinygrad-npu (author's fork) and the Linux
  `rocket_accel.h` ABI; register map from Mesa's `registers.xml`.
- Vendor DRM interface: Rockchip's `rknpu-ioctl.h` (GPL-2.0 ABI reference) and
  the author's [llama.cpp fork](https://github.com/allbilly/llama.cpp); no GPL
  header is imported.
- mtx512/rk3588-npu (GPL-3.0) was studied and consulted; no GPL source is
  knowingly copied, and its headers are not imported.
- The author's `allbilly/rk3588` notes are behavior references only. That
  repository has no license, so no source is copied.
- Sweep workflow and RKNN matmul setup:
  [rk3588-matmul-bench](https://github.com/marty1885/rk3588-matmul-bench)
  (ISC). The notice is in `LICENSES/rk3588-matmul-bench-ISC.txt`.
- Clock controls: [Rockchip's RK3588 script](https://github.com/airockchip/rknn-llm/blob/main/scripts/fix_freq_rk3588.sh).

Parts of this reference were written with DeepSeek V4.1 Flash 1017.
