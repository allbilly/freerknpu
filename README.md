# FreeRKNPU

FreeRKNPU runs FP16 matrix multiplication on the Rockchip RK3588 NPU from C or
C++. It supports the vendor `rknpu` driver and the mainline `rocket` driver,
needs no proprietary RKNN runtime or Mesa userspace, and has no CPU fallback.

The C API may change. The vendor `rknpu` path is tested. Rocket is
experimental and targets the Linux 6.18 UAPI.

## Quick start

On Debian or Ubuntu:

```sh
sudo apt-get update && sudo apt-get install -y libdrm-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build
(cd build && ctest --output-on-failure)
cmake --install build
```

CTest skips unavailable drivers, so a pass without an RK3588 verifies
nothing. On an RK3588 board, run one directly:

```sh
# Prints one line per completed matmul to stderr: driver, shape, task count.
FREERKNPU_TRACE=1 build/test-matmul rknpu
```

Exit 0 means the device passed. Exit 77 means the driver was unavailable. For
a static library, configure with `-DBUILD_SHARED_LIBS=OFF`. CMake consumers
set `CMAKE_PREFIX_PATH` to the install prefix, call
`find_package(freerknpu CONFIG REQUIRED)`, and link `freerknpu::freerknpu`.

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

To reuse W, prepare it once with `freerknpu_weight_prepare`, then call
`freerknpu_matmul_prepared` on the same device. Free the weight before
closing the device.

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

| Board                 | Kernel                   | Driver            | Status              |
| --------------------- | ------------------------ | ----------------- | ------------------- |
| Orange Pi 5 (RK3588S) | `6.1.99-rockchip-rk3588` | vendor `rknpu`    | API and matmul pass |
| Orange Pi 5 (RK3588S) | Linux 6.18               | mainline `rocket` | not run             |

Rocket needs a 6.18 runner. See [TODO](#todo).

## Benchmark

The first hardware run on a machine has no baseline. Record one with
`--save-baseline`; later runs omit it and compare against the recorded times.
`--save-baseline` writes `.ci/perf-baseline-<driver>.tsv`, which is not
committed.

```sh
sudo scripts/clock_restore.sh   # optional: start from defaults
sudo scripts/clock_pin.sh
scripts/ci.sh hardware rknpu --save-baseline   # first run only
```

`clock_pin.sh` pins NPU, GPU, DDR and CPU, then runs `clock_check.sh`.
`scripts/ci.sh hardware` builds, runs the driver test, repeats both benchmarks
three times, and compares the fastest time per shape against the baseline.
`clock_restore.sh` resets to the driver defaults; thermal throttling can still
lower the NPU clock. `--bypass-clock-check` runs the benchmarks when the clock
check fails, for comparing a different pin. The manual GitHub workflow pins
the clocks when needed, so its runner needs passwordless sudo for
`scripts/clock_pin.sh`.

Orange Pi 5 (RK3588S), vendor `rknpu`, `6.1.99-rockchip-rk3588`, clocks pinned, one run,
fastest of three. Prepared weights, so preparation is outside the timed call:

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

The unprepared benchmark packs weights on every call. Configure with
`-DFREERKNPU_BUILD_EXAMPLES=ON` to build both. On AArch64 with OpenMP, large
transfers use up to four CPU threads and userspace cache maintenance. Set
`-DFREERKNPU_OPENMP=OFF` for kernel cache synchronization.

## Checks

`scripts/ci.sh local` checks whitespace and shell syntax, builds with
`-Wall -Wextra -Werror`, runs the tests, installs, and tests the installed
package. Install `clang-format-18` to match CI. Enable the staged snapshot
hook with `git config core.hooksPath .githooks`. `scripts/ci.sh matrix` runs
one CI cell selected by `CI_COMPILER`, `CI_SHARED` and `CI_OPENMP`.

## TODO

- Verify Rocket on Linux 6.18 hardware, including the 500 ms timeout and
  failed-submission crash. Record the kernel version and patches.
- Record a Rocket baseline.
- Review the source provenance and every line before release.

## License and sources

See [LICENSE](LICENSE) for the MIT license and register map notice.

- FP16 sequence and packing: [tinygrad-npu](https://github.com/allbilly/tinygrad-npu)
  and [allbilly/rk3588](https://github.com/allbilly/rk3588).
- Rocket command tail: tinygrad-npu and the Linux `rocket_accel.h` ABI.
- Vendor DRM interface: [llama.cpp](https://github.com/allbilly/llama.cpp)
  and tinygrad-npu.
- Clock controls: [Rockchip's RK3588 script](https://github.com/airockchip/rknn-llm/blob/main/scripts/fix_freq_rk3588.sh).

Parts of this reference were written with DeepSeek V4.1 Flash 1017.
