# FreeRKNPU

FreeRKNPU runs FP16 matrix multiplication on the Rockchip RK3588 NPU from C or
C++. It talks directly to Linux kernel drivers. It needs no proprietary RKNN
runtime and has no CPU fallback.

The C API is provisional. The vendor `rknpu` driver passed the standalone
tests on an Orange Pi 5 running `6.1.99-rockchip-rk3588`.

**Rocket is experimental.** The implementation targets the Linux 6.18 UAPI
and has not been verified on hardware. The tinygrad-npu mainline port reports
a 500 ms scheduler timeout and a kernel crash during failed submission cleanup
on 6.18. Record the kernel version and patches before testing. A timeout may
require a reboot.

## Build and install

Use 64-bit Linux, CMake 3.16 or newer, GCC or Clang with C++17 support, and
the DRM headers (`libdrm-dev` on Debian). To run on hardware, you need read
and write access to the appropriate `/dev/dri/card*` or `/dev/accel/accel*`
node.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build
(cd build && ctest --output-on-failure)
cmake --install build
```

CTest skips unavailable drivers. To check a specific driver, run
`FREERKNPU_TRACE=1 build/test-matmul rknpu` or substitute `rocket`.
Exit code 77 means the driver was unavailable. A trace line reports the
number of tasks after the runtime synchronizes the output.

For a static library, configure a separate build with `-DBUILD_SHARED_LIBS=OFF`.
For a [CMake consumer](tests/consumer), set `CMAKE_PREFIX_PATH` to the install
prefix and link the imported target:

```cmake
find_package(freerknpu CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE freerknpu::freerknpu)
```

## Multiply matrices

The [C API](include/freerknpu.h) computes `C = A W^T` synchronously.
Use contiguous, nonoverlapping row-major arrays.

| Array | Dimensions | Element type |
| --- | --- | --- |
| A | M × K | `uint16_t` containing finite binary16 values |
| W | N × K | `uint16_t` containing finite binary16 values |
| C | M × N | `float` |

M ranges from 1 to 512. N and K must each be multiples of 32 from 32 to 4096.
Functions that return `int` report zero on success or a negative errno.
Invalid shapes return `-EINVAL`. Nonfinite inputs return `-ERANGE`.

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

To reuse W, call `freerknpu_weight_prepare` once and pass the resulting
weight to `freerknpu_matmul_prepared` on the same device. Preparation copies
W. Finish all calls that use the weight before `freerknpu_weight_free`.
Closing the device releases any remaining weights.

The runtime handles partial row tiles without scaling, quantization, or K
splitting. On vendor hardware, the [precision test](tests/matmul.cpp)
preserved `1 + 2^-23` and rounded `1 + 2^-24` to 1. This result does not
establish IEEE FP32 accumulation or subnormal preservation.

## Select a driver

Pass `"rknpu"` or `"rocket"` to require a driver. With `NULL`,
`freerknpu_open` reads `FREERKNPU_DRIVER` and defaults to `"auto"`, which
tries vendor DRM first, then Rocket.

Calls on one handle serialize. By default, the vendor driver path takes an
advisory card lock per multiplication. `"rknpu-exclusive"` holds the lock
from open to close. A competing exclusive open returns `-EWOULDBLOCK`.
Regular vendor calls on other handles wait for the lock. Only clients that
honor the lock participate.

Stop all callers before closing the device. After a driver failure, discard
the result, close the device, and check kernel errors before reopening.
The library does not reset hardware, change clocks, or set thread affinity.

## Benchmark on RK3588

```sh
sudo scripts/clock_restore.sh   # optional: start from the driver defaults
sudo scripts/clock_pin.sh
scripts/ci.sh hardware rknpu
```

`clock_pin.sh` writes the pins and runs `clock_check.sh`, which exits nonzero
unless every domain is pinned. The hardware mode checks the clocks again,
builds, runs the driver test, repeats both benchmarks three times, and compares
the fastest time per shape against the baseline. Create the baseline once with
`scripts/ci.sh hardware rknpu --save-baseline`.

`clock_restore.sh` resets the devfreq governors to their driver defaults, the
floors to the OPP minimum, the CPU governor to `ondemand`, and enables cpuidle.
It resets to defaults, not to a saved snapshot. Thermal throttling can still
lower the NPU clock.

For a single run without the gate, configure with
`-DFREERKNPU_BUILD_EXAMPLES=ON` and run `taskset -c 4-7 build/freerknpu-bench
rknpu` or `build/freerknpu-bench-prepared rknpu`. The first benchmark packs
weights on every call. The second reports preparation time separately. Both
check the final output after timing.

The vendor path splits work across up to three NPU cores and chains row
tiles in one submission. On AArch64 with OpenMP, large transfers use up to
four CPU threads and userspace cache maintenance. Set `-DFREERKNPU_OPENMP=OFF`
for serial transfers and kernel cache synchronization.

## Development checks

Run `scripts/ci.sh local` to check whitespace and shell syntax, build with
warnings as errors, run tests, install, and test the installed package.
Install `clang-format-18` to match CI. The script falls back to
`clang-format` and skips C++ formatting if neither is installed.

Enable the staged snapshot check with `git config core.hooksPath .githooks`.
The hook exports the index to a temporary directory under `.ci` and runs
the local checks there. `scripts/ci.sh matrix` runs one build selected by
`CI_COMPILER`, `CI_SHARED`, and `CI_OPENMP`.

For hardware checks, pin clocks first. Run
`scripts/ci.sh hardware rknpu --save-baseline` once, then
`scripts/ci.sh hardware rknpu` to compare the fastest time per shape over
three repetitions. The default tolerance is 10%. See [scripts/ci.sh](scripts/ci.sh)
for overrides. The manual GitHub workflow runs on the default branch and
keeps each driver's baseline in `$HOME/.local/state/freerknpu` on the runner.

## License and sources

See [LICENSE](LICENSE) for the MIT license and register map notice.

- The FP16 sequence and packing follow local tinygrad-npu revision `73f6fcc38`.
  See the public [Rockchip backend](https://github.com/allbilly/tinygrad-npu/blob/3cdb4433e289bc985507a12d6a92f2aff403a90b/tinygrad/runtime/ops_rockchip.py)
  and [matmul example](https://github.com/allbilly/tinygrad-npu/blob/3cdb4433e289bc985507a12d6a92f2aff403a90b/extra/rockchip/smoke_matmul.py).
- [tinygrad-npu at `78162a51`](https://github.com/allbilly/tinygrad-npu/tree/78162a51)
  and the Linux `rocket_accel.h` ABI for the Rocket command tail and job handling.
- The vendor DRM interface follows local llama.cpp revision `d5d9b43c`
  and tinygrad-npu. See the public [DRM structures](https://github.com/allbilly/llama.cpp/blob/45780e19c0e3427cdb0cd42f5df495b2d0c34b68/ggml/src/ggml-rknpu2/ggml-rknpu2.cpp#L37-L53).
- [Rockchip's RK3588 clock script](https://github.com/airockchip/rknn-llm/blob/main/scripts/fix_freq_rk3588.sh)
  for the sysfs clock controls.

Parts of this reference were written with DeepSeek V4.1 Flash 1017.
Final source provenance review and line-by-line maintainer review are pending.
