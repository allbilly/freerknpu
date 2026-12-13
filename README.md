# FreeRKNPU

An independent, open-source userspace runtime for Rockchip NPUs, supporting vendor RKNPU and mainline Rocket Linux kernel drivers without proprietary RKNN runtime dependencies.

This is a pre-RFC reference for RK3588. The C interface is provisional. Only FreeRKNPU on the vendor `rknpu` driver on an Orange Pi 5 running `6.1.99-rockchip-rk3588` has passed the standalone tests. The Rocket path targets the Linux 6.18 UAPI and needs hardware validation. The tinygrad-npu mainline port reports a 500 ms scheduler timeout and a kernel crash on failed submit cleanup on 6.18. Record the exact kernel and patches before testing. Do not assume a timeout is recoverable.

## Build

Use 64-bit Linux, CMake 3.16+, a C++17 compiler and the system DRM headers (`libdrm-dev` on Debian). No Python, SDK, firmware blobs or vendor userspace libraries are part of the build.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build
FREERKNPU_TRACE=1 ctest --test-dir build -V
cmake --install build
```

For `libfreerknpu.a`, configure a separate build directory with `-DBUILD_SHARED_LIBS=OFF`. CMake consumers use `find_package(freerknpu CONFIG REQUIRED)` and link `freerknpu::freerknpu`.

To build the operator benchmark, add `-DFREERKNPU_BUILD_EXAMPLES=ON` and run `build/freerknpu-bench rknpu` or `build/freerknpu-bench rocket`. It sweeps SmolLM2 projection shapes and prints microseconds per call and GFLOPS.

Run `taskset -c 4-7 build/freerknpu-bench-prepared rknpu` for steady-state latency. It reports weight preparation separately and checks the output after timing. The vendor path splits work across up to three NPU cores and PC-chains row tiles into a single submission. On AArch64 with OpenMP, large transfers use up to four CPU threads and RK3588 userspace cache maintenance instructions. Configure with `-DFREERKNPU_OPENMP=OFF` for serial transfers and kernel cache synchronization.

For comparable timing, pin clocks first with `sudo scripts/prepare_clocks_rk3588.sh`. The `--check`, `--status` and `--verify` modes are read-only; `--verify` exits non-zero if any domain is not pinned. `--restore` puts back the state saved before the first pin of the boot.

Run `build/test-matmul rknpu` and `build/test-matmul rocket` on the respective kernels. Exit 77 means unavailable, not verified. Each successful trace line follows a completed output sync. The runtime has no CPU implementation.

## Checks

`scripts/ci.sh` is the single entry point for every gate. The version-controlled pre-commit hook runs the local gate on every commit; enable it once per clone with `git config core.hooksPath .githooks`.

| Command | What it runs |
|---|---|
| `scripts/ci.sh local` | Formatting hygiene, `-Wall -Wextra -Werror` build, unit tests, install and the installed-package consumer check |
| `scripts/ci.sh pre-commit` | The same, but hygiene checks the staged blobs. This is what the hook runs |
| `scripts/ci.sh matrix` | One GitHub Actions cell, selected by `CI_COMPILER`, `CI_SHARED` and `CI_OPENMP`. CI runs this same script |
| `scripts/ci.sh hardware rknpu` | RK3588 only: verifies or pins clocks, checks the driver, then repeats both benchmarks (`FREERKNPU_PERF_REPEATS`, default 3) and gates on the fastest time per shape against the baseline (`--save-baseline` records it). `FREERKNPU_PERF_BASELINE` moves the file out of `.ci` |

Hygiene covers trailing whitespace, CRLF, conflict markers and shell syntax; `clang-format` is enforced once a `.clang-format` exists. The pre-commit gate also refuses a staged file that has unstaged edits, so the build tests the commit and not the working tree. Do not bypass the hook with `--no-verify`. The hardware mode needs root for clock pinning, and `FREERKNPU_SKIP_CLOCKS=1` continues without a pin. A skipped test means the driver is unavailable, not that it passed.

## Contract

Include `freerknpu.h`. Call `freerknpu_open(&device, NULL)` to try vendor DRM, then Rocket. Pass `"rknpu"` or `"rocket"` to require a driver. `FREERKNPU_DRIVER` selects the default when the argument is null. Discovery checks the device tree and DRM driver name. The process needs read/write access to the appropriate `/dev/dri/card*` or `/dev/accel/accel*` node.

`freerknpu_matmul(device, m, n, k, a, w, c)` computes `C = A W^T`. Supply nonoverlapping contiguous arrays of `m*k` and `n*k` finite binary16 bit patterns and space for `m*n` floats. M is 1 through 512; N and K are multiples of 32 through 4096. The runtime handles partial row tiles. Other shapes return `-EINVAL`. Nonfinite inputs return `-ERANGE`. No scaling, quantization or K splitting is performed.

The NPU multiplies half inputs. A two-product probe preserved `1 + 2^-23` but rounded `1 + 2^-24` to 1 on vendor hardware. That tests the returned value, not the width or rounding of every internal reduction. Do not rely on IEEE F32 accumulation or subnormal preservation.

Calls on one handle serialize. The default vendor mode takes an advisory card lock per matmul. For a dedicated session, pass `"rknpu-exclusive"` to `freerknpu_open` or run `taskset -c 4-7 build/freerknpu-bench-prepared rknpu-exclusive`. This mode takes the same lock at open and releases it at close. A competing exclusive open returns `-EWOULDBLOCK`. Regular vendor calls on other handles wait until the exclusive handle closes. The lock only coordinates clients that honor it.

Stop all callers before `freerknpu_close(device)`. After a driver failure discard the result, close and investigate kernel errors before reopening. The library does not reset hardware, select another domain, change clocks or change thread affinity.

## Sources

The FP16 sequence and packing follow allbilly/tinygrad-npu `73f6fcc38` (`ops_rockchip.py`, `extra/rockchip/smoke_matmul.py`). The Rocket command tail and job handling follow `78162a51` and the Linux `rocket_accel.h` ABI. The vendor DRM interface follows allbilly/llama.cpp `d5d9b43c` and tinygrad-npu. See `LICENSE` for notices. Final source provenance review is pending.

AI assistance: parts of this reference were written with DeepSeek V4.1 Flash 1017. The human maintainer must review every line before release.
