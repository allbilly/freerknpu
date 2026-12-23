# FreeRKNPU

FreeRKNPU runs matrix multiplication on the Rockchip RK3588/RK3588S NPU from C or
C++. It supports both the vendor `rknpu` on Linux 6.1 and mainline `rocket` on Linux 6.18
and needs no proprietary RKNN runtime or Mesa userspace.

The C API may change.

## Known issues

- [ ] Stock Rocket has no NPU clock control. An unprivileged clock check uses
  the fixed device-tree NPU rate; a root debugfs read provides the actual rate.
- [ ] Fixed-rate Rocket is experimental. On a validated board, load the session-based
  module with `rocket_npu_clk_hz=1000000000`, run `sudo scripts/clock_pin.sh`,
  then run `scripts/clock_check.sh` as the runner. The runner needs access to
  `/dev/accel/accel0` and the module's read-only `rocket_active_clk_hz`.
  Checks open a client to verify the reported rate before the clock parks.
  For local tests set `FREERKNPU_ROCKET_NPU_HZ` to the exact session rate
  for both scripts. Patched modules need their own approved performance
  baseline keyed by the loaded build ID and configured rate.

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

On an RK3588/RK3588S NPU host:
```bash
build/test-matmul rknpu
# Exit 0: the device passed.
# Exit 77: the driver was unavailable.

# Benchmark: selects the driver whose test passed
sudo scripts/clock_pin.sh
scripts/ci_hardware.sh
# --save-baseline: first run or an intentional baseline update only.
```

Without `--driver`, the benchmark selects the driver whose correctness test
passed. Pass `--driver rknpu` or `--driver rocket` to pin one, for example to
compare a specific driver's baseline.

The matmul rows are the vendor `rknpu` case from the environment table below,
with clocks pinned by `scripts/clock_pin.sh`. `--weight-mode prepared` keeps
preparation outside the timed call, and each row is the fastest of three runs.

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

Inference llama.cpp:
```sh
# https://github.com/allbilly/llama.cpp/tree/freerknpu
# https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-F16.gguf
taskset -c 4-7 llama-bench -m SmolLM2-135M-Instruct-F16.gguf -p 512 -n 0 -r 1 -t 4 \
  -dev FreeRKNPU -ngl 99 -fa 1
llama-perplexity -m SmolLM2-135M-Instruct-F16.gguf -c 512 -t 4 \
  -dev FreeRKNPU -ngl 99 -f wikitext-2-raw/wiki.test.raw
```

| Test (tokens/s)     | FreeRKNPU                 | CPU-only            |
| ------------------- | ------------------------- | ------------------- |
| `llama-bench` pp512 | 1127.56 (1122.23-1128.62) | 88.11 (81.76-88.40) |
| `llama-bench` tg128 | 66.79 (62.44-66.83)       | 67.47 (66.23-67.79) |

Median (range) of five alternating runs per build at `38c0618d8`.
Clocks were verified before and after each run.
For tg128 use `-p 0 -n 128`. For CPU-only,
build with `-DGGML_FREERKNPU=OFF` and replace `-dev FreeRKNPU -ngl 99` with `-ngl 0`.
Vendor `rknpu` passed 86/86 `MUL_MAT` cases and F16 inference.

| Board | Kernel | Driver | Status |
| --- | --- | --- | --- |
| Orange Pi 5 (RK3588S) | `6.1.99-rockchip-rk3588` | vendor `rknpu` | API, matmul and llama.cpp passed |
| Orange Pi 5 (RK3588S) | `6.18.67-current-rockchip64` | mainline `rocket` | API, matmul and llama.cpp passed in [CI #74](https://github.com/allbilly/freerknpu/actions/runs/51018490412) |

### Roofline

![RK3588 NPU roofline: FreeRKNPU vs RKNN](docs/roofline-compare.png)

*Prepared and unprepared weights; clocks verified. Not validated hardware ceilings.*

## Use

The [C API](include/freerknpu.h) computes `C = A W^T` synchronously.

| Array | Dimensions | Element type        |
| ----- | ---------- | ------------------- |
| A     | M × K      | `uint16_t` binary16 |
| W     | N × K      | `uint16_t` binary16 |
| C     | M × N      | `float`             |

`uint16_t` holds FP16 bit pattern, not an integer value.

- By default M is 1 to 512, N is >= 1 and K is 1 to 4096.
- `freerknpu_supports_matmul(m, n, k)` checks shape support offline. It does not reserve memory.
- `freerknpu_prefers_matmul(m, n, k)` prefers the NPU for supported shapes. Single rows (`M=1`) default to NPU on vendor RKNPU and on three-core Rocket with synchronous batches enabled. Stock Rocket and older patched modules default to CPU for single rows. Set `FREERKNPU_FORCE_MATMUL=cpu` or `1` to select CPU or NPU explicitly. This hint does not change direct matmul calls.
- The hint reads `FREERKNPU_DRIVER`. Explicit driver names need no device access. With `auto` or no setting, the first unforced single-row query caches whether the runtime detected Rocket. A failed probe leaves all supported shapes preferred.
- Rocket queues up to three jobs per output strip by default (`FREERKNPU_ROCKET_CORES=3`), one per group of 32-column banks. Set `FREERKNPU_ROCKET_CORES=1` for one context. The vendor driver ignores Rocket settings.
- Both drivers use the same tile and column plans, input packing, weight packing and command generation. On stock Rocket, three independent DRM opens require separate packed input copies. OpenMP synchronizes the copies in parallel. Each context can retain smaller buffers for alternating projection sizes.
- When the local Rocket parallel ABI v1 is detected, three scheduler queues share one DRM address space. The runtime packs and synchronizes one input and submits the jobs together. Inputs, commands and weights use device-read-only mappings. Set `FREERKNPU_ROCKET_SHARED_VM=0` before opening the device to force the independent opens for comparison.
- On modules advertising the chain flag, each core follows linked tile commands and interrupts once per job. Set `FREERKNPU_ROCKET_CHAIN=0` to retain per-tile interrupts with the same shared buffers. See `scripts/bench_pp512.sh` for a matched vendor and Rocket comparison.
- When `ROCKET_CAP_OUTPUT` is available, Rocket maps outputs read-only on the CPU. The runtime waits and invalidates before reading each result and skips the redundant cache clean before reuse. Set `FREERKNPU_ROCKET_READONLY_OUTPUT=0` to restore bidirectional outputs.
- With `ROCKET_PARALLEL_SYNC` and read-only outputs, prepared single-row calls use all available lanes. One ioctl handles activation and output synchronization and waits for completion. If the driver returns `EAGAIN` before launch, the runtime uses ordinary scheduled submission for the remaining strips. `FREERKNPU_PROFILE=1` reports `sync_batch=1` when this capability is enabled. The patched driver's optional `rocket_wait_us` trades CPU time for shorter waits.
- Without synchronous batches, shared-VM Rocket can pack a small, single-strip prepared weight into one buffer. Single-row calls use one job through 128 Ki padded FP16 elements and at most two through 384 Ki elements. Larger batches still split the columns across the available lanes.
- Shared-VM Rocket reuses commands for prepared weights across prompts and decode steps when the shape and DMA addresses match. Up to 1024 strips across lanes can each use up to 8 KiB of command storage. Larger commands and additional strips use the lane's normal buffer. Set `FREERKNPU_ROCKET_COMMAND_CACHE=0` to use only lane buffers.
- Set `FREERKNPU_PROFILE=1` to report the selected `rocket_shared_vm` mode and counts on stderr. Example: `FreeRKNPU: driver=rknpu matmuls=123 submissions=456`. Rocket counts jobs in successful submits, including jobs in the same ioctl. The vendor path counts successful submit ioctls. A successful submission still counts if a later wait fails. `rocket_context_submissions` reports per-queue counts. These counters cannot establish simultaneous execution on physical cores.
- `freerknpu_probe()` checks driver access without allocating a runtime device or acquiring an exclusive lock. Always check the result of `freerknpu_open()` too.
- Functions returning `int` return 0 or a negative errno.
- Invalid shapes return `-EINVAL`, nonfinite inputs `-ERANGE`.

The experimental CMake option `-DFREERKNPU_EXTENDED=ON` permits M up to 4096 and K up to 16384. It batches rows, uses N strips and K slices up to 8192, and adds the second K slice to the first in FP32. This can change rounding. Both drivers passed the sampled [capacity tests](docs/matmul-capacity.md). Extended dimensions remain opt-in.

See [Lessons from the RK3588 INT8 backend](docs/rknpu-branch-review.md) for the observed llama.cpp graph and proposed FP16 experiments.

```c
#include <freerknpu.h>
#include <stdio.h>

int main(void) {
    struct freerknpu_device *device;
    int rc = freerknpu_open(&device, "rknpu"); // or "rocket"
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
splitting. On the vendor `rknpu` driver, the precision probe preserved
`1 + 2^-23` and rounded `1 + 2^-24` to 1, but that tests the returned value
only. The NPU's internal accumulator precision, reduction order, and subnormal
handling are undocumented.

## License and references

See [LICENSE](LICENSE) for the project MIT license and register map notice.
Third-party notices are under [LICENSES](LICENSES/).

FreeRKNPU is a separate C++ implementation. The FP16 command sequence is
adapted from the author's `allbilly/tinygrad-npu` fork's `_matmul_body` and
`_encode_task_chain` (MIT).

- Author repositories: [allbilly/tinygrad-npu](https://github.com/allbilly/tinygrad-npu)
  (FP16 sequence and packing, Rocket command tail),
  [allbilly/llama.cpp](https://github.com/allbilly/llama.cpp) (vendor DRM
  interface), and `allbilly/rk3588` (behavior notes only).
- Rocket ABI and register map: Linux `rocket_accel.h` and Mesa's
  `registers.xml`.
- Vendor DRM interface: Rockchip's `rknpu-ioctl.h`.
- mtx512/rk3588-npu (GPL-3.0) was studied and consulted when the author first
  learned about this NPU. No code was imported.
- Sweep workflow and RKNN matmul setup:
  [rk3588-matmul-bench](https://github.com/marty1885/rk3588-matmul-bench)
  (ISC). The notice is in `LICENSES/rk3588-matmul-bench-ISC.txt`.
