# Stock Rocket validation

Date: 2026-12-14

## Phase 1: 6.18.67 kernel upgrade

| Item | Value |
| ---- | ----- |
| Board | Orange Pi 5 (RK3588S) |
| Kernel | `6.18.67-current-rockchip64` |
| Kernel build | `#1 SMP PREEMPT Sun Dec 6 00:09:31 UTC 2026` |
| Kernel package | `linux-image-current-rockchip64 26.11.6` |
| Package integrity | `dpkg -V linux-image-current-rockchip64` clean |
| Accel node | `/dev/accel/accel0`, all three NPU cores bound to `rocket` |
| Module file | `/lib/modules/6.18.67-current-rockchip64/kernel/drivers/accel/rocket/rocket.ko` |
| Module SHA-256 | `fe24db918f11287ddfe30d7016e33452a7efb7b8245caaa3561253a0c83b33f3` |
| Module parameters | none |
| NPU DT assigned rate | `200000000` |

The kernel changelog includes:

- `c3fe8795ecd8` — `accel/rocket: Fix drm_mm UAF on close vs in-flight job`
- `https://cdn.kernel.org/pub/linux/kernel/v6.x/ChangeLog-6.18.67`

The installed module confirms the fix is present: it exports `rocket_vm_get`
and `rocket_vm_put`, and `rocket_postclose` uses the VM lifetime rather than
tearing down the per-file `drm_mm`.

Phase 1 correctness:

- `scripts/ci_build.sh`: 5/5 CTest pass (`api`, `c-api`, `device-discovery`,
  `rocket`; `rknpu` skipped), plus install and consumer.
- `rocket` repeated 10 times: 10/10 pass, 36.47 s total.
- Kernel log after the repeats: no `WARNING`, `BUG`, `drm_mm`, or
  `rocket_postclose` messages.
- No performance baseline was generated in Phase 1.

Not rerun in Phase 1: llama.cpp, ASan/UBSan, and the performance gate.

## Original 6.18.24 environment

| Item | Value |
| ---- | ----- |
| Board | Orange Pi 5 (RK3588S) |
| Kernel | `6.18.24-current-rockchip64` |
| Kernel build | `#2 SMP PREEMPT Wed Apr 22 11:22:34 UTC 2026` |
| Accel node | `/dev/accel/accel0` |
| Driver | upstream `rocket`, stock module |
| Module file | `/lib/modules/6.18.24-current-rockchip64/kernel/drivers/accel/rocket/rocket.ko` |
| Module SHA-256 | `1ded2317e825c1413dd6937ff6619ba57acd8f5051c25b11f1181190b4722677` |
| Module parameters | none |
| NPU DT assigned rate | `200000000` (`/proc/device-tree/npu@fdab0000/assigned-clock-rates`) |
| NPU actual rate | `200000000` (0.200 GHz), verified by `sudo scripts/clock_check.sh` |

No patched `rocket.ko` was loaded. The module used is the system-installed
stock module, not `~/rocket-6.18.24/rocket.ko` or any `rocket-parallel-*` build.

Root clock check:

```text
NPU      [##                      ]  0.200 GHz (actual)
GPU      [##########              ]  1.000 GHz
DMC      [                        ]      n/a
A55 0-3  [##################      ]  1.800 GHz
A76 4-5  [########################]  2.400 GHz
A76 6-7  [########################]  2.400 GHz
[ok] Clock configuration verified.
```

## Correctness (6.18.24)

- `ctest --test-dir .ci/build -R '^rocket$'`: pass.
- `ctest --test-dir .ci/build -R '^rocket$' --repeat until-fail:10`: 10/10 pass.
- Full `scripts/ci_build.sh`: `api`, `c-api`, `rocket` pass; `rknpu` skips;
  install and external consumer pass.
- Prepared and unprepared `freerknpu-bench --driver rocket --weight-mode both`:
  both pass their output checks.

## llama.cpp integration

Command:

```sh
scripts/ci_llamacpp.sh --driver rocket \
  --model ~/.cache/freerknpu/models/SmolLM2-135M-Instruct-f16.gguf
```

Result: pass.

- `test-backend-ops`: 9 `MUL_MAT` cases OK; `Backend FreeRKNPU: OK`.
- F16 SmolLM2-135M-Instruct used FreeRKNPU for all layers.
- Prompt eval: 31 tokens in 320.03 ms (96.87 tok/s).
- Generation: 8 tokens in 1664.90 ms (4.20 tok/s).

These are stock 200 MHz-class numbers, not a pinned performance baseline.

## Stock benchmark snapshot

`taskset -c 4-7 .ci/build/freerknpu-bench --driver rocket --weight-mode both`,
one run, unpinned clocks:

| Mode | Shape | M | N | K | us/call | GFLOPS |
| ---- | ----- | -: | -: | -: | ------: | -----: |
| unprepared | attn q/o | 512 | 576 | 576 | 5938.1 | 57.21 |
| unprepared | ffn up | 512 | 1536 | 576 | 8202.5 | 110.45 |
| unprepared | ffn down | 512 | 576 | 1536 | 10215.0 | 88.69 |
| prepared | attn q/o | 512 | 576 | 576 | 3962.0 | 85.75 |
| prepared | ffn up | 512 | 1536 | 576 | 7784.8 | 116.38 |
| prepared | ffn down | 512 | 576 | 1536 | 9948.3 | 91.07 |
| prepared | vendor ref | 128 | 4096 | 1024 | 7926.2 | 135.47 |

Run-to-run variation is expected because CPU/GPU clocks were not pinned.

After `sudo scripts/clock_pin.sh`, CPU (performance, 2.4 GHz big cores) and GPU
(1 GHz) were pinned; the stock NPU was left unchanged. Fastest of three runs:

| Mode | Shape | M | N | K | us/call | GFLOPS |
| ---- | ----- | -: | -: | -: | ------: | -----: |
| unprepared | attn q/o | 512 | 576 | 576 | 2469.0 | 137.6 |
| unprepared | ffn up | 512 | 1536 | 576 | 6067.6 | 149.3 |
| unprepared | ffn down | 512 | 576 | 1536 | 8718.9 | 103.9 |
| prepared | attn q/o | 512 | 576 | 576 | 2387.6 | 142.3 |
| prepared | ffn up | 512 | 1536 | 576 | 5775.3 | 156.9 |
| prepared | ffn down | 512 | 576 | 1536 | 8464.1 | 107.0 |
| prepared | vendor ref | 128 | 4096 | 1024 | 6267.0 | 171.3 |

No kernel warnings were logged during these pinned runs.

## Teardown warning

Observed during the test suite:

```text
WARNING: CPU: 7 PID: 6898 at drivers/gpu/drm/drm_mm.c:964 drm_mm_takedown+0x30/0x48
Memory manager not clean during takedown.
...
rocket_postclose+0x2c/0xc8 [rocket]
```

### Root cause

This is an upstream Rocket kernel bug, not a FreeRKNPU GEM-handle leak.

`drm_file_free()` closes all GEM handles before calling `rocket_postclose()`.
A completed job can still hold BO references while its `drm_sched` `free_job`
worker has not run. `rocket_postclose()` then destroys the per-file `drm_mm`
while those BOs still have allocated nodes. The later BO destructor
(`rocket_gem_bo_free()`) also accesses the freed `rocket_file_priv`/mutex.

Upstream fix:

- `c3fe8795ecd8` — `accel/rocket: Fix drm_mm UAF on close vs in-flight job`
- Included in Linux 7.3.8 and in `6.18.67`; not present in `6.18.24`.
- CVE-2026-143475.

`6.18.67` carries the fix (`rocket_vm_get`/`rocket_vm_put`), and Phase 1 did
not reproduce the warning in 10 repeated Rocket tests.

The warning was not a userspace defect and is not suppressed by FreeRKNPU.

### Reproduction notes

The warning appeared twice while the test suite and benchmark were running
concurrently. Serial runs of the full test, individual scenarios, and clean
benchmarks did not reproduce it on demand; this matches a close-versus-free-job
race. No submission timeout, crash, or reboot was observed.

## Userspace resource audit

FreeRKNPU's Rocket path was reviewed for the same lifetime issue:

- GEM handles are closed in `buffer::release()` before `close(fd)`.
- `mmap()` mappings are unmapped before `GEM_CLOSE`.
- A failed `mmap()` calls `release()`, which closes the BO handle.
- A failed submit or post-submit `PREP_BO` sets `submit_failed`; subsequent
  release skips `GEM_CLOSE` so the kernel can release kernel-owned BOs at fd
  teardown.
- `PREP_BO` waits on the output BO reservation before reading the result.
- `freerknpu_close()` frees prepared weights and buffers before closing the fd.

No userspace handle, mapping, or BO leak was found. The remaining warning is
the upstream kernel race above.

## Clock detection fix

`~/prepare_clocks_rk3588.sh` now identifies Rocket through the bound platform
driver, not through `rocket_npu_clk_hz`:

- stock Rocket: no NPU control; leave the rate unchanged. An unprivileged
  check uses the fixed device-tree rate and labels it as DT-fixed; a root check
  reads the actual rate from debugfs;
- patched Rocket: hold the three NPU cores active and check both the requested
  parameter and the actual rate;
- vendor rknpu: pin through the NPU devfreq node;
- GPU/DDR: pin only when a devfreq node exists, otherwise report unavailable;
- CPU: performance governor and cpuidle state 1 disabled.

The FreeRKNPU CI scripts were updated with the same detection rules. Stock
Rocket is no longer rejected merely because the patched parameter is absent.

## Patched clock module status

The 600 MHz / 1 GHz `rocket` modules are local experimental DVFS work. They are
not part of FreeRKNPU and are not a requirement for mainline correctness CI.
Stock Rocket remains the official mainline target.

### Power-domain constraint

The upstream DVFS series documents a hardware constraint: the NPU islands
cannot acknowledge a power-on transition while the shared clock is above the
200 MHz boot rate; the next register access can take an asynchronous SError.
The safe rule is therefore that **all three cores stay runtime-resumed whenever
the shared clock is above 200 MHz**.

The local patch does not enforce that rule. It raises the clock in whichever
core resumes and only counts resumed cores; it does not force the other two
cores to stay active. `scripts/clock_pin.sh` holding all three NPU devices at
`power/control=on` is a measurement pin, not a driver safety guarantee. The local
600 MHz and 1 GHz modules therefore must not be treated as generally safe DVFS
implementations.

### Other patch limitations

- A failed `regulator_set_voltage()` is logged, but the clock is still raised.
  This must abort for targets above the 0.80 V floor, where voltage is actually
  required. At 600 MHz the request is a floor no-op, but the error path should
  still be explicit.
- `clk_set_rate()` failure in runtime suspend is ignored. At 1 GHz, lowering the
  voltage after a failed park could leave the NPU outside its V/f point. The
  suspend path must check the clock result before lowering voltage.
- The frequency/voltage table is hardcoded. Upstream-quality code should use the
  OPP framework, but mainline also lacks an NPU OPP table, so that conversion
  needs DT/OPP work in addition to driver changes. The firmware accepts only the
  exact rates 200, 300, 400, 500, 600, 700, 800, 900 and 1000 MHz; a refused
  `clk_set_rate()` can still look successful to the caller.
- All three Rocket cores use the same `vdd_npu_s0` supply. The local calls pass
  a range (`min = target`, `max = 950 mV`), so the regulator framework
  intersects ranges rather than comparing exact values. The overlap works in
  the current sequence, but the per-core request/drop order still needs stress
  testing. The separate `sram-supply` is not scaled by the local patch.
- `clk_summary` reports the clock framework's cached/requested rate; it is not a
  sufficient witness for a refused PVTPLL rate. The upstream series uses the
  CRU selector and the exact OPP table instead.

The patch does not address the `drm_mm` teardown warning, IOMMU attach/detach
overhead, job timeout recovery, or scheduler correctness.

### Upstream status

The relevant upstream work is:

- `[PATCH v2 00/11] accel/rocket: DVFS for the RK3588 NPU`
- Igor Paunovic, September 22, 2026; in review through November 15, 2026
- Adds core lifecycle fixes, named clocks, OPP table, devfreq, and thermal
  cooling; the cover letter documents the power-domain constraint above.

FreeRKNPU should test that series separately rather than maintain its own
permanent Rocket DVFS implementation.

## Ablation design

Use a 2^3 factorial design, separately at 200 MHz and 600 MHz:

| Cell | Clock | Autosuspend 1000 ms | Persistent IOMMU |
| ---- | ----- | ------------------- | ---------------- |
| A | 200 MHz | no | no |
| B | 200 MHz | yes | no |
| C | 200 MHz | no | yes |
| D | 200 MHz | yes | yes |
| E | 600 MHz | no | no |
| F | 600 MHz | yes | no |
| G | 600 MHz | no | yes |
| H | 600 MHz | yes | yes |

A–D are safe power-domain controls because the shared clock stays at the boot
rate. E–H are only valid if the implementation holds all three cores
runtime-resumed while the clock is raised and verifies the exact PVTPLL rate.
The local 600 MHz module does not enforce that rule, so E–H must wait for the
upstream DVFS series or an equivalent safe implementation.

1 GHz is excluded until voltage-failure handling and suspend ordering are fixed.

## Hardware CI ordering

The hardware workflow now:

1. removes `.ci/build` and does a clean Release correctness build;
2. runs llama.cpp only after correctness passes;
3. runs the performance gate only if correctness and llama.cpp succeed;
4. runs sanitized correctness independently even after earlier failures;
5. accepts a persistent baseline only after sanitized correctness succeeds.

The unprivileged Rocket clock check uses the fixed DT NPU rate and clearly
labels it as DT-fixed. A root check remains the way to read the actual rate.

## Infrastructure fixes in 1bbb686

- Hardware validation starts from a clean Release `.ci/build`; the sanitizer
  step uses a clean `.ci/build` of its own, so cached Debug/sanitizer settings
  cannot leak into a later benchmark.
- `ci_perf.sh` refuses non-Release or sanitizer build directories before
  collecting performance data.
- The performance gate runs only after release correctness and llama.cpp
  succeed. Sanitized correctness still runs independently with `always()`.
- A persistent baseline is saved only after sanitized correctness succeeds.
- Stock Rocket clock verification now has an unprivileged fallback: it reads
  the fixed device-tree NPU rate and labels it `(fixed, DT)`. Patched Rocket
  still requires a root/debugfs actual-rate check.

## Consolidated stock Rocket validation

| Check | Result |
| ----- | ------ |
| Release `ci_build.sh` | pass at `c390f04` |
| CTest | 5/5 pass (`api`, `c-api`, `device-discovery`, `rocket`; `rknpu` skipped) |
| ASan + UBSan | pass; Rocket test 64.96 s |
| llama.cpp integration | pass; 9/9 `MUL_MAT` |
| F16 model smoke | pass; all layers on FreeRKNPU |
| llama.cpp smoke throughput | 108.30 tok/s prompt, 4.77 tok/s generation |
| Stock Rocket local hardware validation | pass at `c390f04` |
| GitHub Actions Rocket hardware CI | not run; runner routing and dispatch auth pending |
| Performance gate against candidate baseline | pass |
| Persistent v4 Rocket baseline | recorded for the `orangepi` account; runner account pending |
| Kernel warnings in these runs | none |

A local v4 candidate baseline was written to `.ci/perf-baseline-rocket.tsv`
with `clocks=verified`, `npu_cfg_hz=200000000`, `npu_cur_hz=200000000`, and the
pinned CPU/GPU state. It is also persisted at
`~/.local/state/freerknpu/rocket.tsv` in the `orangepi` account on this board.
Both NPU fields are the fixed-DT fallback in an unprivileged run, not measured
rates. The workflow will overwrite this state only after a successful sanitizer
run; confirm that the self-hosted runner uses this same `HOME`.

## 200 MHz fixed-DT fallback

Stock Rocket has no NPU clock-control interface, so an unprivileged CI account
cannot read the actual NPU rate from debugfs. The fallback reads:

```text
/proc/device-tree/npu@fdab0000/assigned-clock-rates
```

and reports `0.200 GHz (fixed, DT)`.

Limitations:

- This is the configured fixed rate, not a measured SCMI/PVTPLL rate.
- `npu_cfg_hz` and `npu_cur_hz` can both be the DT fallback in an unprivileged
  stock-Rocket baseline. Do not read `npu_cur_hz` as a measurement there.
- It is only used for stock Rocket, where the driver has no rate-change path.
- Patched Rocket still requires root/debugfs and is not covered by this fallback.
- A root check remains the authoritative verification and reads 0.200 GHz.

## Vendor RKNPU validation

| Check | Result |
| ----- | ------ |
| Commit | `2699d01` |
| Board and kernel | Orange Pi 5, `6.1.99-rockchip-rk3588` |
| Release build and CTest | 5/5 pass (`api`, `c-api`, `device-discovery`, `rknpu`; `rocket` skipped) |
| llama.cpp integration | 9/9 `MUL_MAT`; F16 inference pass |
| Performance gate | pass against the v4 baseline |
| ASan + UBSan | 5/5 pass; `rknpu` 53.89 s; no reports |
| Baseline | v4; configured and actual NPU 1 GHz |

The v4 vendor baseline is at `.ci/perf-baseline-rknpu.tsv` and in the local
runner state. A runner still holding a v3 baseline needs one `save_baseline`
dispatch.

## Handover status

| Step | Owner | Status |
| ---- | ----- | ------ |
| Infrastructure fixes | Both | complete through `c390f04` |
| Stock Rocket local hardware validation | Rocket | PASS at `c390f04`; v4 baseline restore verified locally |
| GitHub Actions Rocket hardware CI | Rocket | not run; runner routing and dispatch auth pending |
| Update shared validation document | Both | complete |
| Commit documentation | Both | local `476490f`; this terminology update pending |
| Push to `main` | Both | complete through `ea404ed`; local terminology update pending credentials |
| Pull updated `main` | RKNPU | complete |
| Vendor hardware CI | RKNPU | PASS (`2699d01`) |
| Record vendor validation results | RKNPU | complete |
| Freeze infrastructure | Both | frozen; runner routing and runner-account verification pending |

Hardware runner routing remains **unverified and unchanged**: this board has no
visible runner registration, so the workflow still uses
`runs-on: [self-hosted, rk3588]`. Vendor RKNPU regression validation passed at
`2699d01`; the stock Rocket GitHub Actions run still needs a dispatch after
runner routing is confirmed.

### Rocket handoff verification

- The persisted v4 baseline at
  `~/.local/state/freerknpu/rocket.tsv` was restored into
  `.ci/perf-baseline-rocket.tsv` and passed the performance gate locally.
- The self-hosted runner process and labels are not visible from this board, so
  the runner account and `HOME` remain unconfirmed.
- Workflow dispatch could not be run because this board has no GitHub CLI,
  token, or credential helper.

## Remaining work

1. ~~Run `sudo scripts/clock_pin.sh` and read the actual NPU rate.~~ Verified:
   NPU 0.200 GHz, CPU 1.8/2.4 GHz, GPU 1.0 GHz.
2. After confirming runner routing, account and `HOME`, run two GitHub Actions
   dispatches for `rocket`: `save_baseline=true`, then `save_baseline=false`.
   Verify baseline acceptance and restoration through the gate.
3. Run the CTest timeout/submission-failure coverage explicitly.
4. If the patched comparison is pursued, run the 2^3 ablation above only after
   safe all-core runtime-resume and exact-rate verification are in place.
5. ~~Upgrade the kernel when a 6.18.y release contains `c3fe8795ecd8`.~~
   Verified on `6.18.67-current-rockchip64`: fix present, warning not reproduced.
6. Verify the self-hosted runner labels before changing `runs-on`. This board
   has no visible runner registration, so the workflow still uses
   `[self-hosted, rk3588]` and routing remains unconfirmed.
