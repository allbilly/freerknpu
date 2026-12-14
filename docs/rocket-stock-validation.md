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

- `scripts/ci_build.sh`: 4 CTest passes (`api`, `c-api`, `device-discovery`,
  `rocket`; `rknpu` skipped), plus install and consumer.
- `rocket` repeated 10 times: 10/10 pass, 36.47 s total.
- ASan + UBSan: Rocket 66.10 s; no reports.
- llama.cpp integration: 9/9 `MUL_MAT`, F16 inference pass.
- llama.cpp smoke: 98.95 tok/s prompt, 4.36 tok/s generation.
- Kernel log after the runs: no `WARNING`, `BUG`, `drm_mm`,
  `rocket_postclose`, or timeout messages.
- No performance baseline was generated in Phase 1.

## Release packaging validation

At `7af7258`:

- CMake package version `0.1.0` with `ExactVersion` compatibility.
- Shared library `SOVERSION 0`, producing:
  `libfreerknpu.so`, `libfreerknpu.so.0`, `libfreerknpu.so.0.1.0`.
- Shared and static builds, CTest, install, and the versioned external
  consumer (`find_package(freerknpu 0.1.0 CONFIG REQUIRED)`) pass.
- Installed licenses:
  `LICENSE` and `LICENSES/rk3588-matmul-bench-ISC.txt`.
- Pinned llama.cpp gate now requires at least the expected 9 `MUL_MAT` cases;
  the current run passes 9/9.

The source/provenance and license audit is still a human release task, but the
applicable notices are now included in the install tree.

## GitHub Actions operational evidence

Checked on 2026-12-14 at public `main` `d7372eeb0bfa636461bbefef2c1675bdad0dbf48`:

- [Hardware](https://github.com/allbilly/freerknpu/actions/workflows/hardware.yml)
  has **0 recorded workflow runs**.
- [Host build 49241704181](https://github.com/allbilly/freerknpu/actions/runs/49241704181):
  - GCC/Clang shared/static matrix: pass
  - sanitizers: pass
  - llama build: pass
  - overall: success
- GitHub's runner-list API returns `401 Requires authentication`, so runner
  labels and accounts could not be inspected.
- This board has no visible `Runner.Listener`, `.runner` registration,
  `actions.runner.*` service, GitHub CLI, token, or credential helper.

No workflow routing change was made. The vendor and Rocket jobs cannot be
verified from this board without runner registration or GitHub authentication.

## Teardown warning

Observed on `6.18.24` during the test suite:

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

On `6.18.24`, the warning appeared twice while the test suite and benchmark
were running concurrently. Serial runs of the full test, individual scenarios,
and clean benchmarks did not reproduce it on demand; this matches a
close-versus-free-job race. No submission timeout, crash, or reboot was
observed.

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

## Consolidated release audit (2026-12-14)

Local candidate built from `d7372ee` plus the [audit batch](release-audit.md)
on the same stock `6.18.67-current-rockchip64` board:

- GCC Release shared/OpenMP ON: four host tests and Rocket passed (3.83 s
  for Rocket); vendor unavailable, skipped. Static/OpenMP OFF Rocket passed
  (3.78 s). Both use Rocket PREP/FINI; this does not validate vendor MEM_SYNC.
- GCC ASan+UBSan: four host tests and Rocket passed (70.40 s for Rocket).
- Clean llama.cpp `6acb841bcb22cbacb5b5b4eecca30c427c9c2780`:
  9 `MUL_MAT` cases and checksum-verified SmolLM2 F16 offload passed.
- The first performance report hit an awk variable-name collision. After
  renaming it, the standalone `ci_perf.sh --driver rocket` rerun passed all
  20 shape/mode rows against the existing v4 baseline at 10% tolerance.
  A two-shape sweep passed in both modes. Isolated log replay exercised
  v4 save and comparison; the original local baseline hash did not change.
- Manual buffer reuse: 100,000 calls on one device, cycling M=1/17/113/512,
  N=32, K=64, alternating ±1 inputs and 0.5 weights, switching prepared and
  direct every eight calls. All outputs matched ±32 exactly; fd count was
  six at start and end. This 15.77 s stress check is not a long-duration soak.

## Initial stock Rocket validation

| Check | Result |
| ----- | ------ |
| Release `ci_build.sh` on `6.18.67` | 4 passed; vendor skipped |
| Rocket repeated 10× on `6.18.67` | 10/10 pass |
| ASan + UBSan on `6.18.67` | pass; Rocket 66.10 s |
| llama.cpp integration on `6.18.67` | pass; 9/9 `MUL_MAT`, F16 |
| llama.cpp smoke on `6.18.67` | 98.95 tok/s prompt, 4.36 tok/s generation |
| Stock Rocket performance on `6.18.67` | pass; new v4 baseline |
| Persistent v4 baseline | recorded for `orangepi`; runner account pending |
| GitHub Actions Rocket hardware CI | not run; runner routing and dispatch auth pending |
| Kernel warnings on `6.18.67` | none |

The prior 6.18.24 baseline was invalid for the new kernel and was removed. The
new baseline is:

```text
# freerknpu-perf 4 rocket c46d059 kernel=6.18.67-current-rockchip64 ...
clocks=verified npu_cfg_hz=200000000 npu_cur_hz=200000000
sha256 ab021788a2ee73bb25af9704b86b439e39b21331b6edbdd134a92469180d09de
```

It is persisted at `~/.local/state/freerknpu/rocket.tsv` and restored through
the local performance gate. Both NPU fields are the fixed-DT fallback in the
unprivileged gate; a root check verified the actual 200 MHz rate.

## Submission failure and timeout coverage

The existing Rocket test includes an allocation/mapping-failure path and
verifies that the device retires to `-EIO` for later calls. It passes on
`6.18.67`.

Direct submission-ioctl failure and a real `PREP_BO`/scheduler timeout were not
injected in Phase 1. Deliberately hanging the physical NPU is not acceptable
for routine validation. The source paths are present:

- `submit_failed` defers BO handle cleanup to fd teardown.
- `device->failed` prevents subsequent multiplication after a submit failure.
- `PREP_BO` uses the bounded timeout path.

The hardware-independent `runtime` CTest now injects submission errors for
both drivers, a post-submit Rocket PREP timeout and a vendor MEM_SYNC timeout
in the kernel-sync build. It checks the six-second PREP deadline, retirement,
absence of explicit GEM destruction after failure, and descriptor closure.
This exercises userspace recovery, not a real scheduler hang or kernel cleanup.

## 200 MHz fixed-DT fallback

Stock Rocket has no NPU clock-control interface, so an unprivileged CI account
cannot read the actual NPU rate from debugfs. The fallback reads:

```text
/proc/device-tree/npu@fdab0000/assigned-clock-rates
```

and reports `0.200 GHz (fixed, DT)`.

Limitations:

- This is the configured fixed rate, not a measured SCMI/PVTPLL rate.
- Both fields in the original v4 baseline are DT-derived. New v4 records
  keep `npu_cfg_hz` and `npu_dt_hz` separate from `npu_cur_hz`, which is
  `unknown` if there is no current-rate reading.
- It is only used for stock Rocket, where the driver has no rate-change path.
- Patched Rocket still requires root/debugfs and is not covered by this fallback.
- A root check remains the authoritative verification and reads 0.200 GHz.

## Vendor RKNPU validation

| Check | Result |
| ----- | ------ |
| Commit | `2699d01` |
| Board and kernel | Orange Pi 5, `6.1.99-rockchip-rk3588` |
| Release build and CTest | 4 passed (`api`, `c-api`, `device-discovery`, `rknpu`); `rocket` skipped |
| llama.cpp integration | 9/9 `MUL_MAT`; F16 inference pass |
| Performance gate | pass against the v4 baseline |
| ASan + UBSan | `rknpu` 53.89 s; no reports |
| Baseline | v4; configured and actual NPU 1 GHz |

The v4 vendor baseline was recorded locally on the vendor board. Persistence
under the GitHub runner's account is unverified.

## Handover status

| Step | Owner | Status |
| ---- | ----- | ------ |
| Infrastructure fixes | Both | complete through `7af7258` |
| Release packaging | Both | version, SOVERSION, licenses and versioned consumer pass |
| Stock Rocket local correctness on `6.18.67` | Rocket | PASS; 10/10 Rocket, sanitizer and llama.cpp pass |
| Stock Rocket performance on `6.18.67` | Rocket | PASS; new v4 baseline persisted for `orangepi` |
| GitHub Actions Rocket hardware CI | Rocket | 0 runs; runner routing and dispatch auth pending |
| Update shared validation document | Both | release packaging and 6.18.67 validation recorded |
| Public packaging and documentation | Both | confirmed through `d7372ee` |
| Vendor local validation | RKNPU | PASS (`2699d01`); repeat on release candidate |
| Record vendor validation results | RKNPU | complete |
| Freeze infrastructure | Both | frozen; runner routing and GitHub dispatch pending |

Hardware runner routing remains **unverified and unchanged**: this board has no
visible runner registration, so the workflow still uses
`runs-on: [self-hosted, rk3588]`. Vendor RKNPU regression validation passed at
`2699d01`; the stock Rocket GitHub Actions run still needs a dispatch after
runner routing is confirmed.

### Rocket handoff verification

- The old `6.18.24` baseline was removed. A new v4 baseline was generated on
  `6.18.67` (sha256
  `ab021788a2ee73bb25af9704b86b439e39b21331b6edbdd134a92469180d09de`),
  persisted for `orangepi`, restored, and accepted by the local gate.
- The root clock check on `6.18.67` reports the actual NPU rate as 200 MHz.
- The self-hosted runner process and labels are not visible from this board, so
  the runner account and `HOME` remain unconfirmed.
- Workflow dispatch could not be run because this board has no GitHub CLI,
  token, or credential helper.

## Remaining work

1. Verify both runner registrations, labels, kernels, unprivileged accounts,
   workflow access and `HOME` before changing routing or dispatching.
2. Run the two GitHub
   Actions dispatches for `rocket`: `save_baseline=true`, then
   `save_baseline=false`. Verify the new 6.18.67 baseline and restoration
   through the gate.
3. Compare vendor correctness with OpenMP ON and OFF and run the vendor
   workflow against its v4 baseline. Record all run URLs, SHAs, selected
   driver results and saved/restored checksums here.
