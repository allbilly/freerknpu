# RK3588 FP16 matmul capacity and experiment plan

The ggml adapter asks `freerknpu_supports_matmul` about the logical shape. It accepts contiguous F16 weights [K,N], F32 activations [K,M] and an F32 result [N,M] in ggml dimension order. M counts activation rows.

## Runtime 0.3.0

| Build | Logical M | Logical K | N strip | K slice |
| --- | ---: | ---: | ---: | ---: |
| Default | 1-512 | 1-4096 | 4096 | 4096 |
| `FREERKNPU_EXTENDED=ON` | 1-4096 | 1-16384 | 8192 | 8192 |

These are software limits. N can span multiple strips. The extended limits are experimental. The current implementation bounds each row batch by 512 and 32 ordinary tiles to keep the task array within Rocket's limit. Both drivers use the same logical range. `plan_rows` checks the full tile and its remainder through `plan_task`, which also supplies the bank count and pass count to `emit_task`. Each core gets a positive multiple of 32 columns within the strip. The emitter checks the actual width. The offline query cannot predict allocation failures, device state or driver errors.

For a full 512-row batch with padded K of 576, both drivers use 176 + 176 + 160 rows to balance CPU unpacking. This keeps three tasks per active core. Each task uses two passes (88, 88 and 80 rows per pass, respectively). The previous 224 + 224 + 64 layout used five passes in total. The change leaves the supported shape limits and single-row plan unchanged.

On RK3588S with Rocket at 1 GHz, SmolLM2-135M F16 pp512 median throughput rose from 1213.645 to 1219.470 tokens/s across 28 samples per layout (llama.cpp `0ce18b7`, four A76 threads, flash attention, CPU decode). Separate profiles showed mean unpack time dropping from 38.461 to 34.834 ms per prompt. The balanced layout still needs vendor hardware validation.

The extra weight reserve is a **hypothesis** based on the 16-column packed block. The guard requires `ceil(rows*Kp/16384) + ceil(16*Kp/16384) <= 12`. This agrees with the sampled K failures but cannot explain the N=11008 failure. The independent K and N bounds stay in force. The planner never increases a tile beyond the measured scheduling budgets based on this hypothesis.

For example, logical K=11008 uses slices 8192 and 2816 in the extended build. Packing reads each source row with stride 11008. Prepared buffers are indexed by K slice then N strip. Each output element receives the first result followed by FP32 addition of the second. Different reduction order can change rounding. A logical K=10240 never emits the timed-out K=10240 descriptor.

## What fits without splitting?

Source: [src/freerknpu.cpp](../src/freerknpu.cpp). Round each K slice and N strip up to multiples of 32 (Kp and Np).

| Scope | Required observation |
| --- | --- |
| Strict single task | One M tile, one N strip, one core, one descriptor, one pass, full K. |
| Single descriptor with two passes | Same, except `h=2`. Report separately. |
| Practical PR case | One M tile, one N strip, full K, existing core distribution allowed. Record passes and tasks per core. |

One ioctl can submit several tasks. Counting submissions alone cannot establish any of these results.

- Within a batch of B rows, `plan_rows` normally chooses `min(B,112,floor(65536/Kp))` rows. On `rknpu` for B >= 128 divisible by 16 and 576 <= Kp <= 2048, it uses `min(B,16*floor(131072/(16*Kp)))`.
- `emit_task` assigns `ceil(rows*Kp/16384)` of 12 CBUF banks to activations and the remainder to weights. It sets `h=2` above 65536 activation elements, requires even rows in that case and limits rows per pass to 112. The K descriptor fields alone do not establish a safe K. There is no demonstrated universal M*N*K cutoff.
- For Np=32, 64 and >=96, the vendor driver gets one, two and three cores respectively. Rocket queues the corresponding number of independent jobs on separate DRM contexts before waiting. Linux selects the physical cores. `FREERKNPU_ROCKET_CORES=1` restricts Rocket to one context. The thresholds are heuristics. The stock vendor **strict** limit is N <= 32 by dispatch policy. Larger single-core N on the vendor driver needs an experimental override.

Calculated ordinary single-pass bounds, before hardware validation:

| Kp | Maximum rows | Historical storage-only estimate |
| ---: | ---: | ---: |
| 576 | 112 | 284 |
| 1536 | 42 | 106 |
| 2048 | 32 | 80 |
| 4096 | 16 | 40 |
| 8192 (experimental) | 8 | 20 |

The last column applies the recovered driver's two-bank weight reserve to today's bank units: `floor(10*16384/Kp)`. It ignores pass and descriptor constraints. The old driver split K and N above 8192 and computed M from aligned row bytes. See `npu` Git blob `a818865f7e6e676e1d4bbf63858a93a7e057a60e`, lines 4746-5054, preserved locally as `../freerknpu-k-limit/recovered-a818865f.c` relative to the repository root. The sibling `rk3588/conv_expt/shape_stratgery.md` discusses convolution bank allocation and spatial/channel splits. Neither source certifies a FreeRKNPU limit.

## What the ork planner establishes

Reference: `oRKLLM_llama.cpp-rockchip/ggml/src/ggml-ork/ork-driver` at `6344a635f42175a883f64ca4f746212ebcf9d921`. `KSLICE_RE_WIP.md` studies W8A8 (`synth_i8`). Its `R-1` clamp and the K=3584 capture describe that integer schedule. They do not establish FP16 row limits.

For FP16, read `OPS_REGISTRY.md` entries 199, 200 and 219 together with these implementation paths:

- `src/npu/f16/plan.c`: `ork_f16_mm_mmax` queries one aligned K/N tile. `ork_f16_mm_plan` counts programs across slices. The default FP16 K step is **1024** (`orki_f16_ks`, `ORK_F16_KTILE` unset), overriding the generic 2048. RK3588 N tiles reach 8192. ork requires K multiples of 32 and N multiples of 16; FreeRKNPU pads both to 32.
- `src/npu/f16/regcmd.c`: `orki_f16_mcap_n` applies a narrow-N guard and searches down for a legal row count. For scheduled K and weights up to four banks the guard tries to retain at least two weight banks. `orki_f16_mc_ok` checks the **emitted** data and weight bank counts D and W. For a tile of m rows, `ceil(m*K/16384) <= D` and `D + min(ceil(K*N/16384), W) <= 12` must both hold. The guard and predicate address different failure modes.
- `include/ork_slice_f16.h`: `ork_slice_f16_count` adds `ceil(M/mmax)` per slice. It does not validate each remainder. The run path in `src/npu/f16/run.c` calls `orki_f16_mtile_n`, which checks the chosen chunk and remainder. Legal M values can have gaps.

Offline check using the compiled ork functions with `soc.nmax=8192` and default K step (`../capacity-run/ork-check.txt`). No device was submitted. The last column queries the original unsliced K and N directly.

| M | K | N | `mmax` | Planned programs | `mtile_n` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1024 | 16 | 128 | 1 | 128 |
| 176 | 1024 | 3584 | 176 | 1 | 176 |
| 32 | 128 | 1024 | 256 | 1 | 0 |
| 288 | 128 | 1024 | 256 | 2 | 223 |
| 8 | 8192 | 8192 | 2 | 8 | 2 |

At K=128, N=1024 the counter accepts M=32 while the tile selector returns zero (no legal uniform partition). At M=288 it chooses 223+65 instead of 256+32. At K=8192 the default planner counts eight K slices. None of these counts describes FreeRKNPU dispatch.

FreeRKNPU sets D directly from activation demand and W to `12-D`. This satisfies the two bank inequalities by construction whenever D <= 12, even for the measured timeout at (M,N,K)=(4,32,10240), D=3 and W=9. The inequalities alone cannot certify this command format. For any future planner, check the actual per-core padded width and final row tile, and retain the measured exclusions below.

## Prior measurements (vendor rknpu, exploratory)

Local artifacts: `../freerknpu-k-limit/{RESULTS.md,probe2.cpp}`. A runtime copy raised the shared constant to 16384. The exact binary revision and descriptor traces were not recorded. These probes establish logical results only; N=16 pads to 32 and N=64 normally uses two cores.

| M | N | Successful K samples | Timed out (-110) |
| ---: | ---: | --- | --- |
| 1 | 16 | 8192, 9216, 10240, 11264 | 12288, 16384 |
| 1 | 64 | 4096, 8192, 10240, 11264 | 12288, 16384 |
| 8 | 64 | 8192 | 10240 |

At K=8192 random F16 inputs gave relative L2 error around 3e-7 against double precision. With both operands 65504, K=8192 gave about 3.515e13 without saturation. The printed ratio rounded to 1.000000; exact equality was not established. There is no evidence for accumulator overflow at 4096. The timeout cause remains unknown. The raised cap also invalidates the stock K=4097 rejection test; allocate full buffers before testing newly accepted shapes.

## Vendor measurements, 2026-12-22

Orange Pi 5, `6.1.99-rockchip-rk3588`, `rknpu`, OpenMP, startup clock checks recorded. The isolated build used runtime base `be91d45487c7941a61db634d2558efe6870cdfcf` with independent K (11264), strip (16384) and single-core overrides. Local evidence under `../capacity-run/`: `6c4a3a0a38a5.jsonl` (per-case flags, hashes, traces and errors), `kernel.log`, `kernel2.log`, `graph.log`, `runtime.cpp`, `run.py`, `rows.py`, `probe.cpp`, `graph.py` and `graph.cpp`. Do not replay timeout cases.

| M | N | K | Observed result |
| --- | --- | --- | --- |
| 1-112, 1-42, 1-32, 1-16, 1-8 respectively | 32 | 576, 1536, 2048, 4096, 8192 | Every integer M through the ordinary single-pass bound passed |
| 128 through 224 in steps of 16 | 32 | 576 | One descriptor, two passes, passed |
| 1 through 8 | 8192 | 8192 | All passed on one and three cores, 11 calls per boundary case plus four per mode at M=1 |
| 1, 2, 4 | 32, 64, 96 | 9216 | All combinations passed |
| 1, 2 | 32 | 10240 | Passed |
| 4 | 32 | 10240 | One pass, three activation banks, timeout |
| 1 | 11008 | 576 | Single core relative L2 0.864; subsequent three-core call timed out |

The three-core failure followed a wrong result without an intervening recovery control, so its cause is unresolved. Both timeouts triggered kernel soft resets. Fresh-process (1,32,4096) controls passed after each. Further high-risk probes stopped. The exact first failing N and K remain open.

Of 450 runtime cases including controls, 446 passed, one correctly rejected K=4097 with stock validation, two timed out and one returned incorrect values. The largest logged relative L2 among passes was 4.35161e-7. Each successful case used one one-shot call followed by prepared calls, changing inputs from a fixed seed and checking every output against FP64. The sparse activation pass matched exactly. The trace records command construction and tile plans, not ioctl counts.

An isolated ggml build based on `8455b412187592e15cb8f66692451852cd37b9d9` raised the adapter K check to 8192. Direct backend graphs passed 11 exact checks each at (M,N,K) = (1,32,4096), (112,1536,576), (42,576,1536), (16,4096,4096), (8,4096,8192), (8,8192,8192) and (1,8192,8192). At N=8192 the core widths were 2720, 2720 and 2752. These checks used repeating signed weights and F32 inputs rounded to F16. They bypassed the model scheduler.

## Implementation checks

[CI #74](https://github.com/allbilly/freerknpu/actions/runs/51018490412) passed default and extended hardware checks on `rknpu` and `rocket` with runtime `73e634f` and adapter `3688d7f62`. Hardware tests check one-shot and prepared outputs, including M, K and N tails. The planner loop covers all padded K slices and M=1..512; tests sample larger logical shapes. Exhaustive N, all mixed tails and extended model scheduler validation remain open.

The existing `test-backend-ops` executable loaded the rebuilt adapter and passed 116/116 default and 131/131 extended vendor `MUL_MAT` tests. A separate SmolLM2-135M F16 smoke test completed pp128 and tg8 with both libraries using an existing `llama-bench` at `c33d34dae`. See `../freerknpu-llama/build-capacity/{ops-default,ops-wide,smoke-plan,smoke-wide}.log`. This smoke test did not trace individual model nodes.

The extended ggml graph sweep used four CPU threads on cores 4-7, warmed read-only mapped weights, five alternating trials per backend and exact binary-fraction output checks after each timed group. All 40 shape pairs passed. NPU times were below CPU times at every sampled M (powers of two from 1 through 512). M=1 measurements in microseconds, median [min,max]:

| N | K | CPU | NPU |
| ---: | ---: | ---: | ---: |
| 1536 | 576 | 86.02 [85.71,86.35] | 77.69 [77.54,78.73] |
| 576 | 1536 | 81.41 [81.35,81.49] | 77.43 [77.29,78.08] |
| 4096 | 4096 | 1546.71 [1542.57,1551.71] | 1072.60 [1070.40,1075.40] |
| 11008 | 4096 | 4250.67 [4239.67,4259.33] | 2863.25 [2852.00,2868.00] |

Local artifacts: `../freerknpu-m-sweep/graph.jsonl`, `sweep.cpp`, `run.py` and both source diffs. All 400 end-of-trial NPU clock samples were 1 GHz. The sweep excludes first-use packing, writable snapshots, model scheduling and end-to-end generation. It does not establish a universal crossover. Keep M=1 eligible.

## Experiment protocol and remaining validation

1. **Make the execution path observable.** In an isolated build, separate K validation, N strip width and core count. Keep production defaults as the control. Add a dry run and a pre-submit assertion over the final command list for each scope above. Log logical and padded dimensions, strip widths, per-core column counts, row offsets, K extent, banks, `h`, `w`, task count and submit count. Reject unexpected splitting before submission. Check buffer sizes, descriptor fields and DMA offsets with wide arithmetic before narrowing. Do not bypass encoder checks.
2. **Establish controls.** Set S to the configured N strip width. Test `(M,N,K)=(1,32,4096),(16,32,4096),(17,32,4096),(1,64,4096),(1,S+1,576),(128,32,576)`. Expect respectively one pass, one pass, M tiling, vendor core distribution, N stripping and vendor two-pass execution. Reject split controls in strict mode. Verify K=4097 fails validation in the default build.
3. **Map K first.** Fix N=32 and M=1,2,4,8. Test Kp=4096,4608,5120,6144,7168,8192 within the configured slice bound. Repeat with N=64,96 under normal dispatch. Fill gaps in 32-element steps. Verify larger logical K through splitting only.
4. **Map N independently.** Fix M=1 and Kp=576,1536,4096 and validated larger Kp. Test Np=32,64,96,128,576,1536,2048,4096,4128,6144,8192 within the configured strip bound. Check adjacent blocks and uneven core assignments. Never submit unsplit N=11008 on either one or three cores. Extended logical N=11008 uses strips of 8192 and 2816.
5. **Map M and interactions.** For each surviving (Np,Kp), sweep M from 1 through the calculated one-pass bound and dry-run the next row. Separately probe eligible two-pass shapes around 128,144,160,192,224 and the aligned budget boundary. Cross high N with high K and boundary M. Include logical N and K one below, at and one above aligned boundaries, plus actual model projections. Never combine independent maxima into an untested triple.
6. **Verify the adapter.** Repeat candidate shapes through prepared and one-shot runtime calls, then ggml `MUL_MAT` with F32 activations. Trace backend selection, conversion and actual descriptors to exclude CPU fallback. Run the invalid-input suite with updated boundary fixtures in the experimental tree. Repeat on both `rknpu` and `rocket` before proposing a shared limit.

### Correctness, recovery and decision rule

- Use exact binary fractions, sparse impulses at first/last rows and columns and padding boundaries, and three seeded random inputs. Compare every output against an FP64 reference computed from rounded F16 operands. Require exact sparse results, finite outputs, intact guards and proposed random relative L2 <= 1e-5; record maximum absolute error and inspect outliers. Repeat each boundary case ten times with changed inputs and reused weights to catch stale output.
- Run one case per process. Record board, kernel, driver, source SHA and diff, binary and loaded library hashes, build flags, active overrides and seed. Pin with `sudo scripts/clock_pin.sh` and verify `scripts/clock_check.sh` before running. Flush and fsync a start record before submission and a result record after verification on persistent storage. Resume only matching runs; quarantine unfinished cases.
- Stop on timeout, device error or reboot. Preserve kernel logs, reopen in a fresh process and require a known-good control before continuing. Never auto-retry a hanging shape. Separate validation rejection, allocation failure, wrong output, timeout and untested cases.
- Publish a table per driver, scope and (Np,Kp) with passing M ranges, first failure and untested gaps. Failures may be nonmonotonic. Report the largest verified shapes, not a hardware maximum inferred by binary search. A PR-wide cap requires coverage of the proposed range or a justified invariant covering gaps. Otherwise keep the existing limits. Measure CPU crossover separately before introducing a minimum M.
