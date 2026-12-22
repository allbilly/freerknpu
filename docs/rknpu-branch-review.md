# Lessons from the RK3588 INT8 backend

The first experiment worth running is to reuse the converted activation for two consecutive FP16 projections. The runtime experiment worth measuring first is how often the vendor command cache misses when inference alternates between prepared weights. Neither change is required for the initial llama.cpp adapter.

## Evidence and scope

This review compares three revisions:

- [Direct-DRM INT8 backend, `45780e19c`](https://github.com/allbilly/llama.cpp/blob/45780e19c0e3427cdb0cd42f5df495b2d0c34b68/ggml/src/ggml-rknpu2/ggml-rknpu2.cpp): `execute_group`, `get_plan`, `build_last_use` and `evict_range`.
- [FP16 ggml adapter, `3688d7f62`](https://github.com/allbilly/llama.cpp/blob/3688d7f62ea1a9aaa145dc78fa22491c15787018/ggml/src/ggml-freerknpu/ggml-freerknpu.cpp): `convert_activations`, `find_or_prepare_weight` and graph execution.
- [FreeRKNPU, `73e634f`](https://github.com/allbilly/freerknpu/blob/73e634fcfb12da14c302e9c4f4125ce687735d55/src/freerknpu.cpp): `pack_input`, `run_batch`, `run_strip` and buffer lifetime.

The INT8 backend targets vendor `rknpu`. FreeRKNPU runs FP16 on both `rknpu` and `rocket`. Keep the [FP16 capacity planner](matmul-capacity.md) independent. The INT8 branch's tile sizes, merge thresholds, address-space budgets and throughput measurements do not establish FP16 limits or expected gains.

## What the model actually schedules

The vendor `hardware-rknpu-release` artifact from [CI #74](https://github.com/allbilly/freerknpu/actions/runs/51018490412) contains `.ci/llama-model.log`. With `GGML_SCHED_DEBUG=2`, SmolLM2-135M-Instruct-F16 showed consecutive `ffn_gate` and `ffn_up` operations on FreeRKNPU in all 30 layers. Both name the same `ffn_norm` input. In layer 0:

| Node | Operation | Input | Device |
|---:|---|---|---|
| 6 | Q projection | `attn_norm-0` | FreeRKNPU |
| 8 | RoPE | Q projection | CPU |
| 9 | V projection | `attn_norm-0` | FreeRKNPU |
| 11 | K projection | `attn_norm-0` | FreeRKNPU |
| 30 | Gate projection | `ffn_norm-0` | FreeRKNPU |
| 31 | Up projection | `ffn_norm-0` | FreeRKNPU |
| 32 | SwiGLU | Gate and up outputs | CPU |

This trace identifies candidates. Tensor names alone cannot prove storage identity or safe reuse. CPU RoPE separates Q from V and K. Start with gate/up and leave graph ordering unchanged.

## llama.cpp: reuse conversion within a graph

The adapter reuses `act_buf` storage but converts F32 to F16 for every matmul. Check whether the next compute node consumes the exact same activation tensor, with the same dimensions and layout. Both operations must independently pass the existing support checks. Reject reuse if the first output overlaps the input, including through a view. Discard the conversion on intervening writes, errors and graph boundaries. A matching address across decoding steps is insufficient because the contents change.

This experiment needs no runtime API change. Each projection would still pack its own input and submit separately. Count conversions and compare both outputs against separate calls. Exercise changed inputs at the same address, aliased views, precision overrides, nonfinite values and magnitudes above 65504.

Keep the adapter's weight invalidation on writes, memset, clear and reset, plus snapshot comparison for writable mappings. The INT8 branch's `set_tensor` evicts cached weights, but its `memset_tensor` callback writes without equivalent eviction. Grouped weights would need invalidation when *any* source changes.

## FreeRKNPU: measure before changing the runtime

| Experiment | Current behavior | What would justify a change |
|---|---|---|
| Vendor command reuse | `run_strip` caches one shape and DMA-address tuple. Alternating prepared weights with different DMA addresses miss even for equal shapes. Rocket rebuilds commands. | Compare repeated A with alternating A/B at the same shape. Count misses and time command emission plus synchronization separately from submission. |
| Direct F32 packing | ggml writes temporary F16 values, then `pack_input` rearranges and checks them. | Compare direct conversion into the packed layout against the current two passes. Preserve range checks before narrowing, rounding, padding and K tails. |
| Shared input for prepared weights | `run_batch` already packs once across N strips within a single matmul. | Extend the experiment to independent outputs sharing one packed input. First retain separate submissions, then measure chaining independently. |
| Prepared-weight memory | Packed storage, original mappings, writable snapshots and scratch allocations can coexist. | Record peak live bytes by category, allocation failures and recovery while loading and unloading larger models. |

If command construction is significant, test a bounded cache. Each entry needs valid command and task storage. Invalidate entries when scratch buffers move, weights are released or device state fails. Preserve the existing failed-submit teardown: the kernel may still own buffers. Test A/B/A, scratch growth, free and reprepare, and address reuse. Keep Rocket's buffer ownership transitions and task limits explicit.

For SmolLM2, two `[1536,576]` weight matrices could form a `[3072,576]` matrix within the default shape limits. Packing them together may duplicate weights or require splitting an interleaved output. Include those costs when comparing against two prepared calls. Keep any new public API separate from internal cache experiments.

## Validation and release boundaries

1. Profile conversion, packing, command generation, cache maintenance, lock wait, submission and output collection separately. Record counts as well as elapsed time. Disable instrumentation for final timing.
2. Compare the same model, revisions, flags, driver, CPU affinity, Flash Attention setting and clock configuration. Run boards without competing work. Record temperatures and actual NPU frequency. Separate cold preparation from warm reuse and prefill from decode.
3. For release comparisons, report at least three trials with median and range. Preserve the existing per-shape regression gate. Add an alternating-weight workload because a single repeated weight exercises the best case for the current cache.
4. Verify default and extended shapes on both drivers, including remainders and invalid inputs. Compare each output with the unfused path. Run paired CPU/FreeRKNPU WikiText-2 perplexity with four 512-token chunks for smoke checks and 100 for a release or upstream PR.

No speedup has been measured for these proposals. Keep the initial adapter focused on contiguous FP16-weight `MUL_MAT`. Treat new runtime entry points, graph fusion and quantized execution as separate changes with their own correctness and performance evidence.
