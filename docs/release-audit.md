# v0.1.0 release audit

Review base: `4653c49`, the release-packaging tree reviewed on 2026-12-14.
Dispositions refer to that base.
CONFIRMED includes validation gaps; it does not imply a hardware defect.
See [board and runner evidence](rocket-stock-validation.md) for the handoff.

| IDs | Disposition | Result or remaining evidence |
| --- | --- | --- |
| A01–A03 | CONFIRMED | Documented invalid output, retirement, weight lifetime and Linux hardware requirements. |
| B01, D05, F01 | CONFIRMED | Guard vendor cache operations by L1 line size. Local RK3588S reports 64 bytes on all eight cores. Vendor hardware ON/OFF comparison passed on the vendor `rknpu` board, including ASan/UBSan. |
| B02, C01, F02 | CONFIRMED | Inject submit and post-submit errors in both paths. Distinguish driver `ERANGE` from input rejection. No physical scheduler hang induced. |
| B03, B04, F03 | CONFIRMED | File-backed tests check packing, output conversion, command fields, trailers, limits and tile tails. |
| B05 | CONFIRMED | Check explicit releases vs fd teardown. Void cleanup still has no error channel; diagnostics deferred. |
| B06, F04 | CONFIRMED | Added M=511/512 with K=4096, irregular M with N=4096, then small-buffer reuse. |
| C02 | CONFIRMED | Test matching permission denial, unavailable device and automatic fallback through open. |
| C03, G01–G03, G05–G07 | CONFIRMED | Record compiler version, flags, module file hash, model, DDR, linked OpenMP and clock provenance. Missing readings stay unknown. |
| D01–D04, H02 | ALREADY FIXED | Version 0.1.0, ExactVersion, SONAME 0, consumer and both tracked notices installed. |
| D06 | CONFIRMED | GCC previously exported three internal weak methods. Hide inline symbols; checked both release compilers. |
| E01–E03, H03 | CONFIRMED | No hardware runs at review. Runner identity, permissions, routing and persistent baseline transfer unverified. Added runner and checksum logging. |
| E04–E06 | CONFIRMED | Local selected-driver check, clean downstream checkout, clean install and consumer directories. |
| E07 | ALREADY FIXED | Pinned gate requires nine cases. Verified 0/8 rejected, 9 accepted. |
| E08, H04 | CONFIRMED | Pinned the existing v4 checkout, cache and artifact actions to their release commits. |
| E09 | CONFIRMED | Match C compiler to each C++ compiler in the existing matrix. |
| F05 | CONFIRMED | 100,000 calls passed a short manual stress test. Extended soak deferred. |
| F06 | DEFERRED | Additional models outside this release. |
| G04 | CONFIRMED | Optional RKNN sweep requires operator-supplied SDK and runtime versions; SDK unavailable locally. |
| G08–G10 | CONFIRMED | Log median and spread, reject repeat overflow and conflicting sweep options. Minimum remains the gate. |
| H01 | DEFERRED | File-level lineage and the clock-script license question are checked below. Human sign-off remains required. |
| J02 | DEFERRED | Source review of the 313-line adapter is below. The two stale claims are corrected in the local fork working tree; committing and pinning them, plus human sign-off, remain required. |
| I01, I02, I04–I06 | CONFIRMED | Updated validation notes, README, contributor guide, clock comments, checkout assignment and C formatting. |
| I03, J01 | DEFERRED | No v0.1.0 tag until release validation and human review. |
| I07 | DEFERRED | Repository description and topics empty; no admin access. |
| J03 | CONFIRMED | Existing deterministic CPU references and pinned downstream checks rerun locally; both-board candidate evidence still needed for RFC. |
| J04–J07 | DEFERRED | Confirm maintainer and hardware commitments, disclose assistance under upstream rules, then RFC and minimal adapter submission. |

## Local checks

- GCC 15.2 and Clang 21.1.8 on AArch64: shared and static builds with
  warnings as errors, four host tests, installs and versioned consumers passed.
  GCC ASan+UBSan passed the same host tests. Both shared builds exported only
  the six C entry points. CMake rejected a request for 0.1.1.
- Installed `LICENSE` (project MIT and register-map notice) and
  `rk3588-matmul-bench-ISC.txt` matched the tracked files byte for byte.
  The source credits in README, the Rocket ABI attribution and the optional
  comparison's ISC attribution are starting points for the human review,
  not a certification of source lineage.
- clang-format 18, shell syntax and workflow YAML parsing passed. A dirty
  pinned checkout was rejected, as were `--repeats 2147483648` and a
  pass-through `--output`. The selected-driver check accepted the passing
  Rocket result and returned 77 for the skipped vendor result.

## Local vendor RKNPU validation

Validation base: `5d4346c` on an Orange Pi 5, vendor kernel
`6.1.99-rockchip-rk3588`, vendor `rknpu`, clocks pinned. The runtime layout
test suppresses only the libgomp team allocation reported by LeakSanitizer;
the real `rknpu` test remains unsuppressed.

| Check | Result |
| ----- | ------ |
| Release OpenMP ON | 6/6 CTest pass; `rknpu` and `runtime` pass |
| llama.cpp OpenMP ON | 9/9 `MUL_MAT`; F16 inference pass |
| Performance gate OpenMP ON | pass against v4; baseline SHA-256 `a4f89a8ab30e1ed34f19a4dabce154d87e0794e0b2d8c6dacf09c6d79ab3e144` |
| Release OpenMP OFF | 6/6 CTest pass; `rknpu` and `runtime` pass; no linked OpenMP runtime |
| llama.cpp OpenMP OFF | 9/9 `MUL_MAT`; F16 inference pass |
| ASan + UBSan OpenMP ON | 6/6 pass; `rknpu` 59.29 s; no reports |
| ASan + UBSan OpenMP OFF | 6/6 pass; no reports |
| Baseline | v4; configured and actual NPU 1 GHz; local runner state updated |

This closes the vendor OpenMP ON/OFF cache and correctness comparison and the
vendor v4 regression check locally. It does not verify GitHub runner routing,
workflow execution, or persistent baseline transfer; those remain external.

## Downstream adapter review

Reviewed `ggml/src/ggml-freerknpu/ggml-freerknpu.cpp` at pinned
`6acb841bcb22cbacb5b5b4eecca30c427c9c2780` (313 lines). This section is
context for the separate MIT adapter repository; no item here blocks the
FreeRKNPU v0.1.0 release.

- Op selection matches the runtime: F16 weights, F32 activations and output,
  no `src[2]`/`src[3]`, default precision, contiguous 2D tensors, `M=1..512`,
  `N,K` multiples of 32, `K<=4096`.
- Activations are converted with round-to-nearest before submission. The NEON
  path rejects NaN, infinity and magnitudes above 65504; the scalar path uses
  the same bound.
- `N>4096` splits into strips that each satisfy the runtime limit. Seven of the
  nine pinned `MUL_MAT` cases do this by passing `N=8192` with `M=2..16`, so
  the strip path is exercised, not only the direct path. The harness labels
  `m`/`n` opposite to the runtime, which makes the log easy to misread.
- Prepared weights are keyed by data pointer, `N` and `K`, and re-prepared when
  the first or last 8 bytes change. This is a heuristic that assumes weights
  are immutable or updated at the edges. It is acceptable for GGUF inference
  but must not be read as general cache coherence.
- Graph context buffers are unsynchronized; correctness assumes one
  `graph_compute` per backend instance at a time, which matches the scheduler
  today. State it if that assumption is relied on elsewhere.
- Any nonzero runtime result fails the graph, including the retired-device
  `-EIO`. That is safe but has no automatic reopen.

No adapter defect was confirmed for the supported operation. The local fork
working tree removes the stale `FREERKNPU_TRACE` claim, records the stock
Rocket pass on `6.18.67-current-rockchip64`, and documents the immutable-weight
cache assumption. Committing and pinning those documentation changes, plus
human sign-off, remain.

## Source provenance audit

Audit base: the tree at `e79a800`; later documentation-only commits do not
change the audited sources. This is not a clean-room claim.
Human and legal sign-off remain required.

| ID | FreeRKNPU file:lines | Reference and evidence | Classification | Severity | Required action |
| -- | -------------------- | ---------------------- | -------------- | -------- | --------------- |
| P01 | `src/freerknpu.cpp:255-334` (`emit_task`, PC trailer) | `5dcf7d3:src/matmul.cpp:7` and `f844874:src/matmul.cpp:3` cite `allbilly/tinygrad-npu` `_matmul_body`; `git blame` in that fork attributes `_matmul_body` and `_encode_task_chain` to allbilly in `586012db`; the fork root has the tiny corp MIT license, but those functions are the author's fork additions | Author's MIT code | Low | Keep the restored README/source attribution; human confirms the fork license. No tiny corp notice is required for these author-written functions. |
| P02 | `src/freerknpu.cpp:258-334` | mtx512/rk3588-npu `src/npu_matmul.c:36-200`: different active register set, ordering, values, comments and identifiers. Only hardware register facts and ABI overlap | Hardware facts / independent expression | Low | README now acknowledges that mtx512 was studied and consulted. No GPL notice on this evidence. |
| P03 | `src/freerknpu.cpp:167-194` | `/home/orangepi/rkllama/npu/include/npu_hw.h` is byte-identical to mtx512's GPL-3.0 headers; the author's earlier `npu` repo tracks them. Current FreeRKNPU names are independently formed; no textual run was found and the GPL header is not imported or tracked here | Hardware facts / independent naming | Low | Do not import the GPL headers. Human review of indirect lineage remains. |
| P04 | `src/freerknpu.cpp:121-157` | Linux `rocket_accel.h` (MIT, Tomeu Vizoso) field layout and ioctl numbers; no documentation comments copied | ABI fact | None | Keep the existing register-map notice. |
| P05 | `src/freerknpu.cpp:77-118` | Rockchip `rknpu-ioctl.h` (GPL-2.0) field layouts and ioctl numbers; no header included or installed, and no GPL expression copied | ABI fact | None | README now names the GPL-2.0 interface as the ABI reference. |
| P06 | `examples/bench_rknn.cpp:1-2` | marty1885/rk3588-matmul-bench (ISC, Martin Chang); attribution header and `LICENSES/rk3588-matmul-bench-ISC.txt` are present and installed | ISC notice | None | None. |
| P07 | `scripts/clock_pin.sh:1-11` | Current script is an independent rewrite; only the Rockchip sysfs paths and domain set are shared. No Rockchip file or license text is tracked. | Independent behavior | None | Keep the reference link; no Rockchip notice is required. |
| P08 | `src/freerknpu.cpp:20` | `vendor_task_words = 108` has no cited derivation; it is not a licensing issue, but the value is not established by the current audit | Unverified constant | Medium | Derive it from the task structure/table or cite the capture that establishes 108. |
| P09 | n/a | `allbilly/rk3588` has no LICENSE or per-file grant; only behavioral notes are used and no expression was copied | No license grant | Low | Do not copy source from that repository; human review remains. |
| P10 | `git ls-files` | No tracked `.so`, `.a`, RKNN SDK headers, vendor headers or proprietary binaries; RKNN is an external optional dependency | Packaging fact | None | None. |
| P11 | `freerknpu-llama` adapter | The adapter is a separate MIT repository and consumes `freerknpu.h`; no GGML code is copied into FreeRKNPU | Separate work | None | Complete the human adapter review. |

### Notice disposition

- Project MIT and the Tomeu Vizoso register-map notice are present in
  `LICENSE`.
- The Martin Chang ISC notice is present in
  `LICENSES/rk3588-matmul-bench-ISC.txt` and installed.
- The adapted FP16 encoder is from the author's `allbilly/tinygrad-npu` fork.
  The fork root carries the tiny corp MIT license for upstream tinygrad, but
  `_matmul_body` and `_encode_task_chain` are author-written additions. If
  future work copies upstream tinygrad code, include the tiny corp notice.
- mtx512/rk3588-npu is GPL-3.0 and was studied and consulted. No GPL
  expression was found in the current runtime; the README records the
  acknowledgment. This conclusion is not a substitute for human legal review.
- The current `clock_pin.sh` is an independent rewrite. No Rockchip file or
  license text is tracked.

These checks identify the applicable files and obligations. They do not replace
the required human review of every line and the final decision on notices.
