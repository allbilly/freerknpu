# v0.1.0 release audit

Review base: clean `main` at `d7372eeb0bfa636461bbefef2c1675bdad0dbf48`,
matching `origin/main` on 2026-12-14. Dispositions refer to that base.
CONFIRMED includes validation gaps; it does not imply a hardware defect.
See [board and runner evidence](rocket-stock-validation.md) for the handoff.

| IDs | Disposition | Result or remaining evidence |
| --- | --- | --- |
| A01–A03 | CONFIRMED | Documented invalid output, retirement, weight lifetime and Linux hardware requirements. |
| B01, D05, F01 | CONFIRMED | Guard vendor cache operations by L1 line size. Local RK3588S reports 64 bytes on all eight cores. Vendor hardware ON/OFF comparison outstanding. |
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
| H01, J02 | DEFERRED | Human review of runtime provenance, license obligations and the separate GGML adapter required. |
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
