# Release TODOs

- [ ] Verify both runner registrations: each RK3588 runner needs `self-hosted`,
      `rk3588` and a driver label equal to its driver (`rknpu` or `rocket`).
      The workflow adds that label to the runner selection. Also check kernels,
      unprivileged accounts, workflow access and `HOME`.
- [ ] Run the two `rocket` dispatches (`save_baseline=true`, then `false`) and
      verify the `6.18.67` baseline and restoration.
- [ ] Run the two vendor dispatches (`save_baseline=true`, then `false`). The
      `true` run re-records the v4 baseline: the perf gate requires module,
      compiler and flag metadata that the stored baseline may lack.
- [ ] Compile and run the optional RKNN comparison (`FREERKNPU_BUILD_RKNN=ON`)
      with an operator-supplied SDK; it is outside the CI contract.
- [ ] Tag and publish `v0.1.0` after release validation and human review.
