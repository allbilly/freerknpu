# Release TODOs

- [ ] Verify both runner registrations: each RK3588 runner needs `self-hosted`,
      `rk3588` and a driver label equal to its driver (`rknpu` or `rocket`).
      The workflow adds that label to the runner selection. Also check kernels,
      unprivileged accounts, workflow access and `HOME`.
- [ ] Run the two `rocket` dispatches (`save_baseline=true`, then `false`) and
      verify the `6.18.67` baseline and restoration.
- [ ] Run the two vendor dispatches (`save_baseline=true`, then `false`)
      against its v4 baseline and record the results.
- [ ] Tag and publish `v0.1.0` after release validation and human review.
