# Release TODOs

- [ ] Verify both runner registrations: each RK3588 runner needs `self-hosted`,
      `rk3588` and a driver label equal to its driver (`rknpu` or `rocket`).
      The workflow adds that label to the runner selection. The vendor runner
      is online with those labels and ran 49330127957 as `orangepi`; the
      Rocket runner is still unregistered.
- [ ] Run the two `rocket` dispatches (`save_baseline=true`, then `false`) and
      verify the `6.18.67` baseline and restoration.
- [ ] Run the two vendor dispatches (`save_baseline=true`, then `false`). The
      `true` run re-records the v4 baseline: the perf gate requires module,
      compiler and flag metadata that the stored baseline may lack. Run
      49330127957 passed on 2026-12-15 and wrote a new `rknpu` baseline; the
      `false` comparison run is pending.
- [ ] Tag and publish `v0.1.0` after release validation and human review.
