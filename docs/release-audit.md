# Release TODOs

- [ ] Verify both runner registrations: each RK3588 runner needs `self-hosted`,
      `rk3588` and a driver label equal to its driver (`rknpu` or `rocket`).
      The workflow adds that label to the runner selection. The vendor runner
      is online with those labels and passed run 49336596539; the Rocket runner
      is online with those labels and its first dispatch is running.
- [ ] Run the two `rocket` dispatches (`save_baseline=true`, then `false`) and
      verify the `6.18.67` baseline and restoration.
- [x] Run the two vendor dispatches (`save_baseline=true`, then `false`).
      Run 49330127957 recorded a new `rknpu` baseline; run 49336596539 restored
      it and passed the comparison, `[ok] Matmul latency within allowed
      regression tolerance (10%)`, on 2026-12-15.
- [ ] Tag and publish `v0.1.0` after release validation and human review.
