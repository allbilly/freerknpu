# Release TODOs

- [x] Verify both runner registrations: each RK3588 runner has `self-hosted`,
      `rk3588` and its driver label. The vendor runner (`6.1.99`) and the
      Rocket runner (`6.18.67-current-rockchip64`) both ran as `orangepi` with
      a valid `HOME` and passed their two dispatch runs.
- [x] Run the two `rocket` dispatches (`save_baseline=true`, then `false`).
      Run 49339244997 recorded the `rocket` baseline; run 49341938704 restored
      it and passed the comparison, `[ok] Matmul latency within allowed
      regression tolerance (10%)`, on 2026-12-15.
- [x] Run the two vendor dispatches (`save_baseline=true`, then `false`).
      Run 49330127957 recorded a new `rknpu` baseline; run 49336596539 restored
      it and passed the comparison, `[ok] Matmul latency within allowed
      regression tolerance (10%)`, on 2026-12-15.
- [ ] Tag and publish `v0.1.0` after release validation and human review.
