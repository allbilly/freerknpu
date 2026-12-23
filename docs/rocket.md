# Rocket on RK3588 and RK3588S

Use **stock Rocket** for mainline Linux. The experimental patched driver
adds fixed-rate sessions and synchronous decode. Both modules are named
`rocket` and use `/dev/accel/accel0`. In FreeRKNPU, set
`FREERKNPU_DRIVER=rocket` for either module. `rocket-stock` and
`rocket-patched` are CI baseline names.

| Loaded module | CI job | Default for supported single rows in llama.cpp |
| --- | --- | --- |
| Stock | `rk3588 (rocket)` | CPU |
| Patched with synchronous batches and default runtime settings | `rk3588 (rocket-patched)` | NPU |

Older patched modules can run locally with CPU decode. Patched hardware
CI requires synchronous decode. Both variants offload supported prompt
matrix multiplications.

## Check the loaded driver

```sh
if [ ! -d /sys/module/rocket ]; then
    echo "Rocket is not loaded"
elif [ -e /sys/module/rocket/parameters/rocket_npu_clk_hz ]; then
    echo "rocket-patched"
    grep . /sys/module/rocket/parameters/rocket_*
else
    echo "rocket-stock"
fi
```

Choose **one** of the following load procedures. Both assume Rocket is
currently unloaded. If the desired driver is already loaded, skip to
verification. `insmod` cannot replace a loaded module. Live replacement
has caused power-domain failures and IOMMU hangs on RK3588. When changing
drivers, stop workloads and boot with Rocket unloaded using your board's
boot configuration. Keep the same driver loaded throughout a CI job.

## Stock Rocket

Use a kernel with Rocket support (tested on Linux 6.18), enabled NPU
device-tree nodes and matching kernel modules. No separate clone is needed.
Confirm that `modinfo` resolves to the distribution module before loading:

```sh
modinfo -n rocket
sudo modprobe rocket
```

Stock Rocket uses the board's assigned NPU clock.

## Experimental patched Rocket

Read the [driver safety notes and prerequisites](https://github.com/allbilly/rocket_driver/tree/ee750f36c88a876274a1a7750d77822ae3851ba9)
first. Use a board with tested independent recovery, adequate cooling and
a validated 1 GHz NPU operating point. Install build tools and kernel
headers matching `uname -r`. From a fresh working directory:

```sh
git clone https://github.com/allbilly/rocket_driver.git
cd rocket_driver
git checkout --detach ee750f36c88a876274a1a7750d77822ae3851ba9
make -j4
modinfo "build/$(uname -r)/rocket.ko"
```

From that checkout, load the tested configuration for this boot:

```sh
sudo modprobe gpu_sched &&
sudo modprobe drm_shmem_helper &&
sudo insmod "build/$(uname -r)/rocket.ko" \
    rocket_npu_clk_hz=1000000000 rocket_retain_vm=1 \
    rocket_sync_batch=1 rocket_wait_us=100
```

This leaves the distribution module on disk. `rocket_wait_us=100` is
optional and uses more CPU time to reduce latency. Check that retention
and sync report `Y`. The active clock is only available during a session.

## Verify either module

```sh
sudo dmesg | grep -i rocket | tail -15
ls -l /dev/accel/accel0
```

Confirm cores 0, 1 and 2 initialized and the application user has read/write
access. From the [built FreeRKNPU checkout](../README.md#quick-start), run
`build/test-matmul rocket`. Exit 0 means passed; 77 means unavailable.
For [llama.cpp](../README.md#llamacpp), run the benchmark with `-p 0 -n 128`
and `FREERKNPU_PROFILE=1`. Patched synchronous decode should report
`sync_batch=1` and a positive `rocket_sync_batches` count. The `fallbacks`
counter records retries through scheduled submission.

Only CI runners need [approved performance baselines](../CONTRIBUTING.md#switching-rocket-modules).
