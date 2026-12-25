#!/usr/bin/env bash
# Compare RK3588 vendor and Rocket prompt processing at 1 GHz, CPU 4-7.
# From the FreeRKNPU checkout, with a dynamic FreeRKNPU llama-bench build:
#   sudo scripts/clock_pin.sh
#   scripts/bench_pp512.sh rknpu /path/to/SmolLM2-135M-Instruct-F16.gguf .ci/llama-build-dl/bin
# Use rocket instead of rknpu on the other host. Match llama.cpp builds for comparisons.
# Both hosts keep single-row projections on CPU, including the final prompt token.
# Optional: LLAMA_COMMIT=0ce18b7 enforces a revision prefix. Otherwise record the
# detected revision and require it and the matmul count to match across runs.
# Requires Python 3, taskset, g++ with OpenMP, libdrm headers and a cool board.
# Measures 14 pp512 samples (two runs), then 7 instrumented prompts. Reports
# packing, synchronization, submission, completion, unpacking and time outside
# multiply in ms/prompt. Reports means and per-prompt medians across timed runs.
# Vendor submit can block; compare submit + wait together.
# IRQ deltas are system-wide and include warm-up. No root needed after pinning.
# Wait for a peak below 50 C before each run. BENCH_START_TEMP_MC can select
# a different start limit up to 55000. The 80 C safety stop always applies.
# Each run saves sampled thermal zones, cooling states and clock readbacks.
# Missing sysfs values are null. Clock readbacks alone cannot prove PLL rates.
# Send the printed .tar.gz back. Contains logs and timing data, no weights.
set -euo pipefail
[[ $# == 3 && ( $1 == rknpu || $1 == rocket ) ]] || {
    echo "Usage: $0 rknpu|rocket MODEL LLAMA_BIN_DIR" >&2
    exit 2
}
driver=$1
model=$(realpath "$2")
bin=$(realpath "$3")
[[ -r $model && -x $bin/llama-bench ]] || exit 2
cd "$(dirname "$0")/.."
source scripts/board_lock.sh
source scripts/ci_profile.sh
mkdir -p .ci
out=$(mktemp -d "$PWD/.ci/pp512-$driver.XXXXXX")
echo "Results: $out"
check() {
    scripts/clock_check.sh
    if [[ $driver == rknpu ]]; then
        [[ $(cat /sys/class/devfreq/fdab0000.npu/cur_freq) == 1000000000 ]]
    else
        [[ $(cat /sys/module/rocket/parameters/rocket_npu_clk_hz) == 1000000000 ]]
    fi
}
check | tee "$out/clocks.log"
export FREERKNPU_DRIVER=$driver FREERKNPU_ROCKET_CORES=3 FREERKNPU_PROFILE=1 FREERKNPU_FORCE_MATMUL=cpu
{
    uname -srvm
    git rev-parse HEAD
    git status --short -- src include
    sha256sum src/freerknpu.cpp "$bin/llama-bench" "$bin/libggml-freerknpu.so"
    c++ --version
    for f in /sys/class/devfreq/dmc/cur_freq /sys/module/rocket/notes/.note.gnu.build-id; do
        if [[ -r $f ]]; then
            if [[ $f == */cur_freq ]]; then echo "DDR $(cat "$f")"; else od -An -tx1 -j16 "$f"; fi
        fi
    done
    env | grep -E '^(OMP_|GOMP_|FREERKNPU_ROCKET_|FREERKNPU_FORCE_MATMUL=|BENCH_START_TEMP_MC=)' || true
} > "$out/metadata.log"
sha256sum "$model" | tee -a "$out/metadata.log" | grep -q '^5157ca60744d21631818364854ac8e4452e1b8022d2ab4c8a2f9cda2344afb30 ' || {
    echo "Expected SmolLM2-135M-Instruct-F16.gguf from the CI comparison" >&2
    exit 1
}

# Instrument a temporary copy only. Fail if a source edit invalidates a timing boundary.
python3 - "$out" <<'PY'
from pathlib import Path
import sys
s = Path("src/freerknpu.cpp").read_text()
def before(key, text):
    global s
    if s.count(key) != 1:
        sys.exit("Unrecognized runtime source at: " + key)
    s = s.replace(key, text + "\n" + key)
before("if (!device || !a || !c || !freerknpu_supports_matmul(m, n, k))", "pp = {}; pp.last = pp.now();")
before("if (int rc = device->pack_input", "pp.mark(0);")
before("const uint32_t count = strip_count(n);\n    for (uint32_t s", "pp.mark(1);")
if "device->sync_inputs" in s:
    before("if (s == 0)\n            if (int rc = device->sync_inputs", "pp.mark(0);")
    before("rocket_job jobs[3]{};", "pp.mark(2);")
    before("if (int err = drm_ioctl(device->fd, rocket_parallel", "pp.mark(4);")
    before("if (device->profile)\n                for (uint32_t i = 0; i < lanes;", "pp.mark(5);")
    before("if (shared_vm)\n                return 0;", "pp.mark(4);")
    before("int sync_rc = device->sync_inputs", "pp.mark(0);")
    before("if (sync_rc && rc >= 0)", "pp.mark(8);")
else:
    before("uint32_t queued = 0;", "pp.mark(0);")
    before("const auto &weight = packed ?", "pp.mark(2);")
    before("int sync_rc = ctx.sync(ctx.input_buf, false);", "pp.mark(0);")
    before("if (sync_rc) {", "pp.mark(8);")
before("if (int rc = sync(output_buf, true))", "pp.mark(0);")
before("uint32_t current_key[6]", "pp.mark(3);")
for op in ["_IOW", "_IOWR"]:
    before("if (int rc = drm_ioctl(fd, " + op + "('d', 0x41,", "pp.mark(4);")
s = s.replace("++submissions;", "++submissions; pp.mark(5);")
before("const uint32_t np = align_up(n), strips = np / 16;", "pp.mark(6);")
before("if (!rc)\n                rc = result;", "pp.mark(7);")
before("return rc == nonfinite_input ? -ERANGE : rc;\n    } catch", r'''
    pp.mark(0);
    fprintf(stderr, "PP512 %u %u %u", m, n, k);
    for (auto ns : pp.ns) fprintf(stderr, " %ld", ns);
    fprintf(stderr, "\n");
''')
Path(sys.argv[1], "profile.cpp").write_text(r'''
#include <ctime>
#include <cstdio>
static thread_local struct timings {
    long last, ns[9];
    long now() {
        timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        return t.tv_sec * 1000000000L + t.tv_nsec;
    }
    void mark(int i) {
        long t = now();
        ns[i] += t - last;
        last = t;
    }
} pp;
''' + s)
PY
for mode in control profile; do
    mkdir "$out/$mode"
    src=src/freerknpu.cpp
    if [[ $mode == profile ]]; then src=$out/profile.cpp; fi
    c++ -std=c++17 -O3 -DNDEBUG -fPIC -fvisibility-inlines-hidden -fopenmp -shared \
        -Wl,-soname,libfreerknpu.so.0.4 -Isrc -Iinclude "$src" -o "$out/$mode/libfreerknpu.so.0.4"
done
for run in control1 control2 profile; do
    check >> "$out/clocks.log"
    python3 - "$out" "$bin" "$model" "$run" <<'PY' | tee -a "$out/summary.log"
import json, os, re, statistics, subprocess, sys, time
from pathlib import Path
out, binary, model, run = sys.argv[1:]
os.chdir(out)
thermal = Path("/sys/class/thermal")
zones = sorted(thermal.glob("thermal_zone*/temp"))
cooling = sorted(thermal.glob("cooling_device*/cur_state"))
clocks = sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq"))
clocks += [Path("/sys/module/rocket/parameters/rocket_active_clk_hz"),
           Path("/sys/class/devfreq/fdab0000.npu/cur_freq"), Path("/sys/class/devfreq/dmc/cur_freq")]
def read_optional(path):
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None
def temperatures():
    return [int(f.read_text()) for f in zones]
def irqs():
    counts = {}
    for line in Path("/proc/interrupts").read_text().splitlines():
        if "npu" in line.lower():
            fields = line.split()
            counts[fields[0]] = sum(int(x) for x in fields[1:9] if x.isdigit())
    return counts
limit = int(os.environ.get("BENCH_START_TEMP_MC", "50000"))
if not 0 < limit <= 55000:
    sys.exit("BENCH_START_TEMP_MC must be between 1 and 55000")
deadline = time.monotonic() + 120
while max(temperatures()) >= limit:
    if time.monotonic() > deadline:
        sys.exit("Board too warm")
    time.sleep(1)
lib = Path(out, "profile" if run == "profile" else "control")
env = dict(os.environ, LD_PRELOAD=str(lib/"libfreerknpu.so.0.4"), LD_LIBRARY_PATH=f"{lib}:{binary}")
cmd = [binary+"/llama-bench", "-m", model, "-p", "512", "-n", "0", "-r", "7",
       "-t", "4", "-fa", "1", "-ngl", "99", "-dev", "FreeRKNPU", "-o", "json"]
before = irqs()
peak = max(temperatures())
samples = []
start = time.monotonic()
next_sample = start
deadline = time.monotonic() + 60
with open(run+".json","w") as stdout, open(run+".log","w") as stderr:
    with subprocess.Popen(["taskset","-c","4-7"] + cmd, env=env, stdout=stdout, stderr=stderr) as p:
        try:
            while p.poll() is None:
                now = time.monotonic()
                temps = temperatures()
                peak = max(peak, max(temps))
                if now >= next_sample or peak >= 80000:
                    samples.append([round(now-start, 3), *temps, *[read_optional(f) for f in cooling+clocks]])
                    next_sample = now + .1
                if peak >= 80000 or now > deadline:
                    sys.exit(f"Thermal or timeout stop: {peak/1000} C, see {run}.thermal.json")
                time.sleep(.02)
        finally:
            if p.poll() is None:
                p.kill()
            fields = ["elapsed_s", *map(str, zones+cooling+clocks)]
            Path(run+".thermal.json").write_text(json.dumps({"fields": fields, "samples": samples}))
        if p.returncode:
            sys.exit(f"llama-bench failed: see {run}.log")
after = irqs()
row, = json.loads(Path(run+".json").read_text())
ts = row["samples_ts"]
print(run, row["build_commit"], "peak C", peak/1000, "IRQ deltas",
      {k: after[k]-v for k,v in before.items()}, "tokens/s", ts)
if len(ts) != 7 or any(x <= 0 for x in ts):
    sys.exit("Expected seven positive throughput samples")
revision = row["build_commit"]
expected = os.environ.get("LLAMA_COMMIT", "")
if not re.fullmatch("[0-9a-f]{7,40}", revision):
    sys.exit(f"Unknown llama.cpp revision: {revision}")
if expected and (not re.fullmatch("[0-9a-f]{7,40}", expected) or
                 not (revision.startswith(expected) or expected.startswith(revision))):
    sys.exit(f"Expected llama.cpp {expected}, measured {revision}")
def calls(label):
    log = Path(label+".log").read_text()
    total = sum(map(int, re.findall(r"FreeRKNPU: driver=\w+ matmuls=(\d+)", log)))
    count, rem = divmod(total, len(ts)+1)
    if rem or not count:
        sys.exit(f"{label}: inconsistent matmul count {total} including warm-up")
    return count
count = calls(run)
first, = json.loads(Path("control1.json").read_text())
if first["build_commit"] != revision or calls("control1") != count:
    sys.exit("Revision or matmuls per prompt changed during benchmark")
print("matmuls/prompt", count)
if run == "profile":
    control = sum((json.loads(Path(f"control{i}.json").read_text())[0]["samples_ts"] for i in (1,2)), [])
    print("control tokens/s median", statistics.median(control), "mean", statistics.mean(control))
    rows = [list(map(int,l.split()[1:])) for l in Path("profile.log").read_text().splitlines() if l.startswith("PP512 ")]
    if any(r and r[0] == 1 for r in rows):
        sys.exit("Single-row matmul reached the NPU; check the llama.cpp adapter")
    if len(rows) != count*(len(ts)+1) or any(len(r) != 12 or r[:3] != rows[i%count][:3]
                                            for i,r in enumerate(rows)):
        sys.exit(f"Expected warm-up plus seven identical {count}-matmul prompts")
    names = "other pack input_fini output_fini commands submit output_prep_wait unpack input_prep".split()
    prompts = []
    for i, elapsed in enumerate(row["samples_ns"], 1):
        batch = rows[i*count:(i+1)*count]
        ms = [sum(col)/1e6 for col in list(zip(*batch))[3:]]
        total = elapsed/1e6
        prompts.append(ms + [sum(ms[5:7]), sum(ms), total-sum(ms), total])
    if len(prompts) != len(ts):
        sys.exit("Missing prompt durations")
    names += ["submit+wait", "multiply", "outside", "total"]
    for aggregate in (statistics.mean, statistics.median):
        values = [round(aggregate(column), 3) for column in zip(*prompts)]
        print("profile", aggregate.__name__, "ms/prompt", dict(zip(names, values)))
PY
    check_profile "$out/$run.log" "$driver" npu
done
check >> "$out/clocks.log"
tar -czf "$out.tar.gz" -C "$out" -- clocks.log metadata.log summary.log \
    control{1,2}.{json,log,thermal.json} profile.{json,log,thermal.json}
echo "Results: $out.tar.gz"
