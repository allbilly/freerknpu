"""Validate llama.cpp results and emit GitHub job summary tables."""

import re
import sys
from decimal import Decimal
from pathlib import Path
from statistics import median


def estimate(path):
    lines = [line for line in Path(path).read_text().splitlines() if "Final estimate:" in line]
    if len(lines) != 1:
        raise ValueError(f"{path}: expected one final estimate")
    match = re.search(r"Final estimate: PPL = (\d+(?:\.\d+)?) \+/- (\d+(?:\.\d+)?)\s*$", lines[0])
    if not match or Decimal(match[1]) <= 0:
        raise ValueError(f"{path}: invalid perplexity or uncertainty")
    return Decimal(match[1]), Decimal(match[2])


def perplexity(driver, chunks, cpu_log, npu_log):
    cpu, cpu_err = estimate(cpu_log)
    npu, npu_err = estimate(npu_log)
    delta = abs(npu - cpu) * 100
    passed = delta <= cpu
    print(f"- **WikiText-2 perplexity ({chunks} × 512): {'pass' if passed else 'fail'}.** "
          f"CPU {cpu} ± {cpu_err}, FreeRKNPU {npu} ± {npu_err}. Difference {delta / cpu:.4f}% (limit 1%).")
    return passed


def token_ids(path):
    ids = Path(path).read_text().splitlines()
    if len(ids) != 16 or not all(re.fullmatch(r"[0-9]+", token) for token in ids):
        raise ValueError(f"{path}: expected 16 greedy token IDs")
    return list(map(int, ids))


def parity(cpu_log, npu_log):
    cpu, npu = token_ids(cpu_log), token_ids(npu_log)
    diff = [i for i in range(len(cpu)) if cpu[i] != npu[i]]
    detail = ""
    if diff:
        i = diff[0]
        detail = f" First difference at token {i + 1}: CPU {cpu[i]}, NPU {npu[i]}."
    print(f"- **Greedy decoding: {'fail' if diff else 'pass'}.** "
          f"{len(cpu) - len(diff)}/{len(cpu)} token IDs matched between CPU and forced NPU.{detail}")
    return not diff


def throughput(path, rounds, default, gpu_pp=None, gpu_tg=None):
    rows = [list(map(Decimal, line.split())) for line in Path(path).read_text().splitlines()]
    if len(rows) != int(rounds) or any(len(row) != 5 or any(not v.is_finite() or v <= 0 for v in row) for row in rows):
        raise ValueError("invalid or incomplete benchmark round")
    pp, pp_cpu, tg_host, tg_npu, tg_cpu = zip(*rows)

    def rate(values):
        if len(values) == 1:
            return f"{values[0]:,.2f}"
        return f"{median(values):,.2f} ({min(values):,.2f}–{max(values):,.2f})"

    label = "median (min–max), three paired rounds" if len(rows) == 3 else "one paired round"
    print(f"FreeRKNPU default decode **{default}** · flash attention on · {label} after warmup\n")
    print("| Test | Configuration | Tokens/s | vs. CPU-only |")
    print("|:---|:---|---:|---:|")
    prefill = decode = None
    if gpu_pp is not None or gpu_tg is not None:
        if gpu_pp is None or gpu_tg is None:
            raise ValueError("incomplete Vulkan results")
        prefill, decode = Decimal(gpu_pp), Decimal(gpu_tg)
        if any(not v.is_finite() or v <= 0 for v in (prefill, decode)):
            raise ValueError("invalid Vulkan rate")

    def group(test, control, configurations, gpu):
        results = [("CPU-only (baseline)", control, Decimal(1))]
        for name, values in configurations:
            speedup = median(v / c for v, c in zip(values, control))
            results.append((name, values, speedup))
        if gpu is not None:
            results.append(("Vulkan (GPU)", (gpu,), gpu / median(control)))
        results.sort(key=lambda row: median(row[1]), reverse=True)
        for i, (name, values, speedup) in enumerate(results):
            print(f"| {test if i == 0 else ''} | {name} | {rate(values)} | {speedup:.2f}× |")

    group("pp512", pp_cpu, [("FreeRKNPU (NPU)", pp)], prefill)
    group("tg128", tg_cpu, [("FreeRKNPU (NPU)", tg_npu), ("FreeRKNPU (CPU)", tg_host)], decode)
    return True


if __name__ == "__main__":
    try:
        fn = {"ppl": perplexity, "parity": parity, "throughput": throughput}[sys.argv[1]]
        sys.exit(0 if fn(*sys.argv[2:]) else 1)
    except (ValueError, ArithmeticError, OSError) as exc:
        sys.exit(f"Invalid CI result: {exc}")
