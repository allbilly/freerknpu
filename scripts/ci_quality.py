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
    print(f"### WikiText-2 · {driver} · {chunks} × 512 tokens\n")
    print("| CPU-only PPL | FreeRKNPU PPL | Absolute difference vs CPU | Limit | Result |")
    print("|---:|---:|---:|---:|:---|")
    print(f"| {cpu} ± {cpu_err} | {npu} ± {npu_err} | {delta / cpu:.4f}% | 1% | {'Pass' if passed else 'Fail'} |\n")
    return passed


def token_ids(path):
    ids = Path(path).read_text().splitlines()
    if len(ids) != 16 or not all(re.fullmatch(r"[0-9]+", token) for token in ids):
        raise ValueError(f"{path}: expected 16 greedy token IDs")
    return list(map(int, ids))


def parity(cpu_log, npu_log):
    cpu, npu = token_ids(cpu_log), token_ids(npu_log)
    diff = [i for i in range(len(cpu)) if cpu[i] != npu[i]]
    detail = "None"
    if diff:
        i = diff[0]
        detail = f"Token {i + 1}: CPU {cpu[i]}, NPU {npu[i]}"
    print("\n### Greedy decoding · forced NPU vs CPU-only\n")
    print("| Matching token IDs | First difference | Result |")
    print("|---:|:---|:---|")
    print(f"| {len(cpu) - len(diff)}/{len(cpu)} | {detail} | {'Fail' if diff else 'Pass'} |\n")
    return not diff


def throughput(path, rounds, default):
    rows = [list(map(Decimal, line.split())) for line in Path(path).read_text().splitlines()]
    if len(rows) != int(rounds) or any(len(row) != 5 or any(not v.is_finite() or v <= 0 for v in row) for row in rows):
        raise ValueError("invalid or incomplete benchmark round")
    pp, pp_cpu, tg_host, tg_npu, tg_cpu = zip(*rows)

    def rate(values):
        if len(values) == 1:
            return f"{values[0]:.2f}"
        return f"{median(values):.2f} ({min(values):.2f}–{max(values):.2f})"

    label = "median (min–max), three paired rounds" if len(rows) == 3 else "one paired round"
    print(f"Tokens/s after warmup · {label} · flash attention on · default decode **{default}**\n")
    print("| Test | FreeRKNPU placement | FreeRKNPU | CPU-only | Speedup vs CPU-only |")
    print("|:---|:---|---:|---:|---:|")
    for name, mode, values, control in (("pp512", "NPU", pp, pp_cpu), ("tg128", "CPU", tg_host, tg_cpu),
                                        ("tg128", "NPU", tg_npu, tg_cpu)):
        speedup = median(v / c for v, c in zip(values, control))
        print(f"| {name} | {mode} | {rate(values)} | {rate(control)} | {speedup:.2f}× |")
    return True


if __name__ == "__main__":
    try:
        fn = {"ppl": perplexity, "parity": parity, "throughput": throughput}[sys.argv[1]]
        sys.exit(0 if fn(*sys.argv[2:]) else 1)
    except (ValueError, ArithmeticError, OSError) as exc:
        sys.exit(f"Invalid CI result: {exc}")
