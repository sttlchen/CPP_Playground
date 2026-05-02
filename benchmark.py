from __future__ import annotations

import argparse
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CPP_SOURCE = ROOT / "sim.cpp"
CPP_EXE = ROOT / ("sim.exe" if os.name == "nt" else "sim")


def log_target(x: float) -> float:
    return -0.5 * x * x


def metropolis_step(
    x: float,
    current_logp: float,
    step_size: float,
    rng: random.Random,
) -> tuple[float, float, bool]:
    candidate = x + step_size * ((2.0 * rng.random()) - 1.0)
    candidate_logp = log_target(candidate)
    log_alpha = candidate_logp - current_logp

    if log_alpha >= 0.0 or rng.random() < math.exp(log_alpha):
        return candidate, candidate_logp, True

    return x, current_logp, False


def run_python_mcmc(samples: int, warmup: int, step_size: float, seed: int) -> dict[str, float | int | str]:
    rng = random.Random(seed)
    x = 0.0
    current_logp = log_target(x)

    for _ in range(warmup):
        x, current_logp, _ = metropolis_step(x, current_logp, step_size, rng)

    accepted = 0
    total = 0.0
    total_sq = 0.0

    start = time.perf_counter()
    for _ in range(samples):
        x, current_logp, was_accepted = metropolis_step(x, current_logp, step_size, rng)
        accepted += was_accepted
        total += x
        total_sq += x * x
    elapsed = time.perf_counter() - start

    mean = total / samples
    variance = (total_sq / samples) - (mean * mean)

    return {
        "language": "python",
        "samples": samples,
        "warmup": warmup,
        "step_size": step_size,
        "seed": seed,
        "elapsed_seconds": elapsed,
        "draws_per_second": samples / elapsed,
        "acceptance_rate": accepted / samples,
        "mean": mean,
        "variance": variance,
        "last_x": x,
    }


def compile_cpp(rebuild: bool) -> None:
    if CPP_EXE.exists() and not rebuild and CPP_EXE.stat().st_mtime >= CPP_SOURCE.stat().st_mtime:
        return

    command = [
        "g++",
        "-O3",
        "-DNDEBUG",
        "-std=c++17",
        str(CPP_SOURCE),
        "-o",
        str(CPP_EXE),
    ]
    subprocess.run(command, check=True, cwd=ROOT)


def parse_cpp_output(output: str) -> dict[str, float | int | str]:
    result: dict[str, float | int | str] = {}
    int_fields = {"samples", "warmup", "seed"}

    for line in output.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key in int_fields:
            result[key] = int(value)
        elif key == "language":
            result[key] = value
        else:
            result[key] = float(value)

    return result


def run_cpp_mcmc(samples: int, warmup: int, step_size: float, seed: int) -> dict[str, float | int | str]:
    command = [
        str(CPP_EXE),
        "--samples",
        str(samples),
        "--warmup",
        str(warmup),
        "--step",
        str(step_size),
        "--seed",
        str(seed),
    ]
    completed = subprocess.run(command, check=True, cwd=ROOT, capture_output=True, text=True)
    return parse_cpp_output(completed.stdout)


def summarize(results: list[dict[str, float | int | str]]) -> dict[str, float | int | str]:
    first = results[0].copy()
    timings = [float(row["elapsed_seconds"]) for row in results]
    rates = [float(row["draws_per_second"]) for row in results]
    first["elapsed_seconds"] = statistics.mean(timings)
    first["elapsed_stdev"] = statistics.stdev(timings) if len(timings) > 1 else 0.0
    first["draws_per_second"] = statistics.mean(rates)
    return first


def print_table(rows: list[dict[str, float | int | str]]) -> None:
    cxx = next(row for row in rows if row["language"] == "c++")
    python = next(row for row in rows if row["language"] == "python")
    speedup = float(python["elapsed_seconds"]) / float(cxx["elapsed_seconds"])

    print()
    print("Python vs C++ random-walk Metropolis benchmark")
    print(f"samples={python['samples']} warmup={python['warmup']} step_size={python['step_size']} seed={python['seed']}")
    print()
    print(f"{'language':<10} {'seconds':>12} {'stdev':>12} {'draws/sec':>15} {'accept':>10} {'mean':>12} {'variance':>12}")
    print("-" * 89)
    for row in rows:
        print(
            f"{row['language']:<10} "
            f"{float(row['elapsed_seconds']):>12.6f} "
            f"{float(row['elapsed_stdev']):>12.6f} "
            f"{float(row['draws_per_second']):>15,.0f} "
            f"{float(row['acceptance_rate']):>10.4f} "
            f"{float(row['mean']):>12.5f} "
            f"{float(row['variance']):>12.5f}"
        )
    print("-" * 89)
    print(f"C++ speedup vs Python: {speedup:.2f}x")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare pure Python and C++ MCMC sampling time for the same Metropolis workload."
    )
    parser.add_argument("--samples", "-n", type=int, default=1_000_000)
    parser.add_argument("--warmup", type=int, default=10_000)
    parser.add_argument("--step", "--step-size", dest="step_size", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rebuild", action="store_true", help="Force recompilation of sim.cpp.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.samples <= 0:
        raise SystemExit("--samples must be greater than 0")
    if args.warmup < 0:
        raise SystemExit("--warmup must be non-negative")
    if args.step_size <= 0:
        raise SystemExit("--step must be positive")
    if args.repeats <= 0:
        raise SystemExit("--repeats must be greater than 0")

    compile_cpp(args.rebuild)

    python_runs = [
        run_python_mcmc(args.samples, args.warmup, args.step_size, args.seed)
        for _ in range(args.repeats)
    ]
    cpp_runs = [
        run_cpp_mcmc(args.samples, args.warmup, args.step_size, args.seed)
        for _ in range(args.repeats)
    ]

    print_table([summarize(python_runs), summarize(cpp_runs)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
