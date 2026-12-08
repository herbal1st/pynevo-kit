"""
Double-click and CLI entry point for headless benchmark sweeps.
"""

import os
from pathlib import Path
import sys
import traceback

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
os.chdir(_PROJECT_ROOT)
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

from benchmark import bench_config
from benchmark.runner import run_benchmark_task
from benchmark.storage import (
    append_result_row,
    load_completed_keys,
    write_leaderboard,
)
from benchmark.tasks import build_benchmark_tasks, load_benchmark_targets


def main() -> None:
    """
    Loads targets, resumes skipped runs, executes pending sweeps, and logs.
    """
    out_dir = Path(bench_config.BENCH_RESULTS_DIR)
    csv_path = out_dir / "results.csv"
    report_path = out_dir / "leaderboard.txt"
    top_n = bench_config.BENCH_LEADERBOARD_TOP_N

    print("PyNevo Kit - Headless Benchmark Suite")
    print(
        f"Mode: {bench_config.BENCH_MODE} | "
        f"Models: {bench_config.BENCH_MODELS or 'ALL'} | "
        f"Resolutions: {bench_config.BENCH_RESOLUTIONS} | "
        f"Encodings: {bench_config.BENCH_ENCODINGS} | "
        f"Widths: {bench_config.BENCH_HIDDEN_NEURONS}"
    )
    print(
        f"MaxSteps: {bench_config.BENCH_MAX_STEPS} | "
        f"EvalEvery: {bench_config.BENCH_EVAL_EVERY} | "
        f"Patience: {bench_config.BENCH_PATIENCE} "
        f"(min_delta={bench_config.BENCH_MIN_DELTA}%)"
    )

    targets = load_benchmark_targets(
        bench_config.BENCH_MODE,
        bench_config.BENCH_TARGETS,
        bench_config.BENCH_RESOLUTIONS,
    )
    if not targets:
        print("No matching targets found.")
        return

    all_tasks = build_benchmark_tasks(
        targets=targets,
        model_filter=bench_config.BENCH_MODELS,
        encodings=bench_config.BENCH_ENCODINGS,
        neuron_widths=bench_config.BENCH_HIDDEN_NEURONS,
        activations=bench_config.BENCH_ACTIVATIONS,
        seed=bench_config.BENCH_SEED,
    )

    completed = load_completed_keys(csv_path)
    pending = [t for t in all_tasks if t.resume_key not in completed]

    print(
        f"Tasks total: {len(all_tasks)} | "
        f"Skipped: {len(all_tasks) - len(pending)} | "
        f"Pending: {len(pending)}"
    )
    if not pending:
        write_leaderboard(csv_path, report_path, top_n=top_n)
        print("All configured benchmark tasks are already completed.")
        return

    try:
        total_pending = len(pending)
        for idx, task in enumerate(pending, start=1):
            result = run_benchmark_task(task)
            append_result_row(
                csv_path, result, bench_config.BENCH_CHECKPOINTS
            )
            bn_tag = " [BN]" if result.use_bottleneck else ""
            print(
                f"[{idx}/{total_pending}] {result.target_name} "
                f"({result.grid_size}px) | "
                f"M{result.model_key}{bn_tag} {result.encoding} "
                f"{result.hidden_neurons}N | {result.activations} -> "
                f"best {result.best_match:.2f}% @ {result.best_step} | "
                f"stop {result.stopped_step} ({result.stop_reason}) | "
                f"{result.elapsed_sec:.2f}s"
            )
    except KeyboardInterrupt:
        print("\nBenchmark interrupted. Progress saved.")
    finally:
        write_leaderboard(csv_path, report_path, top_n=top_n)
        print(f"Results CSV : {csv_path}")
        print(f"Leaderboard : {report_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    finally:
        if sys.stdin and sys.stdin.isatty():
            input("\nPress Enter to exit...")
