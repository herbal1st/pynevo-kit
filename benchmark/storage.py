"""
Fixed-width aligned CSV persistence and ranked leaderboard generation.
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

from benchmark.runner import BenchmarkResult

_BASE_COLUMNS: Tuple[Tuple[str, int, str], ...] = (
    ("target", 24, "<"),
    ("mode", 5, "<"),
    ("encoding", 8, "<"),
    ("neurons", 7, ">"),
    ("model", 5, ">"),
    ("label", 20, "<"),
    ("activations", 44, "<"),
    ("tot_n", 5, ">"),
    ("weights", 7, ">"),
    ("seed", 4, ">"),
    ("best_pct", 8, ">"),
    ("best_step", 9, ">"),
    ("final_pct", 9, ">"),
    ("stop_step", 9, ">"),
    ("reason", 10, "<"),
    ("sec", 6, ">"),
)


def load_completed_keys(csv_path: Path) -> Set[Tuple[str, ...]]:
    """
    Reads already logged unique task keys from results.csv for resume.
    """
    completed: Set[Tuple[str, ...]] = set()
    if not csv_path.is_file():
        return completed

    with csv_path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()

    for line in lines[1:]:
        parts = [cell.strip() for cell in line.split(",")]
        if len(parts) < 10:
            continue
        key = (
            parts[0],
            parts[1],
            parts[2],
            parts[3],
            parts[4],
            parts[6],
            parts[9],
        )
        completed.add(key)

    return completed


def append_result_row(
    csv_path: Path,
    result: BenchmarkResult,
    checkpoints: Sequence[int],
) -> None:
    """
    Appends one fixed-width space-aligned result row to results.csv.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)

    with csv_path.open("a", encoding="utf-8") as handle:
        if needs_header:
            handle.write(_format_header(checkpoints) + "\n")
        handle.write(_format_result_row(result, checkpoints) + "\n")
        handle.flush()


def write_leaderboard(csv_path: Path, report_path: Path) -> None:
    """
    Parses results.csv and writes a grouped, ranked leaderboard.txt file.
    """
    if not csv_path.is_file():
        return

    with csv_path.open("r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]

    if len(lines) <= 1:
        return

    grouped: Dict[Tuple[str, str, str, str], List[List[str]]] = defaultdict(
        list
    )
    for line in lines[1:]:
        parts = [cell.strip() for cell in line.split(",")]
        if len(parts) < 16:
            continue
        group_key = (parts[0], parts[1], parts[2], parts[3])
        grouped[group_key].append(parts)

    report_lines: List[str] = [
        "=" * 100,
        "PYNEVO KIT - BENCHMARK LEADERBOARD",
        "=" * 100,
        "",
    ]

    for group_key in sorted(grouped.keys()):
        target, mode, encoding, neurons = group_key
        rows = grouped[group_key]
        rows.sort(
            key=lambda r: (
                -_safe_float(r[10]),
                -_safe_float(r[12]),
                _safe_int(r[13]),
                _safe_float(r[15]),
            )
        )

        header = (
            f"TARGET: {target} | MODE: {mode.upper()} | "
            f"ENCODING: {encoding.upper()} | WIDTH: {neurons}N"
        )
        report_lines.append(header)
        report_lines.append("-" * 100)
        report_lines.append(
            f"{'Rank':<5} {'Model':<24} {'Activations':<34} "
            f"{'Best%':>7} {'Final%':>7} {'BestStep':>8} "
            f"{'StopStep':>8} {'Weights':>8} {'Sec':>6}"
        )

        for rank, row in enumerate(rows, start=1):
            model_str = f"[{row[4]}] {row[5]}"
            report_lines.append(
                f"{rank:<5} {model_str:<24} {row[6]:<34} "
                f"{row[10]:>7} {row[12]:>7} {row[11]:>8} "
                f"{row[13]:>8} {row[8]:>8} {row[15]:>6}"
            )

        report_lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")


def _format_header(checkpoints: Sequence[int]) -> str:
    """
    Formats aligned CSV header line including checkpoint step columns.
    """
    cells = [
        f"{name:{align}{width}}" for name, width, align in _BASE_COLUMNS
    ]
    for step in checkpoints:
        cells.append(f"{f's{step}':>7}")
    return " , ".join(cells)


def _format_result_row(
    result: BenchmarkResult, checkpoints: Sequence[int]
) -> str:
    """
    Formats one BenchmarkResult into fixed-width comma-separated fields.
    """
    values: Tuple[str, ...] = (
        result.target_name,
        result.mode,
        result.encoding,
        str(result.hidden_neurons),
        result.model_key,
        result.model_label,
        result.activations,
        str(result.total_neurons),
        str(result.total_weights),
        str(result.seed),
        f"{result.best_match:.2f}",
        str(result.best_step),
        f"{result.final_match:.2f}",
        str(result.stopped_step),
        result.stop_reason,
        f"{result.elapsed_sec:.2f}",
    )
    cells = [
        f"{val:{align}{width}}"
        for val, (_, width, align) in zip(values, _BASE_COLUMNS)
    ]
    for step in checkpoints:
        if step in result.checkpoint_matches:
            cells.append(f"{result.checkpoint_matches[step]:>7.2f}")
        else:
            cells.append(f"{'-':>7}")
    return " , ".join(cells)


def _safe_float(text: str) -> float:
    """
    Parses float safely, returning 0.0 on invalid input.
    """
    try:
        return float(text)
    except ValueError:
        return 0.0


def _safe_int(text: str) -> int:
    """
    Parses int safely, returning 0 on invalid input.
    """
    try:
        return int(text)
    except ValueError:
        return 0
