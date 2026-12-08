"""
Fixed-width aligned CSV persistence and ranked leaderboard generation.
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from benchmark.runner import BenchmarkResult

_BASE_COLUMNS: Tuple[Tuple[str, int, str], ...] = (
    ("target", 24, "<"),
    ("mode", 5, "<"),
    ("grid", 4, ">"),
    ("pixels", 6, ">"),
    ("encoding", 8, "<"),
    ("neurons", 7, ">"),
    ("model", 5, ">"),
    ("bn", 2, "<"),
    ("label", 20, "<"),
    ("activations", 54, "<"),
    ("tot_n", 5, ">"),
    ("weights", 7, ">"),
    ("params_p_px", 11, ">"),
    ("seed", 4, ">"),
    ("best_pct", 8, ">"),
    ("best_step", 9, ">"),
    ("final_pct", 9, ">"),
    ("stop_step", 9, ">"),
    ("reason", 10, "<"),
    ("sec", 6, ">"),
)

_RESUME_COLS: Tuple[str, ...] = (
    "target",
    "mode",
    "grid",
    "encoding",
    "neurons",
    "model",
    "bn",
    "activations",
    "seed",
)


def load_completed_keys(csv_path: Path) -> Set[Tuple[str, ...]]:
    """
    Reads already logged unique task keys from results.csv for resume.
    """
    completed: Set[Tuple[str, ...]] = set()
    if not csv_path.is_file():
        return completed

    with csv_path.open("r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]

    if len(lines) <= 1:
        return completed

    col_map = _parse_header_map(lines[0])
    if not all(col in col_map for col in _RESUME_COLS):
        return completed

    min_len = max(col_map[col] for col in _RESUME_COLS) + 1
    for line in lines[1:]:
        parts = [cell.strip() for cell in line.split(",")]
        if len(parts) < min_len:
            continue
        key = tuple(parts[col_map[col]] for col in _RESUME_COLS)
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


def write_leaderboard(
    csv_path: Path,
    report_path: Path,
    top_n: Optional[int] = None,
) -> None:
    """
    Parses results.csv and writes a grouped, ranked leaderboard.txt file.
    """
    if not csv_path.is_file():
        return

    with csv_path.open("r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]

    if len(lines) <= 1:
        return

    col_map = _parse_header_map(lines[0])
    needed = (
        "target",
        "mode",
        "grid",
        "encoding",
        "neurons",
        "model",
        "bn",
        "label",
        "activations",
        "weights",
        "params_p_px",
        "best_pct",
        "best_step",
        "final_pct",
        "stop_step",
        "sec",
    )
    if not all(col in col_map for col in needed):
        return

    min_len = max(col_map[col] for col in needed) + 1
    grouped: Dict[Tuple[str, ...], List[List[str]]] = defaultdict(list)

    for line in lines[1:]:
        parts = [cell.strip() for cell in line.split(",")]
        if len(parts) < min_len:
            continue
        group_key = (
            parts[col_map["target"]],
            parts[col_map["mode"]],
            parts[col_map["grid"]],
            parts[col_map["encoding"]],
            parts[col_map["neurons"]],
        )
        grouped[group_key].append(parts)

    report_lines: List[str] = [
        "=" * 120,
        "PYNEVO KIT - BENCHMARK LEADERBOARD",
        "=" * 120,
        "",
    ]

    for group_key in sorted(grouped.keys()):
        target, mode, grid, encoding, neurons = group_key
        rows = grouped[group_key]
        rows.sort(
            key=lambda r: (
                -_safe_float(r[col_map["best_pct"]]),
                -_safe_float(r[col_map["final_pct"]]),
                _safe_int(r[col_map["stop_step"]]),
                _safe_float(r[col_map["sec"]]),
            )
        )

        total_runs = len(rows)
        shown = rows[:top_n] if (top_n is not None and top_n > 0) else rows
        cap_note = (
            f" (Top {len(shown)} of {total_runs})"
            if len(shown) < total_runs
            else ""
        )
        header = (
            f"TARGET: {target} | MODE: {mode.upper()} | "
            f"GRID: {grid}px | ENCODING: {encoding.upper()} | "
            f"WIDTH: {neurons}N{cap_note}"
        )
        report_lines.append(header)
        report_lines.append("-" * 120)
        report_lines.append(
            f"{'Rank':<5} {'Model':<28} {'Activations':<42} "
            f"{'Best%':>7} {'Final%':>7} {'BestStep':>8} "
            f"{'StopStep':>8} {'Weights':>8} {'P/Px':>7} {'Sec':>6}"
        )

        for rank, row in enumerate(shown, start=1):
            bn_tag = " [BN]" if row[col_map["bn"]] == "Y" else ""
            m_key = row[col_map["model"]]
            m_lbl = row[col_map["label"]]
            model_str = f"[{m_key}] {m_lbl}{bn_tag}"
            report_lines.append(
                f"{rank:<5} {model_str:<28} "
                f"{row[col_map['activations']]:<42} "
                f"{row[col_map['best_pct']]:>7} "
                f"{row[col_map['final_pct']]:>7} "
                f"{row[col_map['best_step']]:>8} "
                f"{row[col_map['stop_step']]:>8} "
                f"{row[col_map['weights']]:>8} "
                f"{row[col_map['params_p_px']]:>7} "
                f"{row[col_map['sec']]:>6}"
            )

        report_lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")


def _parse_header_map(header_line: str) -> Dict[str, int]:
    """
    Maps trimmed CSV header column names to their zero-based indices.
    """
    return {
        col.strip(): idx for idx, col in enumerate(header_line.split(","))
    }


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
    bn_flag = "Y" if result.use_bottleneck else "N"
    values: Tuple[str, ...] = (
        result.target_name,
        result.mode,
        str(result.grid_size),
        str(result.pixels),
        result.encoding,
        str(result.hidden_neurons),
        result.model_key,
        bn_flag,
        result.model_label,
        result.activations,
        str(result.total_neurons),
        str(result.total_weights),
        f"{result.params_p_px:.4f}",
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
