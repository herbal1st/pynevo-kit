"""
Media target loading and benchmark task combination builder.
"""

from dataclasses import dataclass
from itertools import combinations_with_replacement, product
from typing import List, Optional, Sequence, Tuple

import numpy as np

import config
from neural_network.layers import FloatArray
from studio.archetypes import TopologyArchetype, build_archetypes
from studio.media_loader import load_gif_targets, load_image_targets


@dataclass(frozen=True, slots=True)
class BenchmarkTarget:
    """
    Normalized target media buffers prepared for headless benchmarking.
    """

    mode: str
    name: str
    grid_size: int
    grid_w: int
    grid_h: int
    frames_flat: FloatArray
    frame_times: FloatArray

    @property
    def num_frames(self) -> int:
        """
        Returns total frame count (1 for static images).
        """
        return int(self.frames_flat.shape[0])

    @property
    def pixels(self) -> int:
        """
        Returns total spatial pixel count (grid_w * grid_h).
        """
        return self.grid_w * self.grid_h


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    """
    Immutable specification for a single headless benchmark training run.
    """

    target: BenchmarkTarget
    encoding: str
    hidden_neurons: int
    use_bottleneck: bool
    archetype: TopologyArchetype
    slot_activations: Tuple[str, ...]
    seed: int

    @property
    def activation_key(self) -> str:
        """
        Returns '+'-joined activation sequence with [trunk+side] brackets.
        """
        parts: List[str] = []
        ptr = 0
        for l_idx in range(len(self.archetype.layer_widths)):
            trunk_act = self.slot_activations[ptr]
            ptr += 1
            if l_idx in self.archetype.lateral_indices:
                side_act = self.slot_activations[ptr]
                ptr += 1
                parts.append(f"[{trunk_act}+{side_act}]")
            else:
                parts.append(trunk_act)
        return "+".join(parts)

    @property
    def bn_flag(self) -> str:
        """
        Returns 'Y' if bottleneck compression is active, else 'N'.
        """
        return "Y" if self.use_bottleneck else "N"

    @property
    def resume_key(self) -> Tuple[str, ...]:
        """
        Returns unique tuple used to skip already logged benchmark rows.
        """
        return (
            self.target.name,
            self.target.mode,
            str(self.target.grid_size),
            self.encoding,
            str(self.hidden_neurons),
            self.archetype.key,
            self.bn_flag,
            self.activation_key,
            str(self.seed),
        )


def load_benchmark_targets(
    mode: str,
    target_filter: Optional[Sequence[str]],
    resolutions: Sequence[int],
) -> List[BenchmarkTarget]:
    """
    Loads and normalizes image and/or GIF targets across resolutions.
    """
    norm_mode = mode.lower()
    allowed = (
        {name.lower() for name in target_filter}
        if target_filter is not None
        else None
    )
    unique_res = _dedupe_resolutions(resolutions)
    targets: List[BenchmarkTarget] = []

    for grid_size in unique_res:
        if norm_mode in ("image", "both"):
            raw_images = load_image_targets(config.IMAGE_DIR, grid_size)
            for name, arr in raw_images:
                if allowed is not None and name.lower() not in allowed:
                    continue
                flat = (
                    arr.reshape(1, -1, 3).astype(np.float32)
                    / np.float32(255.0)
                )
                targets.append(
                    BenchmarkTarget(
                        mode="image",
                        name=name,
                        grid_size=grid_size,
                        grid_w=int(arr.shape[0]),
                        grid_h=int(arr.shape[1]),
                        frames_flat=flat,
                        frame_times=np.empty((0,), dtype=np.float32),
                    )
                )

        if norm_mode in ("gif", "both"):
            raw_gifs = load_gif_targets(
                config.GIF_DIR,
                grid_size,
                config.GIF_MAX_FRAMES,
                config.COLOR_BG,
            )
            for gif in raw_gifs:
                if allowed is not None and gif.name.lower() not in allowed:
                    continue
                flat = (
                    gif.frames.reshape(len(gif.frames), -1, 3).astype(
                        np.float32
                    )
                    / np.float32(255.0)
                )
                times = _compute_frame_times(gif.frame_delays)
                targets.append(
                    BenchmarkTarget(
                        mode="gif",
                        name=gif.name,
                        grid_size=grid_size,
                        grid_w=int(gif.frames.shape[1]),
                        grid_h=int(gif.frames.shape[2]),
                        frames_flat=flat,
                        frame_times=times,
                    )
                )

    return targets


def build_benchmark_tasks(
    targets: Sequence[BenchmarkTarget],
    model_filter: Optional[Sequence[str]],
    encodings: Sequence[str],
    neuron_widths: Sequence[int],
    activations: Sequence[str],
    seed: int,
    bottleneck_ratio: float = config.STUDIO_BOTTLENECK_RATIO,
) -> List[BenchmarkTask]:
    """
    Generates ordered combinations across targets, models, and palettes.
    """
    allowed_models = (
        {str(k) for k in model_filter} if model_filter is not None else None
    )
    tasks: List[BenchmarkTask] = []

    for target in targets:
        for enc in encodings:
            norm_enc = enc.lower()
            for width in neuron_widths:
                for use_bn in (False, True):
                    archetypes = build_archetypes(
                        width, use_bn, bottleneck_ratio
                    )
                    for arch in archetypes:
                        if (
                            allowed_models is not None
                            and arch.key not in allowed_models
                        ):
                            continue
                        if use_bn and not arch.bottleneck_indices:
                            continue

                        combos = _build_slot_combinations(arch, activations)
                        for combo in combos:
                            tasks.append(
                                BenchmarkTask(
                                    target=target,
                                    encoding=norm_enc,
                                    hidden_neurons=width,
                                    use_bottleneck=use_bn,
                                    archetype=arch,
                                    slot_activations=combo,
                                    seed=seed,
                                )
                            )

    return tasks


def _build_slot_combinations(
    archetype: TopologyArchetype, activations: Sequence[str]
) -> List[Tuple[str, ...]]:
    """
    Builds canonical slot activation combos deduplicating lateral pairs.
    """
    layer_choices: List[List[Tuple[str, ...]]] = []
    for l_idx in range(len(archetype.layer_widths)):
        if l_idx in archetype.lateral_indices:
            pairs = list(combinations_with_replacement(activations, 2))
            layer_choices.append(pairs)
        else:
            singles = [(act,) for act in activations]
            layer_choices.append(singles)

    combos: List[Tuple[str, ...]] = []
    for grouped in product(*layer_choices):
        flat: List[str] = []
        for part in grouped:
            flat.extend(part)
        combos.append(tuple(flat))
    return combos


def _dedupe_resolutions(resolutions: Sequence[int]) -> List[int]:
    """
    Returns ordered unique positive grid sizes.
    """
    seen = set()
    unique: List[int] = []
    for res in resolutions:
        val = max(8, int(res))
        if val not in seen:
            seen.add(val)
            unique.append(val)
    return unique


def _compute_frame_times(delays: Tuple[float, ...]) -> FloatArray:
    """
    Computes normalized midpoint timestamps in [0.0, 1.0) for GIF frames.
    """
    arr = np.array(delays, dtype=np.float32)
    total = float(np.sum(arr))
    count = max(1, len(arr))

    if total <= 0.0:
        idx = np.arange(count, dtype=np.float32)
        return (idx + np.float32(0.5)) / np.float32(count)

    prefix = np.cumsum(arr[:-1], dtype=np.float32)
    starts = np.concatenate(([np.float32(0.0)], prefix))
    return (starts + (np.float32(0.5) * arr)) / np.float32(total)
