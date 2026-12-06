"""
Media target loading and benchmark task combination builder.
"""

from dataclasses import dataclass
from itertools import product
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


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    """
    Immutable specification for a single headless benchmark training run.
    """

    target: BenchmarkTarget
    encoding: str
    hidden_neurons: int
    archetype: TopologyArchetype
    slot_activations: Tuple[str, ...]
    seed: int

    @property
    def activation_key(self) -> str:
        """
        Returns '+'-joined activation sequence identifier.
        """
        return "+".join(self.slot_activations)

    @property
    def resume_key(self) -> Tuple[str, ...]:
        """
        Returns unique tuple used to skip already logged benchmark rows.
        """
        return (
            self.target.name,
            self.target.mode,
            self.encoding,
            str(self.hidden_neurons),
            self.archetype.key,
            self.activation_key,
            str(self.seed),
        )


def load_benchmark_targets(
    mode: str, target_filter: Optional[Sequence[str]]
) -> List[BenchmarkTarget]:
    """
    Loads and normalizes image and/or GIF targets matching target_filter.
    """
    norm_mode = mode.lower()
    allowed = (
        {name.lower() for name in target_filter}
        if target_filter is not None
        else None
    )
    targets: List[BenchmarkTarget] = []

    if norm_mode in ("image", "both"):
        raw_images = load_image_targets(
            config.IMAGE_DIR, config.IMAGE_GRID_SIZE
        )
        for name, arr in raw_images:
            if allowed is not None and name.lower() not in allowed:
                continue
            flat = arr.reshape(1, -1, 3).astype(np.float32) / np.float32(255.0)
            targets.append(
                BenchmarkTarget(
                    mode="image",
                    name=name,
                    grid_w=int(arr.shape[0]),
                    grid_h=int(arr.shape[1]),
                    frames_flat=flat,
                    frame_times=np.empty((0,), dtype=np.float32),
                )
            )

    if norm_mode in ("gif", "both"):
        raw_gifs = load_gif_targets(
            config.GIF_DIR,
            config.GIF_GRID_SIZE,
            config.GIF_MAX_FRAMES,
            config.COLOR_BG,
        )
        for gif in raw_gifs:
            if allowed is not None and gif.name.lower() not in allowed:
                continue
            flat = (
                gif.frames.reshape(len(gif.frames), -1, 3).astype(np.float32)
                / np.float32(255.0)
            )
            times = _compute_frame_times(gif.frame_delays)
            targets.append(
                BenchmarkTarget(
                    mode="gif",
                    name=gif.name,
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
                archetypes = build_archetypes(width)
                for arch in archetypes:
                    if (
                        allowed_models is not None
                        and arch.key not in allowed_models
                    ):
                        continue

                    slots = _count_slots(arch)
                    for combo in product(activations, repeat=slots):
                        tasks.append(
                            BenchmarkTask(
                                target=target,
                                encoding=norm_enc,
                                hidden_neurons=width,
                                archetype=arch,
                                slot_activations=combo,
                                seed=seed,
                            )
                        )

    return tasks


def _count_slots(archetype: TopologyArchetype) -> int:
    """
    Counts total trunk and lateral side-stream activation slots.
    """
    return len(archetype.layer_widths) + len(archetype.lateral_indices)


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
