"""
Headless neural network training loop with deterministic validation.
"""

from dataclasses import dataclass
import time
from typing import Dict, Tuple

import numpy as np

from benchmark import bench_config
from benchmark.tasks import BenchmarkTarget, BenchmarkTask
import config
from neural_network.layers import FloatArray
from neural_network.losses import LossMeanSquaredError
from neural_network.network import NeuralNetwork
from neural_network.optimizers import OptimizerAdam
from studio.archetypes import build_network_config
from studio.encoding import (
    build_coordinate_features,
    build_time_labels,
    combine_spatial_and_time,
    encode_time_array,
)

_FULL_EVAL_CHUNK: int = 16384


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """
    Complete telemetry and checkpoint summary for one finished run.
    """

    target_name: str
    mode: str
    grid_size: int
    pixels: int
    encoding: str
    hidden_neurons: int
    model_key: str
    use_bottleneck: bool
    model_label: str
    activations: str
    total_neurons: int
    total_weights: int
    params_p_px: float
    seed: int
    best_match: float
    best_step: int
    final_match: float
    stopped_step: int
    stop_reason: str
    elapsed_sec: float
    checkpoint_matches: Dict[int, float]


def run_benchmark_task(task: BenchmarkTask) -> BenchmarkResult:
    """
    Executes one seeded headless training run with patience early stopping.
    """
    np.random.seed(task.seed)
    use_fourier = task.encoding == "fourier"
    target = task.target

    spatial_feats, _ = build_coordinate_features(
        target.grid_w,
        target.grid_h,
        use_fourier,
        config.STUDIO_FOURIER_FREQS,
    )
    if target.mode == "gif":
        time_labels = build_time_labels(use_fourier, config.GIF_TIME_FREQS)
        in_size = max(3, spatial_feats.shape[1] + len(time_labels))
        batch_size = config.GIF_BATCH_SIZE
        val_x, val_y = _build_gif_val_sample(
            target, spatial_feats, use_fourier
        )
    else:
        in_size = max(2, spatial_feats.shape[1])
        batch_size = config.IMAGE_BATCH_SIZE
        val_x = spatial_feats
        val_y = target.frames_flat[0]

    cfg = build_network_config(
        task.archetype,
        list(task.slot_activations),
        in_size,
        use_fourier=use_fourier,
        raw_siren_omega0=config.STUDIO_RAW_SIREN_OMEGA0,
    )
    network = NeuralNetwork.from_config(cfg)
    loss_fn = LossMeanSquaredError()
    optimizer = OptimizerAdam(
        learning_rate=config.STUDIO_LEARNING_RATE,
        decay=config.STUDIO_LR_DECAY,
    )

    total_neurons = sum(task.archetype.layer_widths) + sum(
        task.archetype.layer_widths[i] for i in task.archetype.lateral_indices
    )
    total_weights = sum(
        layer.weights.size + layer.biases.size
        for layer in network.trainable_layers
    )
    pixels = target.pixels
    params_p_px = float(total_weights) / float(max(1, pixels))

    max_steps = max(1, bench_config.BENCH_MAX_STEPS)
    eval_every = max(1, bench_config.BENCH_EVAL_EVERY)
    patience = max(eval_every, bench_config.BENCH_PATIENCE)
    min_delta = float(bench_config.BENCH_MIN_DELTA)
    checkpoint_set = set(bench_config.BENCH_CHECKPOINTS)

    best_match = 0.0
    best_step = 0
    patience_best = 0.0
    patience_step = 0
    last_val_match = 0.0
    stopped_step = max_steps
    stop_reason = "max_steps"
    checkpoint_matches: Dict[int, float] = {}

    num_frames = target.num_frames
    num_pixels = len(spatial_feats)
    t_start = time.perf_counter()

    for step in range(1, max_steps + 1):
        if target.mode == "gif":
            f_idx = np.random.randint(0, num_frames, size=batch_size)
            p_idx = np.random.randint(0, num_pixels, size=batch_size)
            t_feat = encode_time_array(
                target.frame_times[f_idx], use_fourier, config.GIF_TIME_FREQS
            )
            batch_x = np.hstack(
                (spatial_feats[p_idx], t_feat)
            ).astype(np.float32, copy=False)
            batch_y = target.frames_flat[f_idx, p_idx]
        else:
            if batch_size >= num_pixels:
                batch_x = spatial_feats
                batch_y = val_y
            else:
                p_idx = np.random.randint(0, num_pixels, size=batch_size)
                batch_x = spatial_feats[p_idx]
                batch_y = val_y[p_idx]

        preds = network.forward(batch_x, training=True)
        dloss = loss_fn.backward(preds, batch_y)
        network.backward(dloss)
        optimizer.step(network.trainable_layers)

        is_eval = (
            step % eval_every == 0
            or step in checkpoint_set
            or step == max_steps
        )
        if not is_eval:
            continue

        last_val_match = _eval_match(network, loss_fn, val_x, val_y)
        if step in checkpoint_set:
            checkpoint_matches[step] = last_val_match

        if last_val_match > best_match:
            best_match = last_val_match
            best_step = step

        if last_val_match >= patience_best + min_delta:
            patience_best = last_val_match
            patience_step = step
        elif step - patience_step >= patience:
            stopped_step = step
            stop_reason = "early_stop"
            break

    if target.mode == "gif" and bench_config.BENCH_GIF_FULL_EVAL:
        final_match = _eval_gif_full_grid(
            network, loss_fn, target, spatial_feats, use_fourier
        )
    else:
        final_match = last_val_match

    elapsed = time.perf_counter() - t_start
    return BenchmarkResult(
        target_name=target.name,
        mode=target.mode,
        grid_size=target.grid_size,
        pixels=pixels,
        encoding=task.encoding,
        hidden_neurons=task.hidden_neurons,
        model_key=task.archetype.key,
        use_bottleneck=task.use_bottleneck,
        model_label=task.archetype.label,
        activations=task.activation_key,
        total_neurons=total_neurons,
        total_weights=total_weights,
        params_p_px=params_p_px,
        seed=task.seed,
        best_match=best_match,
        best_step=best_step,
        final_match=final_match,
        stopped_step=stopped_step,
        stop_reason=stop_reason,
        elapsed_sec=elapsed,
        checkpoint_matches=checkpoint_matches,
    )


def _mse_to_match(mse: float) -> float:
    """
    Converts scalar MSE loss into [0.0, 100.0] match percentage.
    """
    rmse = float(np.sqrt(max(0.0, mse)))
    return max(0.0, min(100.0, (1.0 - rmse) * 100.0))


def _eval_match(
    network: NeuralNetwork,
    loss_fn: LossMeanSquaredError,
    val_x: FloatArray,
    val_y: FloatArray,
) -> float:
    """
    Evaluates deterministic validation match percentage in chunks.
    """
    total = len(val_x)
    if total <= _FULL_EVAL_CHUNK:
        preds = network.forward(val_x, training=False)
        mse = loss_fn.calculate(preds, val_y)
        return _mse_to_match(mse)

    sq_err_sum = 0.0
    for start in range(0, total, _FULL_EVAL_CHUNK):
        end = min(total, start + _FULL_EVAL_CHUNK)
        preds = network.forward(val_x[start:end], training=False)
        diff = val_y[start:end] - preds
        sq_err_sum += float(np.mean(diff * diff)) * (end - start)

    return _mse_to_match(sq_err_sum / float(total))


def _build_gif_val_sample(
    target: BenchmarkTarget,
    spatial_feats: FloatArray,
    use_fourier: bool,
) -> Tuple[FloatArray, FloatArray]:
    """
    Builds a fixed deterministic validation slice across all GIF frames.
    """
    num_f = target.num_frames
    num_px = len(spatial_feats)
    total = num_f * num_px
    sample_n = min(total, max(256, bench_config.BENCH_GIF_VAL_SAMPLES))

    flat_indices = np.linspace(0, total - 1, sample_n, dtype=int)
    f_idx = flat_indices // num_px
    p_idx = flat_indices % num_px

    t_feat = encode_time_array(
        target.frame_times[f_idx], use_fourier, config.GIF_TIME_FREQS
    )
    val_x = np.hstack(
        (spatial_feats[p_idx], t_feat)
    ).astype(np.float32, copy=False)
    val_y = target.frames_flat[f_idx, p_idx]
    return val_x, val_y


def _eval_gif_full_grid(
    network: NeuralNetwork,
    loss_fn: LossMeanSquaredError,
    target: BenchmarkTarget,
    spatial_feats: FloatArray,
    use_fourier: bool,
) -> float:
    """
    Evaluates exact MSE across every frame and pixel of a GIF target.
    """
    sq_err_sum = 0.0
    num_frames = target.num_frames
    _ = loss_fn

    for f_idx in range(num_frames):
        frame_x = combine_spatial_and_time(
            spatial_feats,
            float(target.frame_times[f_idx]),
            use_fourier,
            config.GIF_TIME_FREQS,
        )
        preds = network.forward(frame_x, training=False)
        diff = target.frames_flat[f_idx] - preds
        sq_err_sum += float(np.mean(diff * diff))

    return _mse_to_match(sq_err_sum / float(max(1, num_frames)))
