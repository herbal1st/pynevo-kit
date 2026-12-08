"""
Spatiotemporal coordinate-based GIF approximation training session.
"""

from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

import config
from neural_network.layers import FloatArray
from neural_network.losses import LossMeanSquaredError
from neural_network.network import NeuralNetwork
from neural_network.optimizers import OptimizerAdam
from studio.archetypes import (
    ACTIVATION_PALETTE,
    LayerSlot,
    TopologyArchetype,
    build_archetypes,
    build_layer_slots,
    build_network_config,
    init_slot_activations,
)
from studio.encoding import (
    build_coordinate_features,
    build_time_labels,
    build_zoomed_spatial_features,
    combine_spatial_and_time,
    encode_time_array,
)
from studio.media_loader import GifTarget, load_gif_targets

PLAYBACK_SPEEDS: Tuple[float, ...] = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0)
_DEFAULT_SPEED_IDX: int = 4


class GifApproxSession:
    """
    Manages stochastic (x, y, t) optimization and continuous GIF playback.
    """

    def __init__(self) -> None:
        """
        Initializes topologies, GIF buffers, playback state, and network.
        """
        self.max_grid_size: int = max(8, int(config.GIF_GRID_SIZE))
        self.max_frames: int = max(1, int(config.GIF_MAX_FRAMES))
        self.time_freqs: int = max(1, int(config.GIF_TIME_FREQS))
        self.hidden_neurons: int = max(1, int(config.GIF_HIDDEN_NEURONS))
        self.batch_size: int = max(1, int(config.GIF_BATCH_SIZE))
        self.steps_per_frame: int = max(1, int(config.STUDIO_STEPS_PER_FRAME))
        self.learning_rate: float = float(config.STUDIO_LEARNING_RATE)
        self.lr_decay: float = float(config.STUDIO_LR_DECAY)
        self.fourier_freqs: int = max(1, int(config.STUDIO_FOURIER_FREQS))
        self.raw_siren_omega0: float = float(config.STUDIO_RAW_SIREN_OMEGA0)
        self.bottleneck_ratio: float = float(config.STUDIO_BOTTLENECK_RATIO)

        self.archetype_idx: int = 0
        self.gif_idx: int = 0
        self.use_fourier: bool = True
        self.use_bottleneck: bool = False
        self.paused: bool = False
        self.playback_paused: bool = False
        self.speed_idx: int = _DEFAULT_SPEED_IDX
        self.playback_time: float = 0.0
        self.selected_slot_idx: int = 0

        self.archetypes: Tuple[TopologyArchetype, ...] = build_archetypes(
            self.hidden_neurons, self.use_bottleneck, self.bottleneck_ratio
        )
        self.gifs: List[GifTarget] = load_gif_targets(
            config.GIF_DIR,
            self.max_grid_size,
            self.max_frames,
            config.COLOR_BG,
        )

        self.slot_activations: List[str] = init_slot_activations(
            self.active_archetype
        )
        self.step_count: int = 0
        self.last_loss: float = 0.0
        self.smoothed_match: float = 0.0
        self.match_history: List[float] = []

        self.spatial_features: FloatArray = np.empty(
            (0, 2), dtype=np.float32
        )
        self.input_labels: Tuple[str, ...] = ("X", "Y", "T")
        self.target_frames_flat: FloatArray = np.empty(
            (0, 0, 3), dtype=np.float32
        )
        self.frame_starts: FloatArray = np.empty((0,), dtype=np.float32)
        self.frame_times: FloatArray = np.empty((0,), dtype=np.float32)
        self._cached_pred_grid: Optional[NDArray[np.uint8]] = None
        self._cached_pred_key: Optional[Tuple[int, float]] = None

        self.loss_fn: LossMeanSquaredError = LossMeanSquaredError()
        self.optimizer: OptimizerAdam = OptimizerAdam(
            learning_rate=self.learning_rate, decay=self.lr_decay
        )
        self.network: NeuralNetwork = self._build_initial_network()

        self._sync_target_buffer()
        self.reset_training()

    @property
    def active_archetype(self) -> TopologyArchetype:
        """
        Returns the currently active topology specification.
        """
        return self.archetypes[self.archetype_idx]

    @property
    def active_gif(self) -> GifTarget:
        """
        Returns the active GifTarget dataclass.
        """
        return self.gifs[self.gif_idx]

    @property
    def active_gif_name(self) -> str:
        """
        Returns filename of the active target animation.
        """
        return self.active_gif.name

    @property
    def grid_w(self) -> int:
        """
        Returns horizontal pixel resolution of active GIF frames.
        """
        return int(self.active_gif.frames.shape[1])

    @property
    def grid_h(self) -> int:
        """
        Returns vertical pixel resolution of active GIF frames.
        """
        return int(self.active_gif.frames.shape[2])

    @property
    def num_frames(self) -> int:
        """
        Returns number of frames in the active GIF.
        """
        return int(self.active_gif.frames.shape[0])

    @property
    def loop_duration(self) -> float:
        """
        Returns total playback loop duration in seconds.
        """
        return self.active_gif.loop_duration

    @property
    def playback_speed(self) -> float:
        """
        Returns active playback speed multiplier.
        """
        return PLAYBACK_SPEEDS[self.speed_idx]

    @property
    def current_frame_idx(self) -> int:
        """
        Maps normalized playback_time to discrete target frame index.
        """
        if self.num_frames <= 1 or len(self.frame_starts) == 0:
            return 0
        idx = int(
            np.searchsorted(
                self.frame_starts, self.playback_time, side="right"
            )
            - 1
        )
        return max(0, min(self.num_frames - 1, idx))

    @property
    def target_grid(self) -> NDArray[np.uint8]:
        """
        Returns (grid_w, grid_h, 3) uint8 array for current playback frame.
        """
        return self.active_gif.frames[self.current_frame_idx]

    @property
    def match_percent(self) -> float:
        """
        Returns raw estimated color match percentage [0.0, 100.0] from MSE.
        """
        if self.step_count <= 0:
            return 0.0
        rmse = float(np.sqrt(max(0.0, self.last_loss)))
        return max(0.0, min(100.0, (1.0 - rmse) * 100.0))

    @property
    def smoothed_match_percent(self) -> float:
        """
        Returns EMA-smoothed color match percentage to eliminate jitter.
        """
        return self.smoothed_match

    @property
    def layer_slots(self) -> Tuple[LayerSlot, ...]:
        """
        Builds ordered metadata list of visible layer columns for the UI.
        """
        return build_layer_slots(
            self.active_archetype, self.slot_activations
        )

    @property
    def total_neurons(self) -> int:
        """
        Calculates total neuron count across all hidden and lateral slots.
        """
        return sum(slot.width for slot in self.layer_slots)

    @property
    def total_weights(self) -> int:
        """
        Calculates exact count of all trainable weights and biases in model.
        """
        return sum(
            layer.weights.size + layer.biases.size
            for layer in self.network.trainable_layers
        )

    @property
    def layer_headers(self) -> Tuple[str, ...]:
        """
        Returns graph column titles matching active layer slots.
        """
        headers = ["I"]
        headers.extend(slot.tag for slot in self.layer_slots)
        headers.append("O")
        return tuple(headers)

    def select_archetype(self, index: int) -> None:
        """
        Switches base hidden topology, clears bottleneck, and restarts.
        """
        if not 0 <= index < len(self.archetypes):
            return
        self.archetype_idx = index
        self.selected_slot_idx = 0
        self.use_bottleneck = False
        self.archetypes = build_archetypes(
            self.hidden_neurons, self.use_bottleneck, self.bottleneck_ratio
        )
        self.slot_activations = init_slot_activations(self.active_archetype)
        self.reset_training()

    def toggle_fourier(self) -> None:
        """
        Toggles coordinate encoding between Raw (X, Y, T) and Fourier.
        """
        self.use_fourier = not self.use_fourier
        self.reset_training()

    def toggle_bottleneck(self) -> bool:
        """
        Toggles bottleneck compression and resets if active topology uses it.
        """
        self.use_bottleneck = not self.use_bottleneck
        self.archetypes = build_archetypes(
            self.hidden_neurons, self.use_bottleneck, self.bottleneck_ratio
        )
        if not self.active_archetype.bottleneck_indices:
            return False

        self.reset_training()
        return True

    def select_gif(self, delta: int) -> None:
        """
        Cycles active target animation forward or backward.
        """
        if len(self.gifs) <= 1:
            return
        self.gif_idx = (self.gif_idx + delta) % len(self.gifs)
        self.playback_time = 0.0
        self._sync_target_buffer()
        self.reset_training()

    def cycle_layer_activation(self, slot_idx: int, delta: int) -> None:
        """
        Steps the selected layer's activation across the palette and resets.
        """
        if not 0 <= slot_idx < len(self.slot_activations):
            return

        curr_act = self.slot_activations[slot_idx]
        curr_pos = (
            ACTIVATION_PALETTE.index(curr_act)
            if curr_act in ACTIVATION_PALETTE
            else 0
        )
        new_pos = (curr_pos + delta) % len(ACTIVATION_PALETTE)
        self.slot_activations[slot_idx] = ACTIVATION_PALETTE[new_pos]
        self.reset_training()

    def step_playback_speed(self, delta: int) -> None:
        """
        Adjusts playback speed multiplier within discrete slow/fast steps.
        """
        new_idx = self.speed_idx + delta
        self.speed_idx = max(0, min(len(PLAYBACK_SPEEDS) - 1, new_idx))

    def advance_playback(self, dt: float) -> None:
        """
        Advances normalized loop time using elapsed wall seconds and speed.
        """
        if self.playback_paused or dt <= 0.0:
            return
        dur = max(0.05, self.loop_duration)
        step = (dt * self.playback_speed) / dur
        self.playback_time = (self.playback_time + step) % 1.0

    def scrub_time(self, direction: int) -> None:
        """
        Freezes playback and steps normalized time by speed-scaled frames.
        """
        self.playback_paused = True
        step = (direction * self.playback_speed) / float(
            max(1, self.num_frames)
        )
        self.playback_time = (self.playback_time + step) % 1.0

    def reset_training(self) -> None:
        """
        Reconstructs spatial grid, network, optimizer, and match history.
        """
        spatial_feats, spatial_labels = build_coordinate_features(
            self.grid_w, self.grid_h, self.use_fourier, self.fourier_freqs
        )
        time_labels = build_time_labels(self.use_fourier, self.time_freqs)
        self.spatial_features = spatial_feats
        self.input_labels = spatial_labels + time_labels

        self.network = self._build_initial_network()
        self.optimizer = OptimizerAdam(
            learning_rate=self.learning_rate, decay=self.lr_decay
        )
        self.step_count = 0
        self.last_loss = 0.0
        self.smoothed_match = 0.0
        self.match_history.clear()
        self._cached_pred_grid = None
        self._cached_pred_key = None

    def step_batch(self) -> None:
        """
        Samples random (x, y, t) batches across all frames and trains.
        """
        if self.paused:
            return

        num_f = max(1, self.num_frames)
        num_px = max(1, len(self.spatial_features))
        batch_n = self.batch_size

        for _ in range(self.steps_per_frame):
            f_idx = np.random.randint(0, num_f, size=batch_n)
            p_idx = np.random.randint(0, num_px, size=batch_n)

            t_vals = self.frame_times[f_idx]
            t_feat = encode_time_array(
                t_vals, self.use_fourier, self.time_freqs
            )
            batch_x = np.hstack(
                (self.spatial_features[p_idx], t_feat)
            ).astype(np.float32, copy=False)
            batch_y = self.target_frames_flat[f_idx, p_idx]

            preds = self.network.forward(batch_x, training=True)
            self.last_loss = self.loss_fn.calculate(preds, batch_y)
            dloss = self.loss_fn.backward(preds, batch_y)
            self.network.backward(dloss)
            self.optimizer.step(self.network.trainable_layers)
            self.step_count += 1

        self._cached_pred_key = None
        curr_match = self.match_percent
        if self.smoothed_match <= 0.0:
            self.smoothed_match = curr_match
        else:
            self.smoothed_match = (
                0.90 * self.smoothed_match + 0.10 * curr_match
            )

        self.match_history.append(self.smoothed_match)

    def render_prediction_grid(self) -> NDArray[np.uint8]:
        """
        Evaluates all grid pixels at active continuous playback_time.
        """
        cache_key = (self.step_count, round(self.playback_time, 5))
        if (
            self._cached_pred_grid is not None
            and self._cached_pred_key == cache_key
        ):
            return self._cached_pred_grid

        frame_x = combine_spatial_and_time(
            self.spatial_features,
            self.playback_time,
            self.use_fourier,
            self.time_freqs,
        )
        preds = self.network.forward(frame_x, training=False)
        rgb = np.clip(preds * 255.0, 0.0, 255.0).astype(np.uint8)
        self._cached_pred_grid = rgb.reshape(self.grid_w, self.grid_h, 3)
        self._cached_pred_key = cache_key
        return self._cached_pred_grid

    def render_zoomed_prediction(
        self,
        bounds: Tuple[float, float, float, float],
        out_w: int,
        out_h: int,
    ) -> NDArray[np.uint8]:
        """
        Evaluates continuous network output inside zoomed bounds at active t.
        """
        zoom_spatial = build_zoomed_spatial_features(
            self.grid_w,
            self.grid_h,
            out_w,
            out_h,
            bounds,
            self.use_fourier,
            self.fourier_freqs,
        )
        frame_x = combine_spatial_and_time(
            zoom_spatial,
            self.playback_time,
            self.use_fourier,
            self.time_freqs,
        )
        preds = self.network.forward(frame_x, training=False)
        rgb = np.clip(preds * 255.0, 0.0, 255.0).astype(np.uint8)
        return rgb.reshape(out_w, out_h, 3)

    def inspect_pixel(self, px: int, py: int) -> List[List[float]]:
        """
        Runs single-pixel pass at active playback_time and exports layers.
        """
        safe_x = max(0, min(self.grid_w - 1, px))
        safe_y = max(0, min(self.grid_h - 1, py))
        flat_idx = (safe_x * self.grid_h) + safe_y

        row = self.spatial_features[flat_idx : flat_idx + 1]
        sample_x = combine_spatial_and_time(
            row, self.playback_time, self.use_fourier, self.time_freqs
        )
        self.network.forward(sample_x, training=False)
        return self.network.export_activations(sample_idx=0)

    def inspect_uv(self, u: float, v: float) -> List[List[float]]:
        """
        Runs single-pixel pass for normalized UV coordinates at active t.
        """
        px = int(max(0.0, min(0.999999, u)) * self.grid_w)
        py = int(max(0.0, min(0.999999, v)) * self.grid_h)
        return self.inspect_pixel(px, py)

    def _build_initial_network(self) -> NeuralNetwork:
        """
        Builds a NeuralNetwork matching active spatiotemporal input size.
        """
        time_dim = len(build_time_labels(self.use_fourier, self.time_freqs))
        in_size = max(3, self.spatial_features.shape[1] + time_dim)
        cfg = build_network_config(
            self.active_archetype,
            self.slot_activations,
            in_size,
            use_fourier=self.use_fourier,
            raw_siren_omega0=self.raw_siren_omega0,
        )
        return NeuralNetwork.from_config(cfg)

    def _sync_target_buffer(self) -> None:
        """
        Flattens GIF frames to [0.0, 1.0] and computes loop timestamps.
        """
        gif = self.active_gif
        raw = gif.frames.reshape(len(gif.frames), -1, 3).astype(np.float32)
        self.target_frames_flat = raw / np.float32(255.0)

        delays = np.array(gif.frame_delays, dtype=np.float32)
        total = float(np.sum(delays))
        n_frames = max(1, len(delays))

        if total <= 0.0:
            idx_arr = np.arange(n_frames, dtype=np.float32)
            self.frame_starts = idx_arr / np.float32(n_frames)
            self.frame_times = (idx_arr + np.float32(0.5)) / np.float32(
                n_frames
            )
            return

        prefix = np.cumsum(delays[:-1], dtype=np.float32)
        cum_starts = np.concatenate(([np.float32(0.0)], prefix))
        self.frame_starts = cum_starts / np.float32(total)
        midpoints = cum_starts + (np.float32(0.5) * delays)
        self.frame_times = midpoints / np.float32(total)
