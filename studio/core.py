"""
Coordinate-based neural image approximation training session.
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
    build_zoomed_spatial_features,
)
from studio.media_loader import load_image_targets


class ImageApproxSession:
    """
    Manages interactive archetypes, layer activations, and Adam optimization.
    """

    def __init__(self) -> None:
        """
        Initializes topologies, image buffers, and training network state.
        """
        self.max_grid_size: int = max(8, int(config.IMAGE_GRID_SIZE))
        self.hidden_neurons: int = max(1, int(config.IMAGE_HIDDEN_NEURONS))
        self.batch_size: int = max(1, int(config.IMAGE_BATCH_SIZE))
        self.steps_per_frame: int = max(1, int(config.STUDIO_STEPS_PER_FRAME))
        self.learning_rate: float = float(config.STUDIO_LEARNING_RATE)
        self.lr_decay: float = float(config.STUDIO_LR_DECAY)
        self.fourier_freqs: int = max(1, int(config.STUDIO_FOURIER_FREQS))
        self.raw_siren_omega0: float = float(config.STUDIO_RAW_SIREN_OMEGA0)
        self.bottleneck_ratio: float = float(config.STUDIO_BOTTLENECK_RATIO)

        self.use_fourier: bool = True
        self.use_bottleneck: bool = False
        self.paused: bool = False
        self.selected_slot_idx: int = 0
        self.archetype_idx: int = 0
        self.image_idx: int = 0

        self.archetypes: Tuple[TopologyArchetype, ...] = build_archetypes(
            self.hidden_neurons, self.use_bottleneck, self.bottleneck_ratio
        )
        self.images: List[Tuple[str, NDArray[np.uint8]]] = (
            load_image_targets(config.IMAGE_DIR, self.max_grid_size)
        )

        self.slot_activations: List[str] = init_slot_activations(
            self.active_archetype
        )
        self.step_count: int = 0
        self.last_loss: float = 0.0
        self.smoothed_match: float = 0.0
        self.match_history: List[float] = []

        self.features: FloatArray = np.empty((0, 2), dtype=np.float32)
        self.input_labels: Tuple[str, ...] = ("X", "Y")
        self.target_flat: FloatArray = np.empty((0, 3), dtype=np.float32)
        self._cached_pred_grid: Optional[NDArray[np.uint8]] = None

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
    def active_image_name(self) -> str:
        """
        Returns filename of the active target picture.
        """
        return self.images[self.image_idx][0]

    @property
    def target_grid(self) -> NDArray[np.uint8]:
        """
        Returns (grid_w, grid_h, 3) uint8 array of target image.
        """
        return self.images[self.image_idx][1]

    @property
    def grid_w(self) -> int:
        """
        Returns horizontal pixel resolution of active target image.
        """
        return int(self.target_grid.shape[0])

    @property
    def grid_h(self) -> int:
        """
        Returns vertical pixel resolution of active target image.
        """
        return int(self.target_grid.shape[1])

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
        Toggles input coordinate encoding between Raw (X, Y) and Fourier.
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

    def select_image(self, delta: int) -> None:
        """
        Cycles target image buffer forward or backward.
        """
        if len(self.images) <= 1:
            return
        self.image_idx = (self.image_idx + delta) % len(self.images)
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

    def reset_training(self) -> None:
        """
        Reconstructs the neural network and resets optimizer and telemetry.
        """
        self.features, self.input_labels = build_coordinate_features(
            self.grid_w, self.grid_h, self.use_fourier, self.fourier_freqs
        )
        self.network = self._build_initial_network()
        self.optimizer = OptimizerAdam(
            learning_rate=self.learning_rate, decay=self.lr_decay
        )
        self.step_count = 0
        self.last_loss = 0.0
        self.smoothed_match = 0.0
        self.match_history.clear()
        self._cached_pred_grid = None

    def step_batch(self) -> None:
        """
        Executes mini-batch updates and records smoothed match progress.
        """
        if self.paused:
            return

        total_pixels = len(self.features)
        batch_n = min(self.batch_size, total_pixels)

        for _ in range(self.steps_per_frame):
            if batch_n >= total_pixels:
                batch_x = self.features
                batch_y = self.target_flat
            else:
                idx = np.random.randint(0, total_pixels, size=batch_n)
                batch_x = self.features[idx]
                batch_y = self.target_flat[idx]

            preds = self.network.forward(batch_x, training=True)
            self.last_loss = self.loss_fn.calculate(preds, batch_y)
            dloss = self.loss_fn.backward(preds, batch_y)
            self.network.backward(dloss)
            self.optimizer.step(self.network.trainable_layers)
            self.step_count += 1

        self._cached_pred_grid = None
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
        Evaluates grid coordinates and returns uint8 RGB display array.
        """
        if self._cached_pred_grid is not None:
            return self._cached_pred_grid

        preds = self.network.forward(self.features, training=False)
        rgb = np.clip(preds * 255.0, 0.0, 255.0).astype(np.uint8)
        self._cached_pred_grid = rgb.reshape(self.grid_w, self.grid_h, 3)
        return self._cached_pred_grid

    def render_zoomed_prediction(
        self,
        bounds: Tuple[float, float, float, float],
        out_w: int,
        out_h: int,
    ) -> NDArray[np.uint8]:
        """
        Evaluates neural network continuously inside zoomed crop bounds.
        """
        zoom_feats = build_zoomed_spatial_features(
            self.grid_w,
            self.grid_h,
            out_w,
            out_h,
            bounds,
            self.use_fourier,
            self.fourier_freqs,
        )
        preds = self.network.forward(zoom_feats, training=False)
        rgb = np.clip(preds * 255.0, 0.0, 255.0).astype(np.uint8)
        return rgb.reshape(out_w, out_h, 3)

    def inspect_pixel(self, px: int, py: int) -> List[List[float]]:
        """
        Runs a single-pixel forward pass and exports activation columns.
        """
        safe_x = max(0, min(self.grid_w - 1, px))
        safe_y = max(0, min(self.grid_h - 1, py))
        flat_idx = (safe_x * self.grid_h) + safe_y

        self.network.forward(self.features[flat_idx], training=False)
        return self.network.export_activations(sample_idx=0)

    def inspect_uv(self, u: float, v: float) -> List[List[float]]:
        """
        Runs a single-pixel forward pass for normalized UV coordinates.
        """
        px = int(max(0.0, min(0.999999, u)) * self.grid_w)
        py = int(max(0.0, min(0.999999, v)) * self.grid_h)
        return self.inspect_pixel(px, py)

    def _build_initial_network(self) -> NeuralNetwork:
        """
        Builds a NeuralNetwork matching active features and archetype slots.
        """
        in_size = max(2, self.features.shape[1])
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
        Flattens and normalizes active target picture into [0.0, 1.0].
        """
        raw = self.target_grid.reshape(-1, 3).astype(np.float32)
        self.target_flat = raw / np.float32(255.0)
