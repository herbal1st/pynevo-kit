"""
4D Signed Distance Field (SDF) neural shape training session.
"""

from typing import List, Optional, Tuple

import numpy as np

import config
from hypershapes.encoding4d import build_4d_labels, encode_4d_coords
from hypershapes.sdf_shapes import (
    TESSERACT_EXTENT,
    build_4d_eval_coords,
    tesseract_frame_sdf,
)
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

_VIEW_ZOOM_FACTOR: float = 1.20
_VIEW_MAX_ZOOM: float = 6.0


class HyperShapeSession:
    """
    Manages 4D SDF training, 4D rotation state, zoom, and telemetry.
    """

    def __init__(self) -> None:
        """
        Initializes archetypes, 4D eval grid, and 4D SDF neural network.
        """
        self.grid_res: int = max(8, int(config.HYPER_GRID_RES))
        self.w_res: int = max(3, int(config.HYPER_W_RES))
        self.point_radius: int = max(1, int(config.HYPER_POINT_RADIUS))
        self.surface_threshold: float = max(
            0.005, float(config.HYPER_SURFACE_THRESHOLD)
        )
        self.min_points: int = max(0, int(config.HYPER_MIN_POINTS))
        self.hidden_neurons: int = max(1, int(config.HYPER_HIDDEN_NEURONS))
        self.batch_size: int = max(1, int(config.HYPER_BATCH_SIZE))
        self.steps_per_frame: int = max(1, int(config.STUDIO_STEPS_PER_FRAME))
        self.learning_rate: float = float(config.STUDIO_LEARNING_RATE)
        self.lr_decay: float = float(config.STUDIO_LR_DECAY)
        self.fourier_freqs: int = max(1, int(config.STUDIO_FOURIER_FREQS))
        self.raw_siren_omega0: float = float(config.STUDIO_RAW_SIREN_OMEGA0)
        self.bottleneck_ratio: float = float(config.STUDIO_BOTTLENECK_RATIO)

        self.archetype_idx: int = 0
        self.use_fourier: bool = True
        self.use_bottleneck: bool = False
        self.paused: bool = False
        self.auto_rotate: bool = True
        self.selected_slot_idx: int = 0

        self.yaw: float = 0.55
        self.pitch: float = 0.35
        self.xw_angle: float = 0.40
        self.yw_angle: float = 0.25
        self.zoom: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0

        self.archetypes: Tuple[TopologyArchetype, ...] = build_archetypes(
            self.hidden_neurons, self.use_bottleneck, self.bottleneck_ratio
        )
        self.slot_activations: List[str] = init_slot_activations(
            self.active_archetype
        )

        self.eval_coords_4d: FloatArray = build_4d_eval_coords(
            self.grid_res, self.w_res
        )
        self.eval_feats_4d: FloatArray = encode_4d_coords(
            self.eval_coords_4d, self.use_fourier, self.fourier_freqs
        )
        self.input_labels: Tuple[str, ...] = build_4d_labels(
            self.use_fourier, self.fourier_freqs
        )

        self.step_count: int = 0
        self.last_loss: float = 0.0
        self.smoothed_match: float = 0.0
        self.match_history: List[float] = []

        self._target_sdf: FloatArray = tesseract_frame_sdf(
            self.eval_coords_4d
        )
        self._cached_pred_step: int = -1
        self._cached_pred_sdf: Optional[FloatArray] = None

        self.loss_fn: LossMeanSquaredError = LossMeanSquaredError()
        self.optimizer: OptimizerAdam = OptimizerAdam(
            learning_rate=self.learning_rate, decay=self.lr_decay
        )
        self.network: NeuralNetwork = self._build_initial_network()
        self.reset_training()

    @property
    def active_archetype(self) -> TopologyArchetype:
        """
        Returns the currently active topology specification.
        """
        return self.archetypes[self.archetype_idx]

    @property
    def match_percent(self) -> float:
        """
        Returns raw estimated SDF match percentage [0.0, 100.0] from MSE.
        """
        if self.step_count <= 0:
            return 0.0
        rmse = float(np.sqrt(max(0.0, self.last_loss)))
        return max(0.0, min(100.0, (1.0 - rmse) * 100.0))

    @property
    def smoothed_match_percent(self) -> float:
        """
        Returns EMA-smoothed match percentage to eliminate batch jitter.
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
        Toggles 4D coordinate encoding between Raw (X,Y,Z,W) and Fourier.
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

    def zoom_at(self, steps: int, rel_x: float, rel_y: float) -> None:
        """
        Zooms toward or away from normalized cursor offset (rel_x, rel_y).
        """
        if steps == 0:
            return

        rx = max(0.0, min(1.0, rel_x))
        ry = max(0.0, min(1.0, rel_y))
        off_x = (rx - 0.5 - self.pan_x) / max(0.25, self.zoom)
        off_y = (ry - 0.5 - self.pan_y) / max(0.25, self.zoom)

        if steps > 0:
            new_zoom = min(
                _VIEW_MAX_ZOOM, self.zoom * (_VIEW_ZOOM_FACTOR**steps)
            )
        else:
            new_zoom = max(
                1.0, self.zoom / (_VIEW_ZOOM_FACTOR ** (-steps))
            )

        if new_zoom <= 1.001:
            self.zoom = 1.0
            self.pan_x = 0.0
            self.pan_y = 0.0
            return

        self.zoom = new_zoom
        self.pan_x = (rx - 0.5) - (off_x * new_zoom)
        self.pan_y = (ry - 0.5) - (off_y * new_zoom)

    def advance_view(self, dt: float) -> None:
        """
        Smoothly advances 3D camera yaw and 4D XW rotation when active.
        """
        if not self.auto_rotate or dt <= 0.0:
            return
        self.yaw = (self.yaw + (0.35 * dt)) % (2.0 * np.pi)
        self.xw_angle = (self.xw_angle + (0.65 * dt)) % (2.0 * np.pi)

    def reset_training(self) -> None:
        """
        Rebuilds network, optimizer, features, and telemetry history.
        """
        self.input_labels = build_4d_labels(
            self.use_fourier, self.fourier_freqs
        )
        self.eval_feats_4d = encode_4d_coords(
            self.eval_coords_4d, self.use_fourier, self.fourier_freqs
        )
        self.network = self._build_initial_network()
        self.optimizer = OptimizerAdam(
            learning_rate=self.learning_rate, decay=self.lr_decay
        )
        self.step_count = 0
        self.last_loss = 0.0
        self.smoothed_match = 0.0
        self.match_history.clear()
        self._cached_pred_step = -1

    def step_batch(self) -> None:
        """
        Samples 4D coordinates in [-1, 1]^4 and executes Adam updates.
        """
        if self.paused:
            return

        half_b = self.batch_size // 2
        other_b = self.batch_size - half_b

        for _ in range(self.steps_per_frame):
            uni_pts = np.random.uniform(
                -1.0, 1.0, size=(half_b, 4)
            ).astype(np.float32)
            core_pts = np.random.uniform(
                -0.72, 0.72, size=(other_b, 4)
            ).astype(np.float32)
            coords_4d = np.vstack((uni_pts, core_pts))

            batch_x = encode_4d_coords(
                coords_4d, self.use_fourier, self.fourier_freqs
            )
            batch_y = tesseract_frame_sdf(coords_4d)

            preds = self.network.forward(batch_x, training=True)
            self.last_loss = self.loss_fn.calculate(preds, batch_y)
            dloss = self.loss_fn.backward(preds, batch_y)
            self.network.backward(dloss)
            self.optimizer.step(self.network.trainable_layers)
            self.step_count += 1

        self._cached_pred_step = -1
        curr_match = self.match_percent
        if self.smoothed_match <= 0.0:
            self.smoothed_match = curr_match
        else:
            self.smoothed_match = (
                0.90 * self.smoothed_match + 0.10 * curr_match
            )
        self.match_history.append(self.smoothed_match)

    def evaluate_target_field(self) -> FloatArray:
        """
        Returns cached ground-truth 4D SDF values across the 4D grid.
        """
        return self._target_sdf

    def evaluate_prediction_field(self) -> FloatArray:
        """
        Evaluates neural network 4D SDF across the canonical 4D grid.
        """
        if (
            self._cached_pred_sdf is not None
            and self._cached_pred_step == self.step_count
        ):
            return self._cached_pred_sdf

        self._cached_pred_sdf = self.network.forward(
            self.eval_feats_4d, training=False
        )
        self._cached_pred_step = self.step_count
        return self._cached_pred_sdf

    def inspect_probe_point(self) -> List[List[float]]:
        """
        Runs a single 4D corner probe pass and exports network activations.
        """
        ext = TESSERACT_EXTENT
        probe_4d = np.array([[ext, ext, ext, ext]], dtype=np.float32)
        feat = encode_4d_coords(
            probe_4d, self.use_fourier, self.fourier_freqs
        )
        self.network.forward(feat, training=False)
        return self.network.export_activations(sample_idx=0)

    def _build_initial_network(self) -> NeuralNetwork:
        """
        Builds a 1-output linear-head NeuralNetwork for 4D SDF regression.
        """
        in_size = len(build_4d_labels(self.use_fourier, self.fourier_freqs))
        cfg = build_network_config(
            self.active_archetype,
            self.slot_activations,
            in_size,
            use_fourier=self.use_fourier,
            raw_siren_omega0=self.raw_siren_omega0,
            output_size=1,
            output_activation="linear",
        )
        return NeuralNetwork.from_config(cfg)
