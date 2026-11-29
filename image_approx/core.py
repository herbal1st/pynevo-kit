"""
Coordinate-based neural image approximation presets and training session.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
import pygame

import config
from neural_network.losses import LossMeanSquaredError
from neural_network.math import FloatArray
from neural_network.network import NeuralNetwork
from neural_network.optimizers import OptimizerAdam

ACTIVATION_PALETTE: Tuple[str, ...] = (
    "tanh",
    "relu",
    "leaky_relu",
    "sigmoid",
    "linear",
)

_INIT_MAP: Dict[str, str] = {
    "tanh": "xavier",
    "relu": "he",
    "leaky_relu": "he",
    "sigmoid": "xavier",
    "linear": "xavier",
}

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


@dataclass(frozen=True, slots=True)
class LayerSlot:
    """
    Metadata for an interactive neuron column displayed on the UI.
    """

    slot_idx: int
    layer_idx: int
    is_side: bool
    tag: str
    width: int
    activation: str


@dataclass(frozen=True, slots=True)
class TopologyArchetype:
    """
    Immutable specification of a hidden wiring architecture.
    """

    key: str
    label: str
    layer_widths: Tuple[int, ...]
    lateral_indices: Tuple[int, ...]


def _compute_bottleneck_width(width: int) -> int:
    """
    Computes 35% compressed bottleneck width bounded by minimum 2 neurons.
    """
    return max(2, int(round(width * 0.35)))


def build_archetypes(neurons: int) -> Tuple[TopologyArchetype, ...]:
    """
    Generates the complete set of 10 structural hidden topologies.
    """
    w = max(1, neurons)
    bn = _compute_bottleneck_width(w)

    return (
        TopologyArchetype(
            key="1",
            label="Uniform Stack (3-L)",
            layer_widths=(w, w, w),
            lateral_indices=(),
        ),
        TopologyArchetype(
            key="2",
            label="Hourglass Bottleneck",
            layer_widths=(w, bn, w),
            lateral_indices=(),
        ),
        TopologyArchetype(
            key="3",
            label="Front Dual-Stream (2-L)",
            layer_widths=(w, w),
            lateral_indices=(0,),
        ),
        TopologyArchetype(
            key="4",
            label="Back Dual-Stream (2-L)",
            layer_widths=(w, w),
            lateral_indices=(1,),
        ),
        TopologyArchetype(
            key="5",
            label="Front Lateral (3-L)",
            layer_widths=(w, w, w),
            lateral_indices=(0,),
        ),
        TopologyArchetype(
            key="6",
            label="Back Lateral (3-L)",
            layer_widths=(w, w, w),
            lateral_indices=(2,),
        ),
        TopologyArchetype(
            key="7",
            label="Front Lat-Bottleneck",
            layer_widths=(w, bn, w),
            lateral_indices=(0,),
        ),
        TopologyArchetype(
            key="8",
            label="Back Lat-Bottleneck",
            layer_widths=(w, bn, w),
            lateral_indices=(2,),
        ),
        TopologyArchetype(
            key="9",
            label="Dual-Lat Sandwich",
            layer_widths=(w, w, w),
            lateral_indices=(0, 2),
        ),
        TopologyArchetype(
            key="0",
            label="Dual-Lat Bottleneck",
            layer_widths=(w, bn, w),
            lateral_indices=(0, 2),
        ),
    )


def build_coordinate_features(
    grid_size: int, use_fourier: bool, num_freqs: int
) -> Tuple[FloatArray, Tuple[str, ...]]:
    """
    Builds normalized (x, y) or Fourier-encoded features in [x, y] order.
    """
    axis = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    x_flat = gx.reshape(-1, 1)
    y_flat = gy.reshape(-1, 1)

    cols: List[FloatArray] = [x_flat, y_flat]
    labels: List[str] = ["X", "Y"]

    if use_fourier:
        for freq_idx in range(max(1, num_freqs)):
            scale = float((2**freq_idx) * np.pi)
            cols.extend(
                [
                    np.sin(x_flat * scale),
                    np.cos(x_flat * scale),
                    np.sin(y_flat * scale),
                    np.cos(y_flat * scale),
                ]
            )
            tag = f"F{freq_idx + 1}"
            labels.extend([f"SX{tag}", f"CX{tag}", f"SY{tag}", f"CY{tag}"])

    features = np.hstack(cols).astype(np.float32, copy=False)
    return features, tuple(labels)


def create_fallback_pattern(grid_size: int) -> NDArray[np.uint8]:
    """
    Generates a procedural test image mixing gradients and sharp edges.
    """
    axis = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")

    r_ch = 0.5 + 0.45 * gy
    g_ch = 0.35 + 0.45 * gx
    b_ch = 0.65 - 0.35 * (gx * gy)

    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)

    circle_mask = (gx * gx + gy * gy) < 0.28
    rgb[circle_mask] = [0.95, 0.55, 0.15]

    box_mask = (np.abs(gx + 0.35) < 0.22) & (np.abs(gy + 0.35) < 0.22)
    rgb[box_mask] = [0.15, 0.75, 0.90]

    stripe_mask = np.abs(gx - gy) < 0.08
    rgb[stripe_mask] = [0.95, 0.95, 0.95]

    clipped = np.clip(rgb * 255.0, 0.0, 255.0)
    return clipped.astype(np.uint8)


def load_image_targets(
    image_dir: str, grid_size: int
) -> List[Tuple[str, NDArray[np.uint8]]]:
    """
    Loads and downscales images from image_dir, or returns fallback.
    """
    folder = Path(image_dir)
    loaded: List[Tuple[str, NDArray[np.uint8]]] = []

    if folder.exists() and folder.is_dir():
        paths = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        for path in paths:
            try:
                raw_surf = pygame.image.load(str(path))
                scaled = pygame.transform.smoothscale(
                    raw_surf, (grid_size, grid_size)
                )
                arr = pygame.surfarray.array3d(scaled).astype(np.uint8)
                loaded.append((path.name, arr))
            except pygame.error:
                continue

    if not loaded:
        loaded.append(
            ("Procedural Pattern", create_fallback_pattern(grid_size))
        )
    return loaded


class ImageApproxSession:
    """
    Manages interactive archetypes, layer activations, and Adam optimization.
    """

    def __init__(self) -> None:
        """
        Initializes topologies, image buffers, and interactive state.
        """
        self.grid_size: int = max(8, int(config.IMAGE_GRID_SIZE))
        self.hidden_neurons: int = max(1, int(config.IMAGE_HIDDEN_NEURONS))
        self.batch_size: int = max(1, int(config.IMAGE_BATCH_SIZE))
        self.steps_per_frame: int = max(1, int(config.IMAGE_STEPS_PER_FRAME))
        self.learning_rate: float = float(config.IMAGE_LEARNING_RATE)
        self.fourier_freqs: int = max(1, int(config.IMAGE_FOURIER_FREQS))

        self.archetypes: Tuple[TopologyArchetype, ...] = build_archetypes(
            self.hidden_neurons
        )
        self.images: List[Tuple[str, NDArray[np.uint8]]] = (
            load_image_targets(config.IMAGE_DIR, self.grid_size)
        )

        self.archetype_idx: int = 0
        self.image_idx: int = 0
        self.use_fourier: bool = True
        self.paused: bool = False
        self.selected_slot_idx: int = 0

        self.slot_activations: List[str] = []
        self.step_count: int = 0
        self.last_loss: float = 0.0
        self.smoothed_match: float = 0.0
        self.match_history: List[float] = []

        self.features: FloatArray = np.empty((0, 2), dtype=np.float32)
        self.input_labels: Tuple[str, ...] = ("X", "Y")
        self.target_flat: FloatArray = np.empty((0, 3), dtype=np.float32)

        self.loss_fn: LossMeanSquaredError = LossMeanSquaredError()
        self.optimizer: OptimizerAdam = OptimizerAdam(
            learning_rate=self.learning_rate
        )
        self.network: NeuralNetwork = None

        self._sync_target_buffer()
        self._init_slot_activations()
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
        Returns (grid_size, grid_size, 3) uint8 array of target image.
        """
        return self.images[self.image_idx][1]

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
        arch = self.active_archetype
        slots: List[LayerSlot] = []
        slot_counter = 0

        for l_idx, width in enumerate(arch.layer_widths):
            h_tag = f"H-{l_idx + 1}"
            act = self.slot_activations[slot_counter]
            slots.append(
                LayerSlot(
                    slot_idx=slot_counter,
                    layer_idx=l_idx,
                    is_side=False,
                    tag=h_tag,
                    width=width,
                    activation=act,
                )
            )
            slot_counter += 1

            if l_idx in arch.lateral_indices:
                s_tag = f"S-{l_idx + 1}"
                s_act = self.slot_activations[slot_counter]
                slots.append(
                    LayerSlot(
                        slot_idx=slot_counter,
                        layer_idx=l_idx,
                        is_side=True,
                        tag=s_tag,
                        width=width,
                        activation=s_act,
                    )
                )
                slot_counter += 1

        return tuple(slots)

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
        if self.network is None:
            return 0
        return sum(
            l.weights.size + l.biases.size
            for l in self.network.trainable_layers
        )

    @property
    def layer_headers(self) -> Tuple[str, ...]:
        """
        Returns graph column titles matching active layer slots.
        """
        headers = ["INP"]
        headers.extend(slot.tag for slot in self.layer_slots)
        headers.append("OUT")
        return tuple(headers)

    def select_archetype(self, index: int) -> None:
        """
        Switches base hidden topology and restarts training.
        """
        if not 0 <= index < len(self.archetypes):
            return
        self.archetype_idx = index
        self.selected_slot_idx = 0
        self._init_slot_activations()
        self.reset_training()

    def toggle_fourier(self) -> None:
        """
        Toggles input coordinate encoding between Raw (X, Y) and Fourier.
        """
        self.use_fourier = not self.use_fourier
        self.reset_training()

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
            self.grid_size, self.use_fourier, self.fourier_freqs
        )
        in_size = self.features.shape[1]
        cfg = self._build_network_config(in_size)

        self.network = NeuralNetwork.from_config(cfg)
        self.optimizer = OptimizerAdam(learning_rate=self.learning_rate)
        self.step_count = 0
        self.last_loss = 0.0
        self.smoothed_match = 0.0
        self.match_history.clear()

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

        curr_match = self.match_percent
        if self.smoothed_match <= 0.0:
            self.smoothed_match = curr_match
        else:
            self.smoothed_match = 0.90 * self.smoothed_match + 0.10 * curr_match

        self.match_history.append(self.smoothed_match)

    def render_prediction_grid(self) -> NDArray[np.uint8]:
        """
        Evaluates grid coordinates and returns uint8 RGB display array.
        """
        preds = self.network.forward(self.features, training=False)
        rgb = np.clip(preds * 255.0, 0.0, 255.0).astype(np.uint8)
        return rgb.reshape(self.grid_size, self.grid_size, 3)

    def inspect_pixel(self, px: int, py: int) -> List[List[float]]:
        """
        Runs a single-pixel forward pass and exports activation columns.
        """
        safe_x = max(0, min(self.grid_size - 1, px))
        safe_y = max(0, min(self.grid_size - 1, py))
        flat_idx = (safe_x * self.grid_size) + safe_y

        self.network.forward(self.features[flat_idx], training=False)
        return self.network.export_activations(sample_idx=0)

    def _init_slot_activations(self) -> None:
        """
        Initializes default activations (Tanh for trunks, ReLU for sides).
        """
        arch = self.active_archetype
        acts: List[str] = []
        for l_idx in range(len(arch.layer_widths)):
            acts.append("tanh")
            if l_idx in arch.lateral_indices:
                acts.append("relu")
        self.slot_activations = acts

    def _build_network_config(self, in_size: int) -> Dict[str, Any]:
        """
        Compiles configuration dictionary for active archetype and slots.
        """
        arch = self.active_archetype
        h_acts: List[str] = []
        lat_spec: Dict[int, Dict[str, Any]] = {}
        slot_ptr = 0

        for l_idx in range(len(arch.layer_widths)):
            trunk_act = self.slot_activations[slot_ptr]
            h_acts.append(trunk_act)
            slot_ptr += 1

            if l_idx in arch.lateral_indices:
                side_act = self.slot_activations[slot_ptr]
                slot_ptr += 1
                lat_spec[l_idx] = {
                    "activation": side_act,
                    "weight_init": _INIT_MAP.get(side_act, "he"),
                    "trunk_init": _INIT_MAP.get(trunk_act, "xavier"),
                }

        first_act = h_acts[0] if h_acts else "tanh"
        return {
            "input_size": in_size,
            "output_size": 3,
            "hidden_layers": len(arch.layer_widths),
            "neurons": list(arch.layer_widths),
            "hidden_activation": h_acts,
            "output_activation": "sigmoid",
            "weight_init": _INIT_MAP.get(first_act, "xavier"),
            "lateral_spec": lat_spec,
        }

    def _sync_target_buffer(self) -> None:
        """
        Flattens and normalizes active target picture into [0.0, 1.0].
        """
        raw = self.target_grid.reshape(-1, 3).astype(np.float32)
        self.target_flat = raw / np.float32(255.0)
