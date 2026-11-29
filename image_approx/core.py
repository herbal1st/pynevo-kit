"""
Coordinate-based neural image approximation presets and training session.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray
import pygame

import config
from neural_network.losses import LossMeanSquaredError
from neural_network.math import FloatArray
from neural_network.network import NeuralNetwork
from neural_network.optimizers import OptimizerAdam

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


@dataclass(frozen=True, slots=True)
class NetworkPreset:
    """
    Immutable preset describing a candidate MLP architecture.
    """

    key: str
    label: str
    use_fourier: bool
    network_config: Dict[str, Any]


def _build_bottleneck_widths(layers: int, width: int) -> List[int]:
    """
    Calculates layer widths with a 35% compressed central bottleneck.
    """
    if layers <= 0:
        return []
    b_width = max(2, int(round(width * 0.35)))
    if layers == 1:
        return [b_width]
    if layers == 2:
        return [width, b_width]
    widths = [width] * layers
    mid = layers // 2
    widths[mid] = b_width
    return widths


def build_presets(
    hidden_layers: int, neurons: int, num_freqs: int
) -> Tuple[NetworkPreset, ...]:
    """
    Returns uniform, bottleneck, and lateral dual-stream MLP presets.
    """
    layers = max(0, hidden_layers)
    width = max(1, neurons)
    fourier_inputs = 2 + (4 * max(1, num_freqs))
    shape_tag = f"{width}x{layers}" if layers > 0 else "0"

    bn_widths = _build_bottleneck_widths(layers, width)
    bn_tag = "-".join(str(w) for w in bn_widths) if bn_widths else "0"

    lateral_cfg = {0: {"activation": "relu", "weight_init": "he"}}

    return (
        NetworkPreset(
            key="1",
            label=f"Raw Tanh (2->{shape_tag}->3)",
            use_fourier=False,
            network_config={
                "input_size": 2,
                "output_size": 3,
                "hidden_layers": layers,
                "neurons": width,
                "hidden_activation": "tanh",
                "output_activation": "sigmoid",
                "weight_init": "xavier",
            },
        ),
        NetworkPreset(
            key="2",
            label=f"Raw ReLU (2->{shape_tag}->3)",
            use_fourier=False,
            network_config={
                "input_size": 2,
                "output_size": 3,
                "hidden_layers": layers,
                "neurons": width,
                "hidden_activation": "relu",
                "output_activation": "sigmoid",
                "weight_init": "he",
            },
        ),
        NetworkPreset(
            key="3",
            label=f"Fourier Tanh ({fourier_inputs}->{shape_tag}->3)",
            use_fourier=True,
            network_config={
                "input_size": fourier_inputs,
                "output_size": 3,
                "hidden_layers": layers,
                "neurons": width,
                "hidden_activation": "tanh",
                "output_activation": "sigmoid",
                "weight_init": "xavier",
            },
        ),
        NetworkPreset(
            key="4",
            label=f"Fourier ReLU ({fourier_inputs}->{shape_tag}->3)",
            use_fourier=True,
            network_config={
                "input_size": fourier_inputs,
                "output_size": 3,
                "hidden_layers": layers,
                "neurons": width,
                "hidden_activation": "relu",
                "output_activation": "sigmoid",
                "weight_init": "he",
            },
        ),
        NetworkPreset(
            key="5",
            label=f"Fourier BN Tanh ({fourier_inputs}->{bn_tag}->3)",
            use_fourier=True,
            network_config={
                "input_size": fourier_inputs,
                "output_size": 3,
                "hidden_layers": layers,
                "neurons": bn_widths,
                "hidden_activation": "tanh",
                "output_activation": "sigmoid",
                "weight_init": "xavier",
            },
        ),
        NetworkPreset(
            key="6",
            label=f"Fourier BN ReLU ({fourier_inputs}->{bn_tag}->3)",
            use_fourier=True,
            network_config={
                "input_size": fourier_inputs,
                "output_size": 3,
                "hidden_layers": layers,
                "neurons": bn_widths,
                "hidden_activation": "relu",
                "output_activation": "sigmoid",
                "weight_init": "he",
            },
        ),
        NetworkPreset(
            key="7",
            label=f"Fourier Dual 192 ({fourier_inputs}->[{width}+{width}]-{width}->3)",
            use_fourier=True,
            network_config={
                "input_size": fourier_inputs,
                "output_size": 3,
                "hidden_layers": 2,
                "neurons": [width, width],
                "hidden_activation": ["tanh", "tanh"],
                "output_activation": "sigmoid",
                "weight_init": "xavier",
                "lateral_spec": lateral_cfg,
            },
        ),
        NetworkPreset(
            key="8",
            label=f"Fourier Lat-BN 214 ({fourier_inputs}->[{width}+{width}]-{bn_tag}->3)",
            use_fourier=True,
            network_config={
                "input_size": fourier_inputs,
                "output_size": 3,
                "hidden_layers": layers,
                "neurons": bn_widths,
                "hidden_activation": ["tanh", "tanh", "tanh"],
                "output_activation": "sigmoid",
                "weight_init": "xavier",
                "lateral_spec": lateral_cfg,
            },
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
    Manages image targets, active MLP preset, and mini-batch training.
    """

    def __init__(self) -> None:
        """
        Initializes presets, image targets, and default training state.
        """
        self.grid_size: int = max(8, int(config.IMAGE_GRID_SIZE))
        self.hidden_layers: int = max(0, int(config.IMAGE_HIDDEN_LAYERS))
        self.hidden_neurons: int = max(1, int(config.IMAGE_HIDDEN_NEURONS))
        self.batch_size: int = max(1, int(config.IMAGE_BATCH_SIZE))
        self.steps_per_frame: int = max(1, int(config.IMAGE_STEPS_PER_FRAME))
        self.learning_rate: float = float(config.IMAGE_LEARNING_RATE)
        self.fourier_freqs: int = max(1, int(config.IMAGE_FOURIER_FREQS))

        self.presets: Tuple[NetworkPreset, ...] = build_presets(
            self.hidden_layers, self.hidden_neurons, self.fourier_freqs
        )
        self.images: List[Tuple[str, NDArray[np.uint8]]] = (
            load_image_targets(config.IMAGE_DIR, self.grid_size)
        )

        self.preset_idx: int = 0
        self.image_idx: int = 0
        self.paused: bool = False
        self.step_count: int = 0
        self.last_loss: float = 0.0
        self.match_history: List[float] = []

        self.features: FloatArray = np.empty((0, 2), dtype=np.float32)
        self.input_labels: Tuple[str, ...] = ("X", "Y")
        self.target_flat: FloatArray = np.empty((0, 3), dtype=np.float32)
        self.network: NeuralNetwork = NeuralNetwork.from_config(
            self.presets[0].network_config
        )
        self.loss_fn: LossMeanSquaredError = LossMeanSquaredError()
        self.optimizer: OptimizerAdam = OptimizerAdam(
            learning_rate=self.learning_rate
        )

        self._sync_target_buffer()
        self.reset_training()

    @property
    def active_preset(self) -> NetworkPreset:
        """
        Returns the currently selected network preset.
        """
        return self.presets[self.preset_idx]

    @property
    def active_image_name(self) -> str:
        """
        Returns display name of the active target image.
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
        Returns estimated color match percentage [0.0, 100.0] from MSE.
        """
        if self.step_count <= 0:
            return 0.0
        rmse = float(np.sqrt(max(0.0, self.last_loss)))
        return max(0.0, min(100.0, (1.0 - rmse) * 100.0))

    @property
    def layer_headers(self) -> Tuple[str, ...]:
        """
        Returns column headers matching active network topology.
        """
        cfg = self.active_preset.network_config
        lat_spec = cfg.get("lateral_spec", {})
        h_layers = int(cfg.get("hidden_layers", self.hidden_layers))

        if not lat_spec:
            headers = ["INP"]
            headers.extend(f"H-{idx + 1}" for idx in range(h_layers))
            headers.append("OUT")
            return tuple(headers)

        headers = ["INP"]
        for idx in range(h_layers):
            headers.append(f"H-{idx + 1}")
            if idx in lat_spec:
                headers.append(f"S-{idx + 1}")
        headers.append("OUT")
        return tuple(headers)

    def select_preset(self, index: int) -> None:
        """
        Switches active network preset and restarts training from scratch.
        """
        if not 0 <= index < len(self.presets):
            return
        self.preset_idx = index
        self.reset_training()

    def select_image(self, delta: int) -> None:
        """
        Cycles to another target image and restarts training.
        """
        if len(self.images) <= 1:
            return
        self.image_idx = (self.image_idx + delta) % len(self.images)
        self._sync_target_buffer()
        self.reset_training()

    def reset_training(self) -> None:
        """
        Rebuilds the active network and optimizer with fresh weights.
        """
        preset = self.active_preset
        self.features, self.input_labels = build_coordinate_features(
            self.grid_size, preset.use_fourier, self.fourier_freqs
        )
        self.network = NeuralNetwork.from_config(preset.network_config)
        self.optimizer = OptimizerAdam(learning_rate=self.learning_rate)
        self.step_count = 0
        self.last_loss = 0.0
        self.match_history.clear()

    def step_batch(self) -> None:
        """
        Executes configured number of mini-batch backpropagation steps.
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

        self.match_history.append(self.match_percent)

    def render_prediction_grid(self) -> NDArray[np.uint8]:
        """
        Evaluates all coordinates and returns a uint8 RGB image grid.
        """
        preds = self.network.forward(self.features, training=False)
        rgb = np.clip(preds * 255.0, 0.0, 255.0).astype(np.uint8)
        return rgb.reshape(self.grid_size, self.grid_size, 3)

    def inspect_pixel(self, px: int, py: int) -> List[List[float]]:
        """
        Runs a single-pixel forward pass and exports layer activations.
        """
        safe_x = max(0, min(self.grid_size - 1, px))
        safe_y = max(0, min(self.grid_size - 1, py))
        flat_idx = (safe_x * self.grid_size) + safe_y

        self.network.forward(self.features[flat_idx], training=False)
        return self.network.export_activations(sample_idx=0)

    def _sync_target_buffer(self) -> None:
        """
        Flattens and normalizes the active target image into [0.0, 1.0].
        """
        raw = self.target_grid.reshape(-1, 3).astype(np.float32)
        self.target_flat = raw / np.float32(255.0)
