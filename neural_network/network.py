"""
Minimalist configurable Multi-Layer Perceptron container.
"""

import json
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)

import numpy as np
from numpy.typing import DTypeLike, NDArray

from neural_network.math import (
    ActivationLeakyReLU,
    ActivationLinear,
    ActivationReLU,
    ActivationSigmoid,
    ActivationTanh,
    FloatArray,
    LateralDenseBlock,
    LayerDropout,
    NeuralDenseLayer,
    SoftmaxLayer,
)

T = TypeVar("T")
LayerComponent = Union[
    NeuralDenseLayer,
    LateralDenseBlock,
    LayerDropout,
    ActivationLinear,
    ActivationReLU,
    ActivationLeakyReLU,
    ActivationTanh,
    ActivationSigmoid,
    SoftmaxLayer,
]
_ACTIVATION_TYPES = (
    ActivationLinear,
    ActivationReLU,
    ActivationLeakyReLU,
    ActivationTanh,
    ActivationSigmoid,
    SoftmaxLayer,
)


def _create_activation(
    name: str, kwargs: Optional[Dict[str, Any]] = None
) -> LayerComponent:
    """
    Instantiates an activation layer by name across the 5-function palette.
    """
    key = name.lower()
    if key == "linear":
        return ActivationLinear()
    if key == "relu":
        return ActivationReLU()
    if key in ("leaky_relu", "leakyrelu"):
        return ActivationLeakyReLU(**(kwargs or {}))
    if key == "tanh":
        return ActivationTanh()
    if key == "sigmoid":
        return ActivationSigmoid()
    if key == "softmax":
        return SoftmaxLayer(**(kwargs or {}))
    raise ValueError(f"Unknown activation: {name}")


def _resolve_sequence(
    value: Union[T, Sequence[T]], count: int, name: str
) -> List[T]:
    """
    Expands a scalar or validates a sequence to match layer count.
    """
    if count == 0:
        return []
    if isinstance(value, (list, tuple)):
        if len(value) != count:
            raise ValueError(
                f"{name} length ({len(value)}) must match "
                f"hidden_layers ({count})."
            )
        return list(value)
    return [value] * count


def _normalize_npz_path(file_path: Union[str, Path]) -> Path:
    """
    Normalizes a file path to use the .npz extension.
    """
    path = Path(file_path)
    if path.suffix != ".npz":
        return path.with_suffix(".npz")
    return path


class NeuralNetwork:
    """
    Manages sequential forward and backward passes for an ordered MLP.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_layers: Optional[int] = None,
        neurons: Union[int, Sequence[int]] = 64,
        hidden_activation: Union[str, Sequence[str]] = "relu",
        output_activation: str = "linear",
        dropout_rate: Union[float, Sequence[float]] = 0.0,
        weight_init: str = "normal",
        weight_scale: float = 0.01,
        weight_l1: float = 0.0,
        weight_l2: float = 0.0,
        bias_l1: float = 0.0,
        bias_l2: float = 0.0,
        dtype: DTypeLike = np.float32,
        activation_kwargs: Optional[Dict[str, Any]] = None,
        lateral_spec: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> None:
        """
        Builds ordered stack of dense, lateral, activation, and dropout layers.
        """
        if hidden_layers is None:
            hidden_count = (
                len(neurons) if isinstance(neurons, (list, tuple)) else 1
            )
        else:
            hidden_count = hidden_layers

        if hidden_count < 0:
            raise ValueError("hidden_layers cannot be negative.")

        widths = _resolve_sequence(neurons, hidden_count, "neurons")
        acts = _resolve_sequence(
            hidden_activation, hidden_count, "hidden_activation"
        )
        drops = _resolve_sequence(dropout_rate, hidden_count, "dropout_rate")
        lat_specs = {int(k): v for k, v in (lateral_spec or {}).items()}

        self.config: Dict[str, Any] = {
            "input_size": int(input_size),
            "output_size": int(output_size),
            "hidden_layers": int(hidden_count),
            "neurons": [int(w) for w in widths],
            "hidden_activation": [str(a) for a in acts],
            "output_activation": str(output_activation),
            "dropout_rate": [float(d) for d in drops],
            "weight_init": str(weight_init),
            "weight_scale": float(weight_scale),
            "weight_l1": float(weight_l1),
            "weight_l2": float(weight_l2),
            "bias_l1": float(bias_l1),
            "bias_l2": float(bias_l2),
            "dtype": np.dtype(dtype).name,
            "activation_kwargs": dict(activation_kwargs or {}),
            "lateral_spec": lat_specs,
        }

        self.stack: List[LayerComponent] = []
        self.trainable_layers: List[NeuralDenseLayer] = []
        self.last_inputs: Optional[FloatArray] = None

        prev_size = input_size
        for idx, (width, act_name, drop) in enumerate(
            zip(widths, acts, drops)
        ):
            if idx in lat_specs:
                spec = lat_specs[idx]
                trunk_init = spec.get("trunk_init", weight_init)
                side_init = spec.get("weight_init", "he")
                side_act = spec.get("activation", "relu")
                lat_block = LateralDenseBlock(
                    prev_size,
                    width,
                    trunk_activation=act_name,
                    side_activation=side_act,
                    trunk_init=trunk_init,
                    side_init=side_init,
                    weight_scale=weight_scale,
                    weight_l1=weight_l1,
                    weight_l2=weight_l2,
                    bias_l1=bias_l1,
                    bias_l2=bias_l2,
                    dtype=dtype,
                )
                self.stack.append(lat_block)
                self.trainable_layers.append(lat_block.trunk_dense)
                self.trainable_layers.append(lat_block.side_dense)
            else:
                dense = NeuralDenseLayer(
                    prev_size,
                    width,
                    weight_init=weight_init,
                    weight_scale=weight_scale,
                    weight_l1=weight_l1,
                    weight_l2=weight_l2,
                    bias_l1=bias_l1,
                    bias_l2=bias_l2,
                    dtype=dtype,
                )
                self.stack.append(dense)
                self.trainable_layers.append(dense)
                self.stack.append(
                    _create_activation(act_name, activation_kwargs)
                )

            if drop > 0.0:
                self.stack.append(LayerDropout(drop))
            prev_size = width

        out_dense = NeuralDenseLayer(
            prev_size,
            output_size,
            weight_init=weight_init,
            weight_scale=weight_scale,
            weight_l1=weight_l1,
            weight_l2=weight_l2,
            bias_l1=bias_l1,
            bias_l2=bias_l2,
            dtype=dtype,
        )
        self.stack.append(out_dense)
        self.trainable_layers.append(out_dense)

        self.output_activation: LayerComponent = _create_activation(
            output_activation, activation_kwargs
        )
        self.stack.append(self.output_activation)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "NeuralNetwork":
        """
        Instantiates a NeuralNetwork from a plain configuration dictionary.
        """
        if "input_size" not in cfg or "output_size" not in cfg:
            raise KeyError("Config must define 'input_size' and 'output_size'.")

        kwargs: Dict[str, Any] = dict(cfg)
        if "dtype" in kwargs and isinstance(kwargs["dtype"], str):
            kwargs["dtype"] = np.dtype(kwargs["dtype"])
        if "lateral_spec" in kwargs and kwargs["lateral_spec"]:
            kwargs["lateral_spec"] = {
                int(k): v for k, v in kwargs["lateral_spec"].items()
            }
        return cls(**kwargs)

    @classmethod
    def from_file(cls, file_path: Union[str, Path]) -> "NeuralNetwork":
        """
        Reconstructs a NeuralNetwork and its weights from an .npz archive.
        """
        path = _normalize_npz_path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Model archive not found: {path}")

        with np.load(path, allow_pickle=False) as archive:
            if "config_json" not in archive:
                raise ValueError(
                    f"Archive {path.name} does not contain 'config_json'."
                )
            cfg = json.loads(str(archive["config_json"]))
            network = cls.from_config(cfg)
            network._load_from_archive(archive, path.name)
            return network

    def to_config(self) -> Dict[str, Any]:
        """
        Returns a copy of the network configuration dictionary.
        """
        return dict(self.config)

    def forward(
        self,
        input_data: FloatArray,
        out_buffer: Optional[FloatArray] = None,
        training: bool = False,
    ) -> FloatArray:
        """
        Runs a forward pass through all layers in order.
        """
        batch = (
            input_data[np.newaxis, :] if input_data.ndim == 1 else input_data
        )
        self.last_inputs = batch

        current = batch
        last_idx = len(self.stack) - 1

        for idx, layer in enumerate(self.stack):
            buf = out_buffer if idx == last_idx else None
            current = layer.forward(current, out_buffer=buf, training=training)

        return current

    def backward(
        self, dvalues: FloatArray, accumulate: bool = False
    ) -> FloatArray:
        """
        Propagates gradients backward through all layers in reverse order.
        """
        grad = dvalues
        for layer in reversed(self.stack):
            if isinstance(layer, (NeuralDenseLayer, LateralDenseBlock)):
                grad = layer.backward(grad, accumulate=accumulate)
            else:
                grad = layer.backward(grad)
        return grad

    def reset_gradients(self) -> None:
        """
        Clears stored gradients on all trainable dense layers.
        """
        for layer in self.trainable_layers:
            layer.reset_gradients()

    def predictions(self, outputs: FloatArray) -> NDArray[Any]:
        """
        Converts network outputs into task predictions via output activation.
        """
        return self.output_activation.predictions(outputs)

    def regularization_loss(self) -> float:
        """
        Sums L1 and L2 regularization penalties across trainable layers.
        """
        return sum(
            layer.regularization_loss() for layer in self.trainable_layers
        )

    def get_parameters(self) -> List[Tuple[FloatArray, FloatArray]]:
        """
        Returns (weights, biases) pairs for all trainable dense layers.
        """
        return [layer.get_parameters() for layer in self.trainable_layers]

    def set_parameters(
        self, parameters: Sequence[Tuple[FloatArray, FloatArray]]
    ) -> None:
        """
        Updates weights and biases for all trainable dense layers.
        """
        if len(parameters) != len(self.trainable_layers):
            raise ValueError(
                f"Expected {len(self.trainable_layers)} parameter sets, "
                f"got {len(parameters)}."
            )

        for (weights, biases), layer in zip(parameters, self.trainable_layers):
            layer.set_parameters(weights, biases)

    def export_activations(self, sample_idx: int = 0) -> List[List[float]]:
        """
        Exports [inputs, hidden_1, ..., output] lists for a batch sample.
        """
        if self.last_inputs is None:
            return []

        batch_len = len(self.last_inputs)
        if not 0 <= sample_idx < batch_len:
            raise IndexError(
                f"sample_idx {sample_idx} out of range for batch {batch_len}."
            )

        layers: List[List[float]] = [
            self.last_inputs[sample_idx].astype(np.float64).tolist()
        ]
        for layer in self.stack:
            if isinstance(layer, LateralDenseBlock):
                if layer.trunk_output is not None:
                    layers.append(
                        layer.trunk_output[sample_idx]
                        .astype(np.float64)
                        .tolist()
                    )
                if layer.side_output is not None:
                    layers.append(
                        layer.side_output[sample_idx]
                        .astype(np.float64)
                        .tolist()
                    )
            elif isinstance(layer, _ACTIVATION_TYPES):
                if layer.output is not None:
                    layers.append(
                        layer.output[sample_idx].astype(np.float64).tolist()
                    )
        return layers

    def save(self, file_path: Union[str, Path]) -> Path:
        """
        Saves network configuration and parameters to an .npz archive.
        """
        path = _normalize_npz_path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload: Dict[str, Any] = {
            "config_json": np.array(json.dumps(self.config)),
            "num_layers": np.array(len(self.trainable_layers), dtype=np.int32),
        }
        for idx, (weights, biases) in enumerate(self.get_parameters()):
            payload[f"w_{idx}"] = weights
            payload[f"b_{idx}"] = biases

        np.savez(path, **payload)
        return path

    def load(self, file_path: Union[str, Path]) -> None:
        """
        Loads weights and biases from an .npz archive with shape checks.
        """
        path = _normalize_npz_path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Model archive not found: {path}")

        with np.load(path, allow_pickle=False) as archive:
            self._load_from_archive(archive, path.name)

    def _load_from_archive(self, archive: Any, source_name: str) -> None:
        """
        Validates layer count and shapes from an open .npz archive.
        """
        if "num_layers" not in archive:
            raise ValueError(
                f"Archive {source_name} missing 'num_layers' metadata."
            )

        saved_layers = int(archive["num_layers"])
        expected_layers = len(self.trainable_layers)
        if saved_layers != expected_layers:
            raise ValueError(
                f"Layer count mismatch in {source_name}: "
                f"expected {expected_layers}, got {saved_layers}."
            )

        params: List[Tuple[FloatArray, FloatArray]] = []
        for idx in range(expected_layers):
            w_key = f"w_{idx}"
            b_key = f"b_{idx}"
            if w_key not in archive or b_key not in archive:
                raise ValueError(
                    f"Archive {source_name} missing '{w_key}' or '{b_key}'."
                )
            params.append((archive[w_key], archive[b_key]))

        self.set_parameters(params)
